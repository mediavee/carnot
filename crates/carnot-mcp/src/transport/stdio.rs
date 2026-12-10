//! Multiplexed MCP stdio transport (`StdioActor`): any number of `tools/call` requests in flight
//! over one child process, with no head-of-line lock.

use super::{MAX_WIRE_MESSAGE_BYTES, ProgressCallback, TransportError, parse_rpc_error};
use crate::config::StdioServerConfig;
use carnot_core::jsonrpc::{Framing, JsonRpcPeer, PeerError, PeerHandler};
use carnot_core::{CarnotError, Result};
use carnot_sandbox::apply_safe_env;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

type ProgressMap = Arc<Mutex<HashMap<String, ProgressCallback>>>;

pub(super) struct StdioActor {
    server_name: String,
    peer: JsonRpcPeer,
    progress: ProgressMap,
    _child_guard: Arc<tokio::sync::Mutex<tokio::process::Child>>,
}

impl std::fmt::Debug for StdioActor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioActor")
            .field("server_name", &self.server_name)
            .finish_non_exhaustive()
    }
}

/// What an MCP server initiates over stdio: legacy `ping` / `roots/list` requests, progress
/// notifications and `tools/list_changed`.
struct ServerMessages {
    server_name: String,
    cache_key: String,
    workspace_uri: String,
    progress: ProgressMap,
}

impl PeerHandler for ServerMessages {
    fn on_request(
        &self,
        method: &str,
        _params: &Value,
    ) -> std::result::Result<Value, (i64, String)> {
        match method {
            "ping" => Ok(json!({})),
            "roots/list" => Ok(json!({
                "roots": [{ "uri": self.workspace_uri, "name": "workspace" }]
            })),
            _ => Err((-32601, format!("client does not support {method}"))),
        }
    }

    fn on_notification(&self, method: &str, params: &Value) {
        match method {
            "notifications/tools/list_changed" => {
                crate::cache::invalidate_cached_schema(&self.cache_key);
                tracing::info!(server = %self.server_name, "MCP tools/list_changed received; invalidated schema cache for next session");
            }
            "notifications/progress" => {
                let Some(tok) = params.get("progressToken").and_then(Value::as_str) else {
                    return;
                };
                let cb = self
                    .progress
                    .lock()
                    .ok()
                    .and_then(|pm| pm.get(tok).cloned());
                if let Some(cb) = cb {
                    cb(
                        params
                            .get("progress")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        params.get("total").and_then(Value::as_f64),
                        params
                            .get("message")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                    );
                }
            }
            _ => {}
        }
    }
}

impl StdioActor {
    pub(super) fn spawn(
        server_name: String,
        cache_key: String,
        cfg: &StdioServerConfig,
        workspace_root: &std::path::Path,
    ) -> Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        if let Some(ref cwd) = cfg.cwd {
            cmd.current_dir(cwd);
        } else {
            cmd.current_dir(workspace_root);
        }
        apply_safe_env(&mut cmd, &cfg.env);

        let mut child = cmd.spawn().map_err(|e| CarnotError::Tool {
            tool: format!("mcp:{server_name}"),
            message: format!("failed to spawn `{}`: {e}", cfg.command),
        })?;

        let stdin = child.stdin.take().ok_or_else(|| CarnotError::Tool {
            tool: format!("mcp:{server_name}"),
            message: "missing stdin".into(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| CarnotError::Tool {
            tool: format!("mcp:{server_name}"),
            message: "missing stdout".into(),
        })?;

        if let Some(err_pipe) = child.stderr.take() {
            let srv_e = server_name.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(err_pipe);
                let mut line = String::new();
                while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    tracing::debug!(server = %srv_e, stderr = %line.trim(), "MCP server stderr");
                    line.clear();
                }
            });
        }

        let progress: ProgressMap = Arc::new(Mutex::new(HashMap::new()));
        let handler = Arc::new(ServerMessages {
            server_name: server_name.clone(),
            cache_key,
            workspace_uri: format!("file://{}", workspace_root.display()),
            progress: Arc::clone(&progress),
        });
        let peer = JsonRpcPeer::spawn(
            stdout,
            stdin,
            Framing::Lines,
            MAX_WIRE_MESSAGE_BYTES,
            handler,
        );

        Ok(Self {
            server_name,
            peer,
            progress,
            _child_guard: Arc::new(tokio::sync::Mutex::new(child)),
        })
    }

    pub(super) fn is_closed(&self) -> bool {
        self.peer.is_closed()
    }

    fn tool_error(&self, message: impl Into<String>) -> CarnotError {
        CarnotError::Tool {
            tool: format!("mcp:{}", self.server_name),
            message: message.into(),
        }
    }

    pub(super) async fn notify(&self, method: &str, params: Value) -> Result<()> {
        self.peer
            .notify(method, params)
            .await
            .map_err(|_| self.tool_error("MCP stdio transport closed"))
    }

    /// Tells the server to stop working on request `id`; the handshake methods have no
    /// cancellation in the protocol. Best-effort non-blocking so a saturated write queue never
    /// stalls cancellation or timeout teardown.
    fn notify_cancelled(&self, method: &str, id: u64, reason: &str) {
        if !matches!(method, "initialize" | "server/discover") {
            let params = json!({ "requestId": id, "reason": reason });
            let _ = self.peer.try_notify("notifications/cancelled", params);
        }
    }

    pub(super) async fn request(
        &self,
        method: &str,
        mut params: Value,
        timeout: Duration,
        cancel: CancellationToken,
        on_progress: Option<ProgressCallback>,
    ) -> std::result::Result<Value, TransportError> {
        struct ProgressGuard<'a> {
            progress: &'a Mutex<HashMap<String, ProgressCallback>>,
            token: Option<String>,
        }

        impl Drop for ProgressGuard<'_> {
            fn drop(&mut self) {
                if let Some(tok) = self.token.take()
                    && let Ok(mut pm) = self.progress.lock()
                {
                    pm.remove(&tok);
                }
            }
        }

        let id = self.peer.reserve_id();
        let reply = {
            let prog_token = on_progress.map(|cb| {
                let tok = format!("pt-{id}");
                merge_progress_token(&mut params, &tok);
                if let Ok(mut pm) = self.progress.lock() {
                    pm.insert(tok.clone(), cb);
                }
                tok
            });
            let _progress_guard = ProgressGuard {
                progress: &self.progress,
                token: prog_token,
            };

            self.peer
                .request_with_id(id, method, params, timeout, cancel.cancelled())
                .await
        };

        let failure = match reply {
            Ok(result) => return Ok(result),
            Err(PeerError::Rpc(error)) => {
                return Err(TransportError::Rpc(Box::new(parse_rpc_error(&error))));
            }
            Err(PeerError::Cancelled) => {
                self.notify_cancelled(method, id, "cancelled by Carnot agent");
                CarnotError::Cancelled
            }
            Err(PeerError::Timeout) => {
                self.notify_cancelled(method, id, "request timed out");
                self.tool_error(format!(
                    "MCP `{method}` timed out after {}ms",
                    timeout.as_millis()
                ))
            }
            Err(PeerError::WriteClosed) => self.tool_error("MCP stdio writer closed"),
            Err(PeerError::ReadClosed) => self.tool_error("MCP server closed stdout"),
        };
        Err(TransportError::Other(failure))
    }
}

pub(super) fn merge_progress_token(params: &mut Value, tok: &str) {
    let Some(obj) = params.as_object_mut() else {
        return;
    };
    let meta = obj
        .entry("_meta".to_string())
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if let Some(m) = meta.as_object_mut() {
        m.insert("progressToken".into(), Value::String(tok.to_string()));
    }
}
