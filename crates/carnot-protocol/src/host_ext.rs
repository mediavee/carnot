//! General-purpose bidirectional Host-RPC Extension bridge (`carnot --mode rpc --host-extension`).
//!
//! Enables any parent host process (chat bot, IDE, orchestrator, SDK) to register custom tools,
//! static system prompt sections, and lifecycle hooks (`gate`, `tool_result`, `before_prompt`,
//! `turn_end`, `before_compact`, `select_effort`) over the SAME stdio JSON-RPC 2.0 stream as the
//! RPC control plane — zero extra ports, zero auth tokens, and 100% frozen before Turn 1 for
//! BLAKE3 prompt-cache invariance.

use carnot_core::{
    CarnotError, ReasoningEffort, Result, ToolOutput, ToolResultBlock, ToolSpec, canonicalize_json,
};
use carnot_ext::{
    BoundaryAction, BoxFuture, CompactionHookAction, CompactionHookContext, Module,
    PromptInjection, ToolGateDecision, TurnBoundarySnapshot,
};
use carnot_tools::{BoxFuture as ToolBoxFuture, Tool, ToolProgressSink};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::sync::{Mutex, Notify, oneshot};
use tokio_util::sync::CancellationToken;

/// Default idle timeout for `host/tool_call` (30m) so long-running host tools such as subagent
/// delegation don't fail prematurely even if heartbeats are infrequent.
pub const DEFAULT_HOST_TOOL_TIMEOUT_MS: u64 = 1_800_000;

fn default_obj_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

fn default_host_timeout_ms() -> u64 {
    300_000
}

/// Host-declared external tool registered at session startup via `host/register`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostToolDecl {
    pub name: String,
    pub description: String,
    #[serde(default = "default_obj_schema")]
    pub input_schema: Value,
    #[serde(default)]
    pub defer_loading: bool,
    /// Optional per-tool idle timeout override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Handshake payload sent by a host in `host/register` when `--host-extension` is enabled.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HostRegistration {
    #[serde(default)]
    pub tools: Vec<HostToolDecl>,
    #[serde(default)]
    pub system_prompt_append: Option<String>,
    /// Enabled host lifecycle hooks: `"gate"`, `"tool_result"`, `"before_prompt"`, `"turn_end"`,
    /// `"before_compact"`, `"select_effort"`.
    #[serde(default)]
    pub hooks: Vec<String>,
    /// Per-callback timeout in milliseconds for lifecycle hooks (default 300s to allow interactive
    /// approval gates).
    #[serde(default = "default_host_timeout_ms")]
    pub timeout_ms: u64,
    /// Idle timeout in milliseconds for `host/tool_call` invocations (defaults to `max(timeout_ms,
    /// 1_800_000)` = 30m, and automatically resets on host progress/heartbeat/ping frames).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_timeout_ms: Option<u64>,
}

impl HostRegistration {
    /// Resolves the effective idle timeout for `host/tool_call` invocations.
    pub fn effective_tool_timeout(&self) -> Duration {
        let ms = self
            .tool_timeout_ms
            .unwrap_or_else(|| self.timeout_ms.max(DEFAULT_HOST_TOOL_TIMEOUT_MS))
            .max(1_000);
        Duration::from_millis(ms)
    }
}

#[derive(Clone)]
enum BridgeOutput {
    Stdout(Arc<Mutex<tokio::io::Stdout>>),
    Custom(Arc<Mutex<Box<dyn AsyncWrite + Send + Unpin>>>),
}

impl BridgeOutput {
    async fn write_frame(&self, frame: &Value) -> std::io::Result<()> {
        let mut s = serde_json::to_string(frame).unwrap_or_else(|_| "{}".into());
        s.push('\n');
        match self {
            Self::Stdout(stdout) => {
                let mut w = stdout.lock().await;
                w.write_all(s.as_bytes()).await?;
                w.flush().await
            }
            Self::Custom(writer) => {
                let mut w = writer.lock().await;
                w.write_all(s.as_bytes()).await?;
                w.flush().await
            }
        }
    }
}

struct PendingCall {
    tx: oneshot::Sender<Result<Value>>,
    call_id: Option<String>,
    keepalive: Arc<Notify>,
    progress: Option<ToolProgressSink>,
}

/// Shared bidirectional JSON-RPC 2.0 writer + pending-response router for engine -> host requests.
pub struct HostRpcBridge {
    output: BridgeOutput,
    next_id: AtomicU64,
    pending: Arc<Mutex<HashMap<String, PendingCall>>>,
    closed: AtomicBool,
    timeout: Duration,
    tool_timeout: Duration,
}

impl std::fmt::Debug for HostRpcBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostRpcBridge")
            .field("timeout_ms", &self.timeout.as_millis())
            .field("tool_timeout_ms", &self.tool_timeout.as_millis())
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

/// RAII drop guard ensuring an abandoned/cancelled/timed-out host RPC call removes its entry from
/// `pending` and emits a best-effort `host/cancel` notification so the parent host can cancel work.
struct PendingCallGuard {
    id: String,
    pending: Arc<Mutex<HashMap<String, PendingCall>>>,
    output: BridgeOutput,
    armed: bool,
}

impl PendingCallGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingCallGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let id = self.id.clone();
        let pending = Arc::clone(&self.pending);
        let output = self.output.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let was_pending = pending.lock().await.remove(&id).is_some();
                if was_pending {
                    let frame = json!({
                        "jsonrpc": "2.0",
                        "method": "host/cancel",
                        "params": { "id": id },
                    });
                    let _ = output.write_frame(&frame).await;
                }
            });
        }
    }
}

impl HostRpcBridge {
    pub fn new(stdout: Arc<Mutex<tokio::io::Stdout>>, timeout: Duration) -> Self {
        Self {
            output: BridgeOutput::Stdout(stdout),
            next_id: AtomicU64::new(1),
            pending: Arc::new(Mutex::new(HashMap::new())),
            closed: AtomicBool::new(false),
            timeout,
            tool_timeout: timeout,
        }
    }

    /// Constructs a bridge backed by an arbitrary async writer (useful for tests & custom transports).
    pub fn with_writer<W: AsyncWrite + Send + Unpin + 'static>(
        writer: W,
        timeout: Duration,
    ) -> Self {
        Self {
            output: BridgeOutput::Custom(Arc::new(Mutex::new(Box::new(writer)))),
            next_id: AtomicU64::new(1),
            pending: Arc::new(Mutex::new(HashMap::new())),
            closed: AtomicBool::new(false),
            timeout,
            tool_timeout: timeout,
        }
    }

    /// Overrides the idle timeout applied to `host/tool_call` invocations (separate from lifecycle
    /// hook callbacks).
    #[must_use]
    pub fn with_tool_timeout(mut self, tool_timeout: Duration) -> Self {
        self.tool_timeout = tool_timeout;
        self
    }

    /// Sends a JSON-RPC 2.0 request from engine to host and awaits its correlated response.
    pub async fn call(&self, method: &str, params: Value) -> Result<Value> {
        self.call_cancellable(method, params, CancellationToken::new())
            .await
    }

    /// Sends a JSON-RPC 2.0 request to the host, honouring `cancel` and emitting `host/cancel`
    /// if cancelled, dropped, or timed out (zero pending-map leaks).
    pub async fn call_cancellable(
        &self,
        method: &str,
        params: Value,
        cancel: CancellationToken,
    ) -> Result<Value> {
        self.call_cancellable_with_options(method, params, cancel, None, None, None)
            .await
    }

    async fn call_cancellable_with_options(
        &self,
        method: &str,
        params: Value,
        cancel: CancellationToken,
        call_id: Option<String>,
        timeout_override: Option<Duration>,
        progress: Option<ToolProgressSink>,
    ) -> Result<Value> {
        if self.closed.load(Ordering::Acquire) {
            return Err(CarnotError::Extension {
                extension: "host-rpc".into(),
                message: format!("host bridge closed before {method}"),
            });
        }
        if cancel.is_cancelled() {
            return Err(CarnotError::Cancelled);
        }

        let idle_timeout = timeout_override.unwrap_or_else(|| {
            if method == "host/tool_call" {
                self.tool_timeout
            } else {
                self.timeout
            }
        });

        let id = format!("hreq-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let (tx, mut rx) = oneshot::channel();
        let keepalive = Arc::new(Notify::new());
        {
            let mut map = self.pending.lock().await;
            if self.closed.load(Ordering::Acquire) {
                return Err(CarnotError::Extension {
                    extension: "host-rpc".into(),
                    message: format!("host bridge closed before {method}"),
                });
            }
            map.insert(
                id.clone(),
                PendingCall {
                    tx,
                    call_id,
                    keepalive: Arc::clone(&keepalive),
                    progress,
                },
            );
        }

        let mut guard = PendingCallGuard {
            id: id.clone(),
            pending: Arc::clone(&self.pending),
            output: self.output.clone(),
            armed: true,
        };

        let frame = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(e) = self.output.write_frame(&frame).await {
            guard.disarm();
            self.pending.lock().await.remove(&id);
            return Err(CarnotError::Extension {
                extension: "host-rpc".into(),
                message: format!("failed writing {method} to host stdout: {e}"),
            });
        }

        let sleep = tokio::time::sleep(idle_timeout);
        tokio::pin!(sleep);
        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(CarnotError::Cancelled),
                res = &mut rx => {
                    guard.disarm();
                    return if let Ok(inner) = res {
                        inner
                    } else {
                        Err(CarnotError::Extension {
                            extension: "host-rpc".into(),
                            message: format!("host channel closed while awaiting {method}"),
                        })
                    };
                }
                () = keepalive.notified() => {
                    sleep.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                }
                () = &mut sleep => return Err(CarnotError::Extension {
                    extension: "host-rpc".into(),
                    message: format!("host callback `{method}` timed out"),
                }),
            }
        }
    }

    /// Resets the idle timeout deadline for matching pending engine -> host request(s) and
    /// optionally forwards a live progress string to any attached [`ToolProgressSink`].
    ///
    /// - If `req_id` is `Some`, extends that specific `hreq-*` callback.
    /// - Else if `call_id` is `Some`, extends pending `host/tool_call`(s) with that `call_id`.
    /// - Else (global heartbeat / `ping`), extends all currently pending callbacks.
    pub async fn touch_keepalive(
        &self,
        req_id: Option<&str>,
        call_id: Option<&str>,
        message: Option<&str>,
    ) -> usize {
        let mut sinks: Vec<ToolProgressSink> = Vec::new();
        let touched = {
            let map = self.pending.lock().await;
            let mut count = 0usize;
            if let Some(id) = req_id {
                if let Some(entry) = map.get(id) {
                    entry.keepalive.notify_one();
                    if let Some(ref sink) = entry.progress {
                        sinks.push(Arc::clone(sink));
                    }
                    count = 1;
                }
            } else if let Some(cid) = call_id {
                for entry in map.values() {
                    if entry.call_id.as_deref() == Some(cid) {
                        entry.keepalive.notify_one();
                        if let Some(ref sink) = entry.progress {
                            sinks.push(Arc::clone(sink));
                        }
                        count += 1;
                    }
                }
            } else {
                for entry in map.values() {
                    entry.keepalive.notify_one();
                    if let Some(ref sink) = entry.progress {
                        sinks.push(Arc::clone(sink));
                    }
                    count += 1;
                }
            }
            count
        };
        if let Some(msg) = message.map(str::trim).filter(|s| !s.is_empty()) {
            for sink in sinks {
                sink(msg.to_string());
            }
        }
        touched
    }

    /// Routes an incoming JSON-RPC response frame (no `"method"` field) to its waiting caller.
    /// Returns `true` if `id` matched a pending engine -> host callback.
    pub async fn deliver_response(&self, frame: &Value) -> bool {
        let Some(id) = frame.get("id").and_then(Value::as_str) else {
            return false;
        };
        let Some(entry) = self.pending.lock().await.remove(id) else {
            return false;
        };
        let res = if let Some(err) = frame.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map_or_else(|| err.to_string(), ToString::to_string);
            Err(CarnotError::Extension {
                extension: "host-rpc".into(),
                message: msg,
            })
        } else {
            Ok(frame.get("result").cloned().unwrap_or(Value::Null))
        };
        let _ = entry.tx.send(res);
        true
    }

    /// Marks the bridge closed and fails all pending engine -> host calls cleanly on EOF/shutdown
    /// so no existing or future callback can hang.
    pub async fn fail_all(&self, reason: &str) {
        self.closed.store(true, Ordering::Release);
        let mut map = self.pending.lock().await;
        for (_, entry) in map.drain() {
            let _ = entry.tx.send(Err(CarnotError::Extension {
                extension: "host-rpc".into(),
                message: reason.to_string(),
            }));
        }
    }
}

/// External tool executed in the parent host via `host/tool_call`.
#[derive(Debug)]
pub struct HostRpcTool {
    spec: ToolSpec,
    bridge: Arc<HostRpcBridge>,
    timeout_override: Option<Duration>,
}

impl HostRpcTool {
    pub fn new(decl: HostToolDecl, bridge: Arc<HostRpcBridge>) -> Self {
        let timeout_override = decl
            .timeout_ms
            .map(|ms| Duration::from_millis(ms.max(1_000)));
        Self {
            spec: ToolSpec {
                name: decl.name,
                description: decl.description,
                input_schema: canonicalize_json(&decl.input_schema),
                defer_loading: decl.defer_loading,
            },
            bridge,
            timeout_override,
        }
    }

    fn run_with_progress(
        &self,
        call_id: &str,
        input: Value,
        cancel: CancellationToken,
        progress: Option<ToolProgressSink>,
    ) -> ToolBoxFuture<'_, Result<ToolOutput>> {
        let cid = call_id.to_string();
        let name = self.spec.name.clone();
        let bridge = Arc::clone(&self.bridge);
        let timeout_override = self.timeout_override;
        Box::pin(async move {
            let res = bridge
                .call_cancellable_with_options(
                    "host/tool_call",
                    json!({
                        "call_id": cid,
                        "name": name,
                        "input": input,
                    }),
                    cancel,
                    (!cid.is_empty()).then_some(cid),
                    timeout_override,
                    progress,
                )
                .await;
            match res {
                Ok(val) => Ok(parse_host_tool_output(&val)),
                Err(CarnotError::Cancelled) => Ok(ToolOutput::err_text(format!(
                    "host tool `{name}` cancelled"
                ))),
                Err(e) => Ok(ToolOutput::err_text(format!(
                    "host tool `{name}` failed: {e}"
                ))),
            }
        })
    }
}

impl Tool for HostRpcTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn execute(
        &self,
        input: Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'_, Result<ToolOutput>> {
        self.run_with_progress("", input, cancel, None)
    }

    fn execute_with_id<'a>(
        &'a self,
        call_id: &'a str,
        input: Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        self.run_with_progress(call_id, input, cancel, None)
    }

    fn execute_with_progress<'a>(
        &'a self,
        call_id: &'a str,
        input: Value,
        cancel: CancellationToken,
        progress: Option<ToolProgressSink>,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        self.run_with_progress(call_id, input, cancel, progress)
    }
}

fn parse_host_tool_output(val: &Value) -> ToolOutput {
    let is_error = val
        .get("is_error")
        .or_else(|| val.get("isError"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let details = val.get("details").cloned().unwrap_or(Value::Null);

    let mut content: Vec<ToolResultBlock> = Vec::new();
    if let Some(arr) = val.get("content").and_then(Value::as_array) {
        for item in arr {
            let btype = item.get("type").and_then(Value::as_str).unwrap_or("text");
            match btype {
                "image" => {
                    let media_type = item
                        .get("media_type")
                        .or_else(|| item.get("mimeType"))
                        .and_then(Value::as_str)
                        .unwrap_or("image/png")
                        .to_string();
                    if let Some(data) = item
                        .get("data_base64")
                        .or_else(|| item.get("data"))
                        .and_then(Value::as_str)
                        && !data.is_empty()
                    {
                        content.push(ToolResultBlock::Image {
                            media_type,
                            data_base64: data.to_string(),
                        });
                    }
                }
                _ => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        content.push(ToolResultBlock::Text {
                            text: text.to_string(),
                        });
                    }
                }
            }
        }
    } else if let Some(text) = val
        .get("content")
        .and_then(Value::as_str)
        .or_else(|| val.get("text").and_then(Value::as_str))
    {
        content.push(ToolResultBlock::Text {
            text: text.to_string(),
        });
    }

    if content.is_empty() {
        content.push(ToolResultBlock::Text {
            text: String::new(),
        });
    }

    ToolOutput {
        blocks: content,
        is_error,
        details,
    }
}

fn parse_effort(s: &str) -> Option<ReasoningEffort> {
    match s.trim().to_ascii_lowercase().as_str() {
        "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "xhigh" => Some(ReasoningEffort::Xhigh),
        "max" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

/// Carnot `Module` backed by bidirectional JSON-RPC callbacks into the parent host process.
#[derive(Debug)]
pub struct HostRpcModule {
    bridge: Arc<HostRpcBridge>,
    tools: Vec<Arc<dyn Tool>>,
    hooks: HashSet<String>,
}

impl HostRpcModule {
    pub fn from_registration(reg: HostRegistration, bridge: Arc<HostRpcBridge>) -> Self {
        let tools: Vec<Arc<dyn Tool>> = reg
            .tools
            .into_iter()
            .map(|decl| Arc::new(HostRpcTool::new(decl, Arc::clone(&bridge))) as Arc<dyn Tool>)
            .collect();
        let hooks: HashSet<String> = reg
            .hooks
            .into_iter()
            .map(|h| h.trim().to_ascii_lowercase())
            .collect();
        Self {
            bridge,
            tools,
            hooks,
        }
    }

    fn has_hook(&self, name: &str) -> bool {
        self.hooks.contains(name)
    }

    fn run_gate(
        &self,
        call_id: &str,
        tool_name: &str,
        input: &Value,
    ) -> BoxFuture<'_, Result<ToolGateDecision>> {
        let cid = call_id.to_string();
        let name = tool_name.to_string();
        let args = input.clone();
        Box::pin(async move {
            if !self.has_hook("gate") {
                return Ok(ToolGateDecision::Allow);
            }
            let val = match self
                .bridge
                .call(
                    "host/gate",
                    json!({ "call_id": cid, "tool": name, "input": args }),
                )
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    // Fail closed: an unreachable/timed-out host gate MUST NOT grant execution.
                    return Ok(ToolGateDecision::Deny {
                        reason: format!("host gate unavailable: {e}"),
                    });
                }
            };
            let decision = val
                .get("decision")
                .and_then(Value::as_str)
                .unwrap_or("deny")
                .to_ascii_lowercase();
            if decision.as_str() == "allow" {
                if let Some(updated) = val.get("updated_input")
                    && !updated.is_null()
                {
                    Ok(ToolGateDecision::RewriteInput(updated.clone()))
                } else {
                    Ok(ToolGateDecision::Allow)
                }
            } else {
                let reason = val
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("blocked by host gate")
                    .to_string();
                Ok(ToolGateDecision::Deny { reason })
            }
        })
    }
}

impl Module for HostRpcModule {
    fn name(&self) -> &'static str {
        "host_rpc"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.clone()
    }

    fn before_prompt<'a>(
        &'a self,
        prompt_text: &'a str,
    ) -> BoxFuture<'a, Result<Vec<PromptInjection>>> {
        Box::pin(async move {
            if !self.has_hook("before_prompt") {
                return Ok(Vec::new());
            }
            let val = match self
                .bridge
                .call("host/before_prompt", json!({ "prompt": prompt_text }))
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("host/before_prompt failed: {e}");
                    return Ok(Vec::new());
                }
            };
            let mut out = Vec::new();
            if let Some(arr) = val.get("injections").and_then(Value::as_array) {
                for item in arr {
                    if let Some(text) = item.get("text").and_then(Value::as_str)
                        && !text.trim().is_empty()
                    {
                        out.push(PromptInjection {
                            text: text.to_string(),
                            ephemeral: item
                                .get("ephemeral")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                        });
                    }
                }
            }
            Ok(out)
        })
    }

    fn select_effort(&self) -> BoxFuture<'_, Result<Option<ReasoningEffort>>> {
        Box::pin(async move {
            if !self.has_hook("select_effort") {
                return Ok(None);
            }
            let Ok(val) = self.bridge.call("host/select_effort", json!({})).await else {
                return Ok(None);
            };
            Ok(val
                .get("effort")
                .and_then(Value::as_str)
                .and_then(parse_effort))
        })
    }

    fn before_tool_call(
        &self,
        tool_name: &str,
        input: &Value,
    ) -> BoxFuture<'_, Result<ToolGateDecision>> {
        self.run_gate("", tool_name, input)
    }

    fn before_tool_call_with_id<'a>(
        &'a self,
        call_id: &'a str,
        tool_name: &'a str,
        input: &'a Value,
    ) -> BoxFuture<'a, Result<ToolGateDecision>> {
        self.run_gate(call_id, tool_name, input)
    }

    fn after_tool_result<'a>(
        &'a self,
        tool_name: &'a str,
        input: &'a Value,
        output: &'a mut ToolOutput,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if !self.has_hook("tool_result") {
                return Ok(());
            }
            let payload = json!({
                "tool": tool_name,
                "input": input,
                "output": {
                    "content": &output.blocks,
                    "is_error": output.is_error,
                    "details": &output.details,
                },
            });
            let Ok(val) = self.bridge.call("host/tool_result", payload).await else {
                return Ok(());
            };
            if val.get("replace").and_then(Value::as_bool).unwrap_or(false) {
                *output = parse_host_tool_output(&val);
            } else if let Some(extra) = val.get("append_text").and_then(Value::as_str)
                && !extra.is_empty()
            {
                output.blocks.push(ToolResultBlock::Text {
                    text: extra.to_string(),
                });
            }
            Ok(())
        })
    }

    fn on_turn_boundary<'a>(
        &'a self,
        snapshot: &'a TurnBoundarySnapshot,
    ) -> BoxFuture<'a, Result<BoundaryAction>> {
        Box::pin(async move {
            if !self.has_hook("turn_end") {
                return Ok(BoundaryAction::Continue);
            }
            let Ok(val) = self.bridge.call("host/turn_end", json!(snapshot)).await else {
                return Ok(BoundaryAction::Continue);
            };
            let action = val
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("continue")
                .to_ascii_lowercase();
            match action.as_str() {
                "append_advisory" => {
                    let signal = val
                        .get("signal")
                        .and_then(Value::as_str)
                        .unwrap_or("host_note")
                        .to_string();
                    let message = val
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if message.is_empty() {
                        Ok(BoundaryAction::Continue)
                    } else {
                        Ok(BoundaryAction::AppendAdvisory { signal, message })
                    }
                }
                "continue_run" => {
                    let signal = val
                        .get("signal")
                        .and_then(Value::as_str)
                        .unwrap_or("host_continue")
                        .to_string();
                    let message = val
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    Ok(BoundaryAction::ContinueRun { signal, message })
                }
                "halt" => {
                    let reason = val
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or("halted by host")
                        .to_string();
                    Ok(BoundaryAction::Halt { reason })
                }
                _ => Ok(BoundaryAction::Continue),
            }
        })
    }

    fn before_compact<'a>(
        &'a self,
        ctx: &'a CompactionHookContext,
    ) -> BoxFuture<'a, Result<CompactionHookAction>> {
        Box::pin(async move {
            if !self.has_hook("before_compact") {
                return Ok(CompactionHookAction::Continue);
            }
            let Ok(val) = self.bridge.call("host/before_compact", json!(ctx)).await else {
                return Ok(CompactionHookAction::Continue);
            };
            let action = val
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("continue")
                .to_ascii_lowercase();
            match action.as_str() {
                "add_focus" => {
                    let focus = val
                        .get("focus")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if focus.trim().is_empty() {
                        Ok(CompactionHookAction::Continue)
                    } else {
                        Ok(CompactionHookAction::AddFocus(focus))
                    }
                }
                "cancel" => {
                    let reason = val
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or("cancelled by host")
                        .to_string();
                    Ok(CompactionHookAction::Cancel { reason })
                }
                _ => Ok(CompactionHookAction::Continue),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncBufReadExt;

    #[test]
    fn host_registration_defaults_tool_timeout_to_30m_and_honors_override() {
        let reg: HostRegistration = serde_json::from_value(json!({})).expect("parse default");
        assert_eq!(reg.timeout_ms, 300_000);
        assert_eq!(
            reg.effective_tool_timeout(),
            Duration::from_millis(DEFAULT_HOST_TOOL_TIMEOUT_MS)
        );

        let custom: HostRegistration = serde_json::from_value(json!({
            "timeout_ms": 60_000,
            "tool_timeout_ms": 3_600_000,
        }))
        .expect("parse custom");
        assert_eq!(custom.timeout_ms, 60_000);
        assert_eq!(custom.effective_tool_timeout(), Duration::from_secs(3_600));
    }

    #[tokio::test]
    async fn host_tool_call_extends_deadline_on_heartbeats_and_forwards_progress() {
        let (client_writer, server_reader) = tokio::io::duplex(4096);
        let bridge = Arc::new(
            HostRpcBridge::with_writer(client_writer, Duration::from_millis(120))
                .with_tool_timeout(Duration::from_millis(120)),
        );
        let tool = HostRpcTool::new(
            HostToolDecl {
                name: "delegate".into(),
                description: "Run delegated worker".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
                timeout_ms: None,
            },
            Arc::clone(&bridge),
        );

        let seen_progress = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_bg = Arc::clone(&seen_progress);
        let sink: ToolProgressSink = Arc::new(move |msg: String| {
            seen_bg.lock().expect("lock").push(msg);
        });

        let tool_task = tokio::spawn(async move {
            tool.execute_with_progress(
                "toolu_delegate_1",
                json!({"task": "analyze"}),
                CancellationToken::new(),
                Some(sink),
            )
            .await
            .expect("tool execute")
        });

        // Read the outgoing `host/tool_call` frame to learn its `hreq-*` id.
        let mut lines = tokio::io::BufReader::new(server_reader).lines();
        let req_line = lines.next_line().await.expect("read").expect("line");
        let req_frame: Value = serde_json::from_str(&req_line).expect("json");
        assert_eq!(req_frame["method"], "host/tool_call");
        let req_id = req_frame["id"].as_str().expect("id").to_string();

        // Wait well past the 120ms idle timeout (4 x 60ms = 240ms total), sending heartbeats by
        // `req_id`, `call_id`, and global heartbeat (`None`/`None`, as on `ping`).
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            bridge
                .touch_keepalive(Some(&req_id), None, Some("worker started"))
                .await,
            1
        );
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            bridge
                .touch_keepalive(None, Some("toolu_delegate_1"), Some("50% complete"))
                .await,
            1
        );
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(bridge.touch_keepalive(None, None, None).await, 1);
        tokio::time::sleep(Duration::from_millis(60)).await;

        // Deliver the final tool result after 240ms (> 2x idle timeout).
        let delivered = bridge
            .deliver_response(&json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": "delegate finished cleanly"}],
                    "is_error": false
                }
            }))
            .await;
        assert!(delivered, "response must match still-alive pending call");

        let out = tool_task.await.expect("join");
        assert!(!out.is_error, "unexpected error: {}", out.text_only());
        assert_eq!(out.text_only(), "delegate finished cleanly");
        assert_eq!(
            *seen_progress.lock().expect("lock"),
            vec!["worker started".to_string(), "50% complete".to_string()]
        );
    }

    #[tokio::test]
    async fn host_tool_call_still_times_out_when_no_heartbeats_arrive() {
        let (client_writer, _server_reader) = tokio::io::duplex(4096);
        let bridge = Arc::new(
            HostRpcBridge::with_writer(client_writer, Duration::from_millis(80))
                .with_tool_timeout(Duration::from_millis(80)),
        );
        let tool = HostRpcTool::new(
            HostToolDecl {
                name: "delegate".into(),
                description: "Run delegated worker".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
                timeout_ms: None,
            },
            bridge,
        );

        let out = tool
            .execute_with_id("toolu_stalled", json!({}), CancellationToken::new())
            .await
            .expect("tool execute");
        assert!(out.is_error, "stalled call without heartbeats must fail");
        assert!(
            out.text_only().contains("timed out"),
            "expected timeout message, got: {}",
            out.text_only()
        );
    }
}
