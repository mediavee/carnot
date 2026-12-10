//! Official Carnot Rust Extension: Tier-1 LSP Diagnostics Delta & Semantic Navigation (`LspModule`).
//!
//! Improvements over naive LSP polling:
//!   - **Non-blocking background warm-up:** first `Read`/`Edit`/`Write` kicks off LSP server init in
//!     the background (0 ms cold-start stall on edits); once warm, `Edit`/`Write` reports only newly
//!     introduced Error diagnostics within `diag_wait_ms` (default 400 ms).
//!   - **Realistic active query timeout:** deferred `LspQuery` (`definition`, `references`, `hover`,
//!     `diagnostics`, `defer_loading: true` = 0 static prefix tokens) awaits cold start up to 10s,
//!     and runs up to 16 `queries` concurrently in one call.
//!   - **One wait per edit wave:** N parallel `Edit`/`Write` calls sync their documents together
//!     and wait once for diagnostics, which also cover the other files the session has open.
//!   - **Zero mutex panics** (`unwrap_or_else(|e| e.into_inner())`) and answers server-initiated
//!     LSP requests (`workspace/configuration`, `client/registerCapability`, `workDoneProgress/create`).

use carnot_core::{CarnotError, Result, ToolEffects, ToolOutput, ToolResultBlock, ToolSpec};
use carnot_ext::{BoxFuture, Module, ToolBatchItem};
use carnot_sandbox::apply_safe_env;
use carnot_tools::{Tool, files::resolve_confined_path};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Mutex, Notify, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

const QUERY_TIMEOUT_SECS: u64 = 10;
const MAX_BATCH_QUERIES: usize = 16;
/// After the first publish of a wave, time left for the server to publish the other files.
const DIAG_SETTLE_MS: u64 = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LspLang {
    Rust,
    TypeScript,
    Python,
    Go,
    Cpp,
    Zig,
}

impl LspLang {
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|e| e.to_str())? {
            "rs" => Some(Self::Rust),
            "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" => Some(Self::TypeScript),
            "py" | "pyi" => Some(Self::Python),
            "go" => Some(Self::Go),
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hxx" => Some(Self::Cpp),
            "zig" => Some(Self::Zig),
            _ => None,
        }
    }

    fn language_id(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Python => "python",
            Self::Go => "go",
            Self::Cpp => "cpp",
            Self::Zig => "zig",
        }
    }

    fn default_candidates(self) -> &'static [(&'static str, &'static [&'static str])] {
        match self {
            Self::Rust => &[("rust-analyzer", &[])],
            Self::TypeScript => &[
                ("typescript-language-server", &["--stdio"]),
                ("vtsls", &["--stdio"]),
            ],
            Self::Python => &[
                ("basedpyright-langserver", &["--stdio"]),
                ("pyright-langserver", &["--stdio"]),
                ("pylsp", &[]),
                ("ty", &["server"]),
            ],
            Self::Go => &[("gopls", &[])],
            Self::Cpp => &[("clangd", &[])],
            Self::Zig => &[("zls", &[])],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DiagFingerprint {
    code: String,
    message: String,
    line_text: String,
}

#[derive(Debug, Clone)]
struct RawDiag {
    line: u32,
    code: String,
    message: String,
}

#[derive(Debug, Clone)]
struct PublishedDiags {
    version: Option<i64>,
    seq: u64,
    diags: Vec<RawDiag>,
}

struct LspConn {
    write_tx: mpsc::Sender<Vec<u8>>,
    pending: Arc<StdMutex<HashMap<u64, oneshot::Sender<Value>>>>,
    diagnostics: Arc<StdMutex<HashMap<String, PublishedDiags>>>,
    publish_seq: Arc<AtomicU64>,
    diag_notify: Arc<Notify>,
    doc_versions: Arc<StdMutex<HashMap<String, i32>>>,
    next_id: AtomicU64,
    _child: Arc<Mutex<tokio::process::Child>>,
}

impl std::fmt::Debug for LspConn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspConn").finish()
    }
}

fn frame_lsp_message(v: &Value) -> Vec<u8> {
    let body = serde_json::to_vec(v).unwrap_or_default();
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut out = Vec::with_capacity(header.len() + body.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&body);
    out
}

fn path_to_file_uri(path: &Path) -> String {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", canon.to_string_lossy().replace(' ', "%20"))
}

impl LspConn {
    async fn spawn(bin: &str, args: &[String], workspace_root: &Path) -> Option<Arc<Self>> {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .current_dir(workspace_root)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        apply_safe_env(&mut cmd, &BTreeMap::new());
        let mut child = cmd.spawn().ok()?;
        let mut stdin = child.stdin.take()?;
        let stdout = child.stdout.take()?;

        let (write_tx, mut write_rx) = mpsc::channel::<Vec<u8>>(128);
        let pending: Arc<StdMutex<HashMap<u64, oneshot::Sender<Value>>>> =
            Arc::new(StdMutex::new(HashMap::new()));
        let diagnostics: Arc<StdMutex<HashMap<String, PublishedDiags>>> =
            Arc::new(StdMutex::new(HashMap::new()));
        let publish_seq = Arc::new(AtomicU64::new(0));
        let diag_notify = Arc::new(Notify::new());

        tokio::spawn(async move {
            while let Some(bytes) = write_rx.recv().await {
                if stdin.write_all(&bytes).await.is_err() || stdin.flush().await.is_err() {
                    break;
                }
            }
        });

        let p_r = Arc::clone(&pending);
        let d_r = Arc::clone(&diagnostics);
        let s_r = Arc::clone(&publish_seq);
        let n_r = Arc::clone(&diag_notify);
        let w_r = write_tx.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut content_len: Option<usize> = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    let Ok(n) = reader.read_line(&mut line).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().ok();
                    }
                }
                let Some(len) = content_len else {
                    continue;
                };
                if len > 16 * 1024 * 1024 {
                    return;
                }
                let mut body = vec![0u8; len];
                if reader.read_exact(&mut body).await.is_err() {
                    return;
                }
                let Ok(v) = serde_json::from_slice::<Value>(&body) else {
                    continue;
                };

                // Answer server-initiated LSP requests so servers never deadlock
                if v.get("method").is_some() && v.get("id").is_some() {
                    let srv_id = v.get("id").cloned().unwrap_or(Value::Null);
                    let m = v.get("method").and_then(Value::as_str).unwrap_or("");
                    let result = match m {
                        "workspace/configuration" => {
                            let count = v
                                .pointer("/params/items")
                                .and_then(Value::as_array)
                                .map_or(1, |a| a.len().max(1));
                            Value::Array(vec![json!({}); count])
                        }
                        _ => Value::Null,
                    };
                    let reply = json!({"jsonrpc": "2.0", "id": srv_id, "result": result});
                    let _ = w_r.send(frame_lsp_message(&reply)).await;
                    continue;
                }

                if v.get("method").and_then(Value::as_str)
                    == Some("textDocument/publishDiagnostics")
                    && let Some(params) = v.get("params")
                    && let Some(uri) = params.get("uri").and_then(Value::as_str)
                {
                    let mut errs = Vec::new();
                    if let Some(arr) = params.get("diagnostics").and_then(Value::as_array) {
                        for d in arr {
                            let sev = d.get("severity").and_then(Value::as_u64).unwrap_or(1);
                            if sev != 1 {
                                continue;
                            }
                            let ln = d
                                .pointer("/range/start/line")
                                .and_then(Value::as_u64)
                                .unwrap_or(0) as u32;
                            let code = d
                                .get("code")
                                .map(|c| c.as_str().map_or_else(|| c.to_string(), str::to_string))
                                .unwrap_or_default();
                            let message = d
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .lines()
                                .next()
                                .unwrap_or("")
                                .to_string();
                            errs.push(RawDiag {
                                line: ln,
                                code,
                                message,
                            });
                        }
                    }
                    let version = params.get("version").and_then(Value::as_i64);
                    let seq = s_r.fetch_add(1, Ordering::AcqRel) + 1;
                    d_r.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(
                            uri.to_string(),
                            PublishedDiags {
                                version,
                                seq,
                                diags: errs,
                            },
                        );
                    n_r.notify_waiters();
                    continue;
                }

                if let Some(id) = v.get("id").and_then(Value::as_u64)
                    && let Some(tx) = p_r
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&id)
                {
                    let _ = tx.send(v);
                }
            }
        });

        let conn = Arc::new(Self {
            write_tx,
            pending,
            diagnostics,
            publish_seq,
            diag_notify,
            doc_versions: Arc::new(StdMutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            _child: Arc::new(Mutex::new(child)),
        });

        let root_uri = path_to_file_uri(workspace_root);
        let init_res = conn
            .request(
                "initialize",
                json!({
                    "processId": std::process::id(),
                    "rootUri": root_uri,
                    "capabilities": {
                        "textDocument": {
                            "publishDiagnostics": { "versionSupport": true },
                            "hover": { "contentFormat": ["markdown", "plaintext"] },
                            "definition": {},
                            "references": {}
                        }
                    }
                }),
                Duration::from_secs(QUERY_TIMEOUT_SECS),
            )
            .await;
        init_res.as_ref()?;
        conn.notify("initialized", json!({})).await;
        Some(conn)
    }

    async fn notify(&self, method: &str, params: Value) {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        let _ = self.write_tx.send(frame_lsp_message(&msg)).await;
    }

    async fn request(&self, method: &str, params: Value, timeout: Duration) -> Option<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, tx);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if self.write_tx.send(frame_lsp_message(&msg)).await.is_err() {
            self.pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
            return None;
        }
        if let Ok(Ok(v)) = tokio::time::timeout(timeout, rx).await {
            Some(v)
        } else {
            self.pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
            None
        }
    }

    async fn sync_document(&self, path: &Path, lang: LspLang, text: &str) -> (String, i32) {
        let uri = path_to_file_uri(path);
        let next_ver = {
            let mut m = self
                .doc_versions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = m.entry(uri.clone()).or_insert(0);
            *entry += 1;
            *entry
        };
        if next_ver == 1 {
            self.notify(
                "textDocument/didOpen",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": lang.language_id(),
                        "version": 1,
                        "text": text,
                    }
                }),
            )
            .await;
        } else {
            self.notify(
                "textDocument/didChange",
                json!({
                    "textDocument": { "uri": uri, "version": next_ver },
                    "contentChanges": [{ "text": text }],
                }),
            )
            .await;
        }
        (uri, next_ver)
    }

    fn publish_seq(&self) -> u64 {
        self.publish_seq.load(Ordering::Acquire)
    }

    fn current_diagnostics(&self, uri: &str) -> Vec<RawDiag> {
        self.diagnostics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(uri)
            .map(|p| p.diags.clone())
            .unwrap_or_default()
    }

    /// Returns cached diagnostics for `uri` only if the server either omitted `version` or
    /// published them for `expected_version`. Returns `None` when the cache only holds a
    /// known-stale version so callers never misreport stale data as `"0 errors"`.
    fn current_diagnostics_for_version(
        &self,
        uri: &str,
        expected_version: i32,
    ) -> Option<Vec<RawDiag>> {
        let g = self
            .diagnostics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match g.get(uri) {
            None => Some(Vec::new()),
            Some(p) if p.version.is_none_or(|v| v == i64::from(expected_version)) => {
                Some(p.diags.clone())
            }
            Some(_) => None,
        }
    }

    /// Returns diagnostics for `uri` only if they were published after `min_seq` and (when the
    /// server included a document `version`) match `expected_version`.
    fn fresh_diagnostics(
        &self,
        uri: &str,
        min_seq: u64,
        expected_version: Option<i32>,
    ) -> Option<Vec<RawDiag>> {
        let g = self
            .diagnostics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = g.get(uri)?;
        if entry.seq <= min_seq {
            return None;
        }
        if let (Some(got), Some(want)) = (entry.version, expected_version)
            && got != i64::from(want)
        {
            return None;
        }
        Some(entry.diags.clone())
    }
}

#[derive(Debug)]
struct LspServerPool {
    workspace_root: PathBuf,
    overrides: BTreeMap<LspLang, (String, Vec<String>)>,
    conns: Mutex<HashMap<LspLang, Option<Arc<LspConn>>>>,
    /// Per-language single-flight spawn mutex so concurrent cold queries for one language start
    /// exactly one server while different languages still spawn in parallel.
    spawn_locks: StdMutex<HashMap<LspLang, Arc<Mutex<()>>>>,
    warming: StdMutex<HashSet<LspLang>>,
}

impl LspServerPool {
    fn new(workspace_root: PathBuf, overrides: BTreeMap<LspLang, (String, Vec<String>)>) -> Self {
        Self {
            workspace_root,
            overrides,
            conns: Mutex::new(HashMap::new()),
            spawn_locks: StdMutex::new(HashMap::new()),
            warming: StdMutex::new(HashSet::new()),
        }
    }

    fn spawn_lock_for(&self, lang: LspLang) -> Arc<Mutex<()>> {
        Arc::clone(
            self.spawn_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(lang)
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    /// Returns an already-warm connection immediately without blocking, or starts background warm-up.
    fn get_if_warm_or_spawn_bg(self: &Arc<Self>, lang: LspLang) -> Option<Arc<LspConn>> {
        if let Ok(guard) = self.conns.try_lock()
            && let Some(slot) = guard.get(&lang)
        {
            return slot.clone();
        }
        let should_spawn = self
            .warming
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(lang);
        if should_spawn {
            let pool = Arc::clone(self);
            tokio::spawn(async move {
                let _ = pool.get_or_spawn(lang).await;
                pool.warming
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&lang);
            });
        }
        None
    }

    async fn get_or_spawn(&self, lang: LspLang) -> Option<Arc<LspConn>> {
        {
            let guard = self.conns.lock().await;
            if let Some(slot) = guard.get(&lang) {
                return slot.clone();
            }
        }
        let lang_lock = self.spawn_lock_for(lang);
        let _single_flight = lang_lock.lock().await;
        {
            let guard = self.conns.lock().await;
            if let Some(slot) = guard.get(&lang) {
                return slot.clone();
            }
        }
        let spawned = if let Some((b, a)) = self.overrides.get(&lang) {
            LspConn::spawn(b, a, &self.workspace_root).await
        } else {
            let mut found = None;
            for &(bin, raw_args) in lang.default_candidates() {
                let args: Vec<String> = raw_args.iter().map(|s| (*s).to_string()).collect();
                if let Some(conn) = LspConn::spawn(bin, &args, &self.workspace_root).await {
                    found = Some(conn);
                    break;
                }
            }
            found
        };
        let mut guard = self.conns.lock().await;
        guard.insert(lang, spawned.clone());
        spawned
    }
}

fn fingerprint_diags(diags: &[RawDiag], file_content: &str) -> HashSet<DiagFingerprint> {
    let lines: Vec<&str> = file_content.lines().collect();
    diags
        .iter()
        .map(|d| DiagFingerprint {
            code: d.code.clone(),
            message: d.message.clone(),
            line_text: lines
                .get(d.line as usize)
                .map(|l| l.trim().to_string())
                .unwrap_or_default(),
        })
        .collect()
}

/// Deferred semantic navigation tool (`LspQuery`: `definition`, `references`, `hover`, `diagnostics`).
#[derive(Debug)]
struct LspQueryTool {
    workspace_root: PathBuf,
    pool: Arc<LspServerPool>,
}

impl Tool for LspQueryTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "LspQuery".into(),
            description: "Query workspace LSP for definition, references, hover, or diagnostics."
                .into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "action": { "type": "string", "enum": ["definition", "references", "hover", "diagnostics"] },
                    "file_path": { "type": "string" },
                    "line": { "type": "integer", "description": "1-based line" },
                    "character": { "type": "integer", "description": "0-based column" },
                    "queries": {
                        "type": "array",
                        "maxItems": MAX_BATCH_QUERIES,
                        "description": "Several queries run concurrently, instead of the single-query fields",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["action", "file_path"],
                            "properties": {
                                "action": { "type": "string", "enum": ["definition", "references", "hover", "diagnostics"] },
                                "file_path": { "type": "string" },
                                "line": { "type": "integer" },
                                "character": { "type": "integer" }
                            }
                        }
                    }
                }
            }),
            defer_loading: true,
        }
    }

    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::global_read()
    }

    fn execute(
        &self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        Box::pin(async move {
            let Some(queries) = input.get("queries").and_then(Value::as_array) else {
                return self.run_query(&input, &cancel).await;
            };
            if queries.is_empty() || queries.len() > MAX_BATCH_QUERIES {
                return Ok(ToolOutput::err_text(format!(
                    "LspQuery `queries` takes 1 to {MAX_BATCH_QUERIES} queries (got {})",
                    queries.len()
                )));
            }
            let results =
                futures_util::future::join_all(queries.iter().map(|q| self.run_query(q, &cancel)))
                    .await;
            let mut sections = Vec::with_capacity(results.len());
            let mut failed = 0usize;
            for (idx, (query, result)) in queries.iter().zip(results).enumerate() {
                let out = result?;
                failed += usize::from(out.is_error);
                let label = |key: &str| query.get(key).and_then(Value::as_str).unwrap_or("?");
                let position = query
                    .get("line")
                    .and_then(Value::as_u64)
                    .map(|l| format!(":{l}"))
                    .unwrap_or_default();
                sections.push(format!(
                    "[{}] {} {}{position}{}\n{}",
                    idx + 1,
                    label("action"),
                    label("file_path"),
                    if out.is_error { " (failed)" } else { "" },
                    out.text_only()
                ));
            }
            let text = sections.join("\n\n");
            Ok(if failed == queries.len() {
                ToolOutput::err_text(text)
            } else {
                ToolOutput::ok_text(text)
            })
        })
    }
}

impl LspQueryTool {
    async fn run_query(&self, input: &Value, cancel: &CancellationToken) -> Result<ToolOutput> {
        let Some(action) = input.get("action").and_then(Value::as_str) else {
            return Ok(ToolOutput::err_text("LspQuery requires `action`"));
        };
        let Some(raw_path) = input.get("file_path").and_then(Value::as_str) else {
            return Ok(ToolOutput::err_text("LspQuery requires `file_path`"));
        };
        let path = match resolve_confined_path(&self.workspace_root, &[], raw_path) {
            Ok(p) => p,
            Err(msg) => return Ok(ToolOutput::err_text(msg)),
        };
        let Some(lang) = LspLang::from_path(&path) else {
            return Ok(ToolOutput::err_text(format!(
                "Unsupported file extension for LSP: {raw_path}"
            )));
        };
        let content = match tokio::fs::read_to_string(&path).await {
            Ok(s) => s,
            Err(e) => return Ok(ToolOutput::err_text(format!("Cannot read {raw_path}: {e}"))),
        };

        let conn = tokio::select! {
            () = cancel.cancelled() => return Err(CarnotError::Cancelled),
            c = self.pool.get_or_spawn(lang) => if let Some(conn) = c { conn } else {
                let tried: Vec<&str> = lang
                    .default_candidates()
                    .iter()
                    .map(|(bin, _)| *bin)
                    .collect();
                return Ok(ToolOutput::err_text(format!(
                    "Language server for `{}` is not installed or failed to initialize (tried: {}).",
                    lang.language_id(),
                    tried.join(", ")
                )));
            }
        };
        let before_seq = conn.publish_seq();
        let (uri, version) = conn.sync_document(&path, lang, &content).await;

        if action == "diagnostics" {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(800);
            let diags = loop {
                if let Some(fresh) = conn.fresh_diagnostics(&uri, before_seq, Some(version)) {
                    break Some(fresh);
                }
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    break conn.current_diagnostics_for_version(&uri, version);
                }
                let mut notified = Box::pin(conn.diag_notify.notified());
                notified.as_mut().enable();
                if let Some(fresh) = conn.fresh_diagnostics(&uri, before_seq, Some(version)) {
                    break Some(fresh);
                }
                if tokio::time::timeout(rem, notified).await.is_err() {
                    break conn.current_diagnostics_for_version(&uri, version);
                }
            };
            let Some(diags) = diags else {
                return Ok(ToolOutput::ok_text(format!(
                    "[LspQuery diagnostics: timed out waiting for version {version} of {raw_path}]"
                )));
            };
            if diags.is_empty() {
                return Ok(ToolOutput::ok_text(format!(
                    "[LspQuery diagnostics: 0 errors in {raw_path}]"
                )));
            }
            let lines: Vec<String> = diags
                .iter()
                .take(25)
                .map(|d| format!("L{}: [{}] {}", d.line + 1, d.code, d.message))
                .collect();
            return Ok(ToolOutput::ok_text(lines.join("\n")));
        }

        let line_1 = input
            .get("line")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1);
        let col = input.get("character").and_then(Value::as_u64).unwrap_or(0);
        let pos = json!({
            "textDocument": { "uri": uri },
            "position": { "line": line_1 - 1, "character": col },
        });

        let (method, params) = match action {
            "definition" => ("textDocument/definition", pos),
            "hover" => ("textDocument/hover", pos),
            "references" => (
                "textDocument/references",
                json!({
                    "textDocument": { "uri": uri },
                    "position": { "line": line_1 - 1, "character": col },
                    "context": { "includeDeclaration": true },
                }),
            ),
            other => {
                return Ok(ToolOutput::err_text(format!(
                    "Unknown LspQuery action `{other}`"
                )));
            }
        };

        let resp = tokio::select! {
            () = cancel.cancelled() => return Err(CarnotError::Cancelled),
            r = conn.request(method, params, Duration::from_secs(QUERY_TIMEOUT_SECS)) => r,
        };
        let Some(v) = resp else {
            return Ok(ToolOutput::err_text(format!(
                "LSP `{method}` timed out after {QUERY_TIMEOUT_SECS}s"
            )));
        };
        if let Some(err) = v.get("error") {
            return Ok(ToolOutput::err_text(format!("LSP error: {err}")));
        }
        let result = v.get("result").cloned().unwrap_or(Value::Null);
        Ok(ToolOutput::ok_text(format_lsp_result(
            action,
            &result,
            &self.workspace_root,
        )))
    }
}

fn format_lsp_result(action: &str, result: &Value, ws: &Path) -> String {
    if result.is_null() {
        return format!("[LspQuery {action}: no result]");
    }
    if action == "hover" {
        if let Some(contents) = result.get("contents") {
            if let Some(s) = contents.as_str() {
                return s.to_string();
            }
            if let Some(val) = contents.get("value").and_then(Value::as_str) {
                return val.to_string();
            }
        }
        return result.to_string();
    }
    let items: Vec<&Value> = if let Some(arr) = result.as_array() {
        arr.iter().collect()
    } else {
        vec![result]
    };
    let ws_prefix = format!("file://{}/", ws.to_string_lossy());
    let mut lines = Vec::new();
    for item in items.into_iter().take(40) {
        let uri = item
            .get("uri")
            .or_else(|| item.get("targetUri"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let line = item
            .pointer("/range/start/line")
            .or_else(|| item.pointer("/targetSelectionRange/start/line"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            + 1;
        if !uri.is_empty() {
            let short = uri.strip_prefix(&ws_prefix).unwrap_or(uri);
            lines.push(format!("{short}:{line}"));
        }
    }
    if lines.is_empty() {
        format!("[LspQuery {action}: no locations]")
    } else {
        lines.join("\n")
    }
}

/// Official Carnot Rust LSP Module (`after_tool_result` warm diagnostics delta + deferred `LspQuery`).
#[derive(Debug)]
pub struct LspDiagnosticsModule {
    workspace_root: PathBuf,
    diag_wait_ms: u64,
    pool: Arc<LspServerPool>,
    baseline: StdMutex<HashMap<PathBuf, HashSet<DiagFingerprint>>>,
    /// Documents synced to a server, by URI: the files whose diagnostics an edit elsewhere can
    /// change.
    open_docs: StdMutex<HashMap<String, PathBuf>>,
}

/// One edited file of a wave, synced to its server and waiting for diagnostics.
struct SyncedEdit {
    item: usize,
    raw_path: String,
    path: PathBuf,
    uri: String,
    version: i32,
    before_seq: u64,
    content: String,
    conn: Arc<LspConn>,
}

impl LspDiagnosticsModule {
    pub fn new(workspace_root: PathBuf, diag_wait_ms: u64) -> Self {
        Self::with_server_overrides(workspace_root, diag_wait_ms, BTreeMap::new())
    }

    pub fn with_server_overrides(
        workspace_root: PathBuf,
        diag_wait_ms: u64,
        overrides: BTreeMap<LspLang, (String, Vec<String>)>,
    ) -> Self {
        let pool = Arc::new(LspServerPool::new(workspace_root.clone(), overrides));
        Self {
            workspace_root,
            diag_wait_ms,
            pool,
            baseline: StdMutex::new(HashMap::new()),
            open_docs: StdMutex::new(HashMap::new()),
        }
    }

    /// Replaces the stored diagnostics of `path` and returns the lines of those that were not
    /// there before, prefixed with `prefix`.
    fn new_errors(
        &self,
        path: &Path,
        diags: &[RawDiag],
        content: &str,
        prefix: &str,
    ) -> Vec<String> {
        let lines: Vec<&str> = content.lines().collect();
        let mut baseline = self
            .baseline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = baseline.get(path);
        let mut fresh = Vec::new();
        for d in diags {
            let fp = DiagFingerprint {
                code: d.code.clone(),
                message: d.message.clone(),
                line_text: lines
                    .get(d.line as usize)
                    .map(|l| l.trim().to_string())
                    .unwrap_or_default(),
            };
            if !previous.is_some_and(|p| p.contains(&fp)) {
                fresh.push(format!(
                    "  {prefix}L{}: [{}] {}",
                    d.line + 1,
                    d.code,
                    d.message
                ));
            }
        }
        baseline.insert(path.to_path_buf(), fingerprint_diags(diags, content));
        fresh
    }

    /// New errors the wave caused in files it did not edit but that the session has open and
    /// a known diagnostic state for.
    async fn new_errors_elsewhere(&self, edits: &[SyncedEdit]) -> Vec<String> {
        let edited: HashSet<&str> = edits.iter().map(|e| e.uri.as_str()).collect();
        let others: Vec<(String, PathBuf)> = {
            let open = self
                .open_docs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let baseline = self
                .baseline
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            open.iter()
                .filter(|(uri, path)| {
                    !edited.contains(uri.as_str()) && baseline.contains_key(*path)
                })
                .map(|(uri, path)| (uri.clone(), path.clone()))
                .collect()
        };
        let mut conns: Vec<(&Arc<LspConn>, u64)> = Vec::new();
        for e in edits {
            if !conns.iter().any(|(c, _)| Arc::ptr_eq(c, &e.conn)) {
                conns.push((&e.conn, e.before_seq));
            }
        }
        let mut fresh = Vec::new();
        for (uri, path) in others {
            let Some(diags) = conns
                .iter()
                .find_map(|(c, before_seq)| c.fresh_diagnostics(&uri, *before_seq, None))
            else {
                continue;
            };
            let content = if diags.is_empty() {
                String::new()
            } else {
                tokio::fs::read_to_string(&path).await.unwrap_or_default()
            };
            let shown = path
                .strip_prefix(
                    std::fs::canonicalize(&self.workspace_root)
                        .unwrap_or_else(|_| self.workspace_root.clone()),
                )
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            fresh.extend(self.new_errors(&path, &diags, &content, &format!("{shown}:")));
        }
        fresh.sort();
        fresh
    }
}

impl Module for LspDiagnosticsModule {
    fn name(&self) -> &'static str {
        "lsp_diagnostics"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(LspQueryTool {
            workspace_root: self.workspace_root.clone(),
            pool: Arc::clone(&self.pool),
        })]
    }

    fn after_tool_result<'a>(
        &'a self,
        tool_name: &'a str,
        input: &'a Value,
        output: &'a mut ToolOutput,
    ) -> BoxFuture<'a, Result<()>> {
        // Edits are handled once per wave in `after_tool_batch`; a read records the baseline.
        if output.is_error || tool_name != "Read" {
            return Box::pin(async { Ok(()) });
        }
        let raw_path = input
            .get("file_path")
            .and_then(Value::as_str)
            .map(str::to_string);
        Box::pin(async move {
            let Some(rp) = raw_path else {
                return Ok(());
            };
            let Ok(path) = resolve_confined_path(&self.workspace_root, &[], &rp) else {
                return Ok(());
            };
            let Some(lang) = LspLang::from_path(&path) else {
                return Ok(());
            };
            // Never stall an Edit/Read on a cold LSP boot — warm up asynchronously in background!
            let Some(conn) = self.pool.get_if_warm_or_spawn_bg(lang) else {
                return Ok(());
            };
            let Ok(content) = tokio::fs::read_to_string(&path).await else {
                return Ok(());
            };
            let (uri, _) = conn.sync_document(&path, lang, &content).await;
            let diags = conn.current_diagnostics(&uri);
            self.open_docs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(uri, path.clone());
            self.baseline
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(path, fingerprint_diags(&diags, &content));
            Ok(())
        })
    }

    fn after_tool_batch<'a, 'b: 'a>(
        &'a self,
        items: &'a mut [ToolBatchItem<'b>],
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            // Resolve every successful edit of the wave to a warm server, without blocking on a
            // cold one.
            let mut targets = Vec::new();
            for (idx, item) in items.iter().enumerate() {
                if item.output.is_error || !matches!(item.tool_name, "Edit" | "Write") {
                    continue;
                }
                let Some(rp) = item.input.get("file_path").and_then(Value::as_str) else {
                    continue;
                };
                let Ok(path) = resolve_confined_path(&self.workspace_root, &[], rp) else {
                    continue;
                };
                let Some(lang) = LspLang::from_path(&path) else {
                    continue;
                };
                let Some(conn) = self.pool.get_if_warm_or_spawn_bg(lang) else {
                    continue;
                };
                let Ok(content) = tokio::fs::read_to_string(&path).await else {
                    continue;
                };
                targets.push((idx, rp.to_string(), path, lang, content, conn));
            }
            if targets.is_empty() {
                return Ok(());
            }

            let mut conn_before_seq: Vec<(Arc<LspConn>, u64)> = Vec::new();
            for (.., conn) in &targets {
                if !conn_before_seq.iter().any(|(c, _)| Arc::ptr_eq(c, conn)) {
                    conn_before_seq.push((Arc::clone(conn), conn.publish_seq()));
                }
            }
            let seq_for = |conn: &Arc<LspConn>| -> u64 {
                conn_before_seq
                    .iter()
                    .find(|(c, _)| Arc::ptr_eq(c, conn))
                    .map_or(0, |(_, s)| *s)
            };
            let mut edits = Vec::with_capacity(targets.len());
            for (item, raw_path, path, lang, content, conn) in targets {
                let before_seq = seq_for(&conn);
                let (uri, version) = conn.sync_document(&path, lang, &content).await;
                self.open_docs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(uri.clone(), path.clone());
                edits.push(SyncedEdit {
                    item,
                    raw_path,
                    path,
                    uri,
                    version,
                    before_seq,
                    content,
                    conn,
                });
            }
            let budget = Duration::from_millis(self.diag_wait_ms);
            let deadline = tokio::time::Instant::now() + budget;
            // Wait until every server in the wave has published a fresh, version-matching
            // diagnostic update for at least one of its edited URIs (clean sibling files often
            // emit no publish at all), or the wave budget expires; then settle briefly for
            // sibling and cross-file publishes.
            let servers_ready = |edits: &[SyncedEdit]| -> bool {
                conn_before_seq.iter().all(|(conn, _)| {
                    edits
                        .iter()
                        .filter(|e| Arc::ptr_eq(&e.conn, conn))
                        .any(|e| {
                            e.conn
                                .fresh_diagnostics(&e.uri, e.before_seq, Some(e.version))
                                .is_some()
                        })
                })
            };
            let all_ready = loop {
                if servers_ready(&edits) {
                    break true;
                }
                let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    break false;
                }
                let mut waiters = Vec::new();
                for (conn, _) in &conn_before_seq {
                    let mut n = Box::pin(conn.diag_notify.notified());
                    n.as_mut().enable();
                    waiters.push(n);
                }
                if servers_ready(&edits) {
                    break true;
                }
                if tokio::time::timeout(rem, futures_util::future::select_all(waiters))
                    .await
                    .is_err()
                {
                    break false;
                }
            };
            if all_ready {
                let settle = Duration::from_millis(DIAG_SETTLE_MS)
                    .min(deadline.saturating_duration_since(tokio::time::Instant::now()));
                if !settle.is_zero() {
                    tokio::time::sleep(settle).await;
                }
            }

            for edit in &edits {
                let Some(diags) =
                    edit.conn
                        .fresh_diagnostics(&edit.uri, edit.before_seq, Some(edit.version))
                else {
                    continue;
                };
                let fresh = self.new_errors(&edit.path, &diags, &edit.content, "");
                if !fresh.is_empty() {
                    let note = format!(
                        "[lsp-diagnostics: {} new error(s) in {}]\n{}",
                        fresh.len(),
                        edit.raw_path,
                        fresh.into_iter().take(10).collect::<Vec<_>>().join("\n")
                    );
                    items[edit.item]
                        .output
                        .blocks
                        .push(ToolResultBlock::text(note));
                }
            }
            let elsewhere = self.new_errors_elsewhere(&edits).await;
            if !elsewhere.is_empty()
                && let Some(last) = edits.last()
            {
                let note = format!(
                    "[lsp-diagnostics: {} new error(s) in other open files after this edit]\n{}",
                    elsewhere.len(),
                    elsewhere
                        .into_iter()
                        .take(10)
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                items[last.item]
                    .output
                    .blocks
                    .push(ToolResultBlock::text(note));
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lsp_query_hover_and_definition_against_mock_stdio_server() {
        let dir = std::env::temp_dir().join(format!("carnot-lsp-ext-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("main.rs");
        std::fs::write(&src, "fn hello() {}\n").expect("write rs");
        let mock = dir.join("mock_lsp.py");
        let script = r#"#!/usr/bin/env python3
import json, sys

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    sys.stdout.buffer.flush()

while True:
    cl = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        s = line.decode("ascii", "ignore").strip()
        if not s:
            break
        if s.lower().startswith("content-length:"):
            cl = int(s.split(":", 1)[1].strip())
    if cl <= 0:
        continue
    msg = json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {"capabilities": {"hoverProvider": True}}})
    elif m == "textDocument/hover":
        send({"jsonrpc": "2.0", "id": rid, "result": {"contents": {"kind": "markdown", "value": "```rust\nfn hello()\n```"}}})
"#;
        std::fs::write(&mock, script).expect("write mock");

        let mut ov = BTreeMap::new();
        ov.insert(
            LspLang::Rust,
            (
                "python3".to_string(),
                vec![mock.to_string_lossy().to_string()],
            ),
        );
        let lsp = LspDiagnosticsModule::with_server_overrides(dir.clone(), 400, ov);
        let query = lsp
            .tools()
            .into_iter()
            .find(|t| t.spec().name == "LspQuery")
            .expect("LspQuery");
        assert!(query.spec().defer_loading);

        let out = query
            .execute(
                json!({"action": "hover", "file_path": "main.rs", "line": 1, "character": 3}),
                CancellationToken::new(),
            )
            .await
            .expect("hover");
        assert!(!out.is_error, "got err: {}", out.text_only());
        assert!(out.text_only().contains("fn hello()"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mock server: answers `hover` with the queried line, publishes one error for `a.rs` and
    /// one for `b.rs` when `a.rs` changes to contain `BREAK`, and stays silent otherwise.
    const WAVE_MOCK: &str = r#"#!/usr/bin/env python3
import json, sys

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    sys.stdout.buffer.flush()

def publish(uri, message):
    send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": [
        {"severity": 1, "code": "E0308", "message": message, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}}]}})

while True:
    cl = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        s = line.decode("ascii", "ignore").strip()
        if not s:
            break
        if s.lower().startswith("content-length:"):
            cl = int(s.split(":", 1)[1].strip())
    if cl <= 0:
        continue
    msg = json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {"capabilities": {"hoverProvider": True}}})
    elif m == "textDocument/hover":
        line_no = msg["params"]["position"]["line"] + 1
        send({"jsonrpc": "2.0", "id": rid, "result": {"contents": {"kind": "plaintext", "value": f"hover at line {line_no}"}}})
    elif m == "textDocument/didChange":
        uri = msg["params"]["textDocument"]["uri"]
        text = msg["params"]["contentChanges"][0]["text"]
        if uri.endswith("/a.rs") and "BREAK" in text:
            publish(uri, "mismatched types")
            publish(uri[:-len("a.rs")] + "b.rs", "caller broken by a.rs")
"#;

    fn wave_module(name: &str, files: &[&str]) -> (PathBuf, LspDiagnosticsModule) {
        let dir = std::env::temp_dir().join(format!("carnot-lsp-{name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        for f in files {
            std::fs::write(dir.join(f), "fn item() {}\nfn other() {}\nfn third() {}\n")
                .expect("write source");
        }
        let mock = dir.join("mock_lsp.py");
        std::fs::write(&mock, WAVE_MOCK).expect("write mock");
        let mut ov = BTreeMap::new();
        ov.insert(
            LspLang::Rust,
            (
                "python3".to_string(),
                vec![mock.to_string_lossy().to_string()],
            ),
        );
        let module = LspDiagnosticsModule::with_server_overrides(dir.clone(), 400, ov);
        (dir, module)
    }

    fn query_tool(module: &LspDiagnosticsModule) -> Arc<dyn Tool> {
        module
            .tools()
            .into_iter()
            .find(|t| t.spec().name == "LspQuery")
            .expect("LspQuery")
    }

    #[tokio::test]
    async fn lsp_query_runs_a_batch_of_queries_concurrently_and_reports_each() {
        let (dir, lsp) = wave_module("batch", &["a.rs"]);
        let query = query_tool(&lsp);
        let schema = query.spec().input_schema;
        assert_eq!(schema["properties"]["queries"]["maxItems"], 16);

        let out = query
            .execute(
                json!({"queries": [
                    {"action": "hover", "file_path": "a.rs", "line": 1, "character": 3},
                    {"action": "hover", "file_path": "a.rs", "line": 2, "character": 3},
                    {"action": "hover", "file_path": "notes.txt", "line": 1},
                    {"action": "hover", "file_path": "a.rs", "line": 3, "character": 3},
                ]}),
                CancellationToken::new(),
            )
            .await
            .expect("batch");
        let text = out.text_only();
        assert!(
            !out.is_error,
            "one failed query must not fail the batch: {text}"
        );
        for expected in [
            "[1] hover a.rs:1\nhover at line 1",
            "[2] hover a.rs:2\nhover at line 2",
            "[3] hover notes.txt:1 (failed)",
            "[4] hover a.rs:3\nhover at line 3",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }

        let too_many: Vec<Value> = (0..17)
            .map(|_| json!({"action": "hover", "file_path": "a.rs", "line": 1}))
            .collect();
        let refused = query
            .execute(json!({"queries": too_many}), CancellationToken::new())
            .await
            .expect("refusal");
        assert!(refused.is_error, "17 queries must be refused");
        assert!(
            refused.text_only().contains("1 to 16"),
            "{}",
            refused.text_only()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn an_edit_wave_waits_once_and_reports_errors_in_other_open_files() {
        let files = ["a.rs", "b.rs", "s1.rs", "s2.rs", "s3.rs"];
        let (dir, lsp) = wave_module("wave", &files);
        // Warm the server: the diagnostics hooks never block on a cold start.
        let warm = query_tool(&lsp)
            .execute(
                json!({"action": "hover", "file_path": "a.rs", "line": 1}),
                CancellationToken::new(),
            )
            .await
            .expect("warm");
        assert!(!warm.is_error, "{}", warm.text_only());

        // The model read both files: their diagnostics are known to be clean.
        for f in ["a.rs", "b.rs"] {
            let mut read_out = ToolOutput::ok_text("1\tfn item() {}");
            lsp.after_tool_result("Read", &json!({"file_path": f}), &mut read_out)
                .await
                .expect("read hook");
        }

        let run_wave = |names: [&'static str; 3]| {
            let lsp = &lsp;
            async move {
                let inputs: Vec<Value> = names.iter().map(|f| json!({"file_path": f})).collect();
                let mut outputs: Vec<ToolOutput> = names
                    .iter()
                    .map(|f| ToolOutput::ok_text(format!("Edited {f}")))
                    .collect();
                let started = std::time::Instant::now();
                {
                    let mut items: Vec<ToolBatchItem<'_>> = inputs
                        .iter()
                        .zip(outputs.iter_mut())
                        .map(|(input, output)| ToolBatchItem {
                            tool_name: "Edit",
                            input,
                            output,
                        })
                        .collect();
                    lsp.after_tool_batch(&mut items).await.expect("batch hook");
                }
                (outputs, started.elapsed())
            }
        };

        // A wave whose edit of `a.rs` breaks `b.rs`, which the wave did not edit.
        std::fs::write(dir.join("a.rs"), "fn item() -> BREAK {}\n").expect("edit a.rs");
        let (outputs, elapsed) = run_wave(["a.rs", "s1.rs", "s2.rs"]).await;
        assert!(
            elapsed < Duration::from_millis(350),
            "a published wave returns without spending the budget: {elapsed:?}"
        );
        let edited = outputs[0].text_only();
        assert!(
            edited.contains("[lsp-diagnostics: 1 new error(s) in a.rs]")
                && edited.contains("L1: [E0308] mismatched types"),
            "edited file must report its new error: {edited}"
        );
        assert_eq!(outputs[1].text_only(), "Edited s1.rs");
        let last = outputs[2].text_only();
        assert!(
            last.contains("[lsp-diagnostics: 1 new error(s) in other open files after this edit]")
                && last.contains("b.rs:L1: [E0308] caller broken by a.rs"),
            "the wave must report the caller it broke: {last}"
        );

        // Three edits whose server stays silent wait one budget (400 ms), not three.
        let (silent, elapsed) = run_wave(["s1.rs", "s2.rs", "s3.rs"]).await;
        assert!(
            elapsed >= Duration::from_millis(380) && elapsed < Duration::from_millis(1_000),
            "three silent edits must share one 400 ms wait, took {elapsed:?}"
        );
        for out in &silent {
            assert!(
                !out.text_only().contains("lsp-diagnostics"),
                "errors already reported must not be repeated: {}",
                out.text_only()
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
