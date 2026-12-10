//! Opt-in OS-sandboxed persistent Python REPL extension for Carnot (`carnot-ext-repl`).
//!
//! Gives the agent a stateful `CPython` kernel whose variables, imports, and helper functions
//! persist across tool calls AND survive context compaction (via `Module::compaction_state_note`),
//! while executing strictly inside Carnot's fail-closed OS sandbox (`carnot-sandbox`: macOS
//! Seatbelt, Linux `bwrap`, or Linux Landlock) with zero startup cost when unused (lazy spawn on
//! first tool call) and full CAS spilling + secret redaction. Zero `unsafe` code.

use base64::Engine as _;
use carnot_cas::{CasStore, shape_command_output_with_redaction};
use carnot_core::{CarnotError, Result, ToolEffects, ToolOutput, ToolSpec};
use carnot_ext::Module;
use carnot_sandbox::{SandboxPolicy, build_sandboxed_shell_in_dir};
use carnot_tools::{BoxFuture, Tool};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio_util::sync::CancellationToken;

const KERNEL_PY: &str = include_str!("kernel.py");
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_TIMEOUT_SECS: u64 = 300;
const STARTUP_TIMEOUT_MS: u64 = 15_000;
const INTERRUPT_GRACE_MS: u64 = 1_500;
const MAX_PROTO_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_NATIVE_STDERR_BYTES: usize = 256 * 1024;

/// Configuration for the persistent OS-sandboxed `PythonRepl` extension.
#[derive(Debug, Clone)]
pub struct PythonReplConfig {
    /// Optional explicit Python interpreter binary (defaults to `python3`, preferring
    /// `$VIRTUAL_ENV/bin/python3` when set in the environment).
    pub python_bin: Option<String>,
    /// Default per-cell timeout in seconds (clamped to `1..=300`, default `60`).
    pub default_timeout_secs: u64,
    /// Hard maximum per-cell timeout in seconds (default `300`).
    pub max_timeout_secs: u64,
    /// Whether `PythonRepl` is deferred behind `ToolSearch` (`false` by default when explicitly
    /// enabled so the agent can immediately reach for it on data/math/iterative tasks).
    pub defer_loading: bool,
    /// When `true` (default), `PythonReplModule` probes `$VIRTUAL_ENV` and `$PATH` with pure
    /// filesystem `stat()` checks (< 0.05 ms, zero subprocesses) at registration time and omits
    /// the `PythonRepl` tool when no executable Python interpreter is present on the host.
    pub require_python_on_path: bool,
    /// Extra environment variables forwarded into the sandboxed Python kernel.
    pub extra_env: BTreeMap<String, String>,
}

impl Default for PythonReplConfig {
    fn default() -> Self {
        Self {
            python_bin: None,
            default_timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_timeout_secs: MAX_TIMEOUT_SECS,
            defer_loading: false,
            require_python_on_path: true,
            extra_env: BTreeMap::new(),
        }
    }
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
}

#[cfg(unix)]
fn bwrap_mounted_roots(workspace_root: &Path, sandbox: &SandboxPolicy) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt"]
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();
    for env_k in ["CARGO_HOME", "RUSTUP_HOME", "GOPATH", "VIRTUAL_ENV"] {
        if let Some(v) = std::env::var_os(env_k)
            && !v.is_empty()
        {
            let p = PathBuf::from(v);
            if p.is_dir() {
                roots.push(p);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        for rel in [".cargo", ".rustup"] {
            let p = home.join(rel);
            if p.is_dir() {
                roots.push(p);
            }
        }
    }
    roots.push(workspace_root.to_path_buf());
    roots.extend(sandbox.extra_writable_roots.iter().cloned());
    roots
}

#[cfg(unix)]
fn path_under_any_root(candidate: &Path, roots: &[PathBuf]) -> bool {
    let under = |p: &Path| {
        roots.iter().any(|r| {
            p.starts_with(r)
                || r.canonicalize()
                    .is_ok_and(|canon_r| p.starts_with(&canon_r))
        })
    };
    if !under(candidate) {
        return false;
    }
    match candidate.canonicalize() {
        Ok(target) => under(&target),
        Err(_) => false,
    }
}

#[cfg(unix)]
fn is_visible_candidate(path: &Path, bwrap_roots: Option<&[PathBuf]>) -> bool {
    if !is_executable_file(path) {
        return false;
    }
    match bwrap_roots {
        Some(roots) => path_under_any_root(path, roots),
        None => true,
    }
}

#[cfg(unix)]
fn resolve_executable(
    name: &str,
    workspace_root: &Path,
    path_var: Option<&str>,
    bwrap_roots: Option<&[PathBuf]>,
) -> bool {
    const POSIX_DEFAULT_PATH: &str = "/usr/local/bin:/usr/bin:/bin";
    let candidate = Path::new(name);
    if name.contains('/') {
        let resolved = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            workspace_root.join(candidate)
        };
        return is_visible_candidate(&resolved, bwrap_roots);
    }
    let effective_path = path_var.unwrap_or(POSIX_DEFAULT_PATH);
    for raw_dir in effective_path.split(':') {
        let dir = if raw_dir.is_empty() {
            workspace_root.to_path_buf()
        } else {
            let p = Path::new(raw_dir);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                workspace_root.join(p)
            }
        };
        if is_visible_candidate(&dir.join(name), bwrap_roots) {
            return true;
        }
    }
    false
}

#[cfg(unix)]
fn lookup_env_string(extra_env: &BTreeMap<String, String>, key: &str) -> Option<String> {
    if let Some(v) = extra_env.get(key) {
        return Some(v.clone());
    }
    std::env::var_os(key).map(|v| v.to_string_lossy().into_owned())
}

#[cfg(unix)]
fn probe_python(
    workspace_root: &Path,
    config: &PythonReplConfig,
    bwrap_roots: Option<&[PathBuf]>,
) -> bool {
    let path_var = lookup_env_string(&config.extra_env, "PATH");
    if let Some(bin) = config.python_bin.as_deref().map(str::trim)
        && !bin.is_empty()
    {
        return resolve_executable(bin, workspace_root, path_var.as_deref(), bwrap_roots);
    }
    let venv = lookup_env_string(&config.extra_env, "VIRTUAL_ENV");
    if let Some(venv_dir) = venv.filter(|v| !v.is_empty()) {
        let venv_path = Path::new(&venv_dir);
        let base = if venv_path.is_absolute() {
            venv_path.to_path_buf()
        } else {
            workspace_root.join(venv_path)
        };
        if is_visible_candidate(&base.join("bin").join("python3"), bwrap_roots) {
            return true;
        }
    }
    resolve_executable("python3", workspace_root, path_var.as_deref(), bwrap_roots)
}

/// Checks via pure filesystem `stat()` calls (zero subprocesses) whether the configured Python
/// interpreter (`python_bin`, `$VIRTUAL_ENV/bin/python3`, or `python3` on `$PATH`) exists and is
/// executable on the host. Honors `PATH` / `VIRTUAL_ENV` overrides in `config.extra_env` first.
/// Returns `false` on non-Unix platforms because the sandboxed kernel launches via `/bin/sh`.
pub fn is_python_available_in(workspace_root: &Path, config: &PythonReplConfig) -> bool {
    #[cfg(unix)]
    {
        probe_python(workspace_root, config, None)
    }
    #[cfg(not(unix))]
    {
        let _ = (workspace_root, config);
        false
    }
}

/// Like [`is_python_available_in`], and when running under Linux `bwrap` sandboxing also verifies
/// that the resolved interpreter (and its canonical symlink target) lives inside a mounted root.
pub fn is_python_available_for_sandbox(
    workspace_root: &Path,
    sandbox: &SandboxPolicy,
    config: &PythonReplConfig,
) -> bool {
    #[cfg(unix)]
    {
        let bwrap_roots = (sandbox.enabled
            && cfg!(target_os = "linux")
            && carnot_sandbox::detect_sandbox_backend().backend == "bwrap")
            .then(|| bwrap_mounted_roots(workspace_root, sandbox));
        probe_python(workspace_root, config, bwrap_roots.as_deref())
    }
    #[cfg(not(unix))]
    {
        let _ = (workspace_root, sandbox, config);
        false
    }
}

#[derive(Debug, Deserialize)]
struct KernelReady {
    op: String,
    #[serde(default)]
    python: String,
}

#[derive(Debug, Deserialize)]
struct KernelResponse {
    id: u64,
    ok: bool,
    #[serde(default)]
    interrupted: bool,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(default)]
    native_out: String,
    #[serde(default)]
    result: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    duration_ms: u64,
    #[serde(default)]
    vars: Vec<String>,
}

struct LiveKernel {
    child: Child,
    #[cfg(unix)]
    pgid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    native_stderr: Arc<Mutex<VecDeque<u8>>>,
    stderr_task: tokio::task::JoinHandle<()>,
    next_id: u64,
    python_version: String,
}

impl std::fmt::Debug for LiveKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveKernel")
            .field("python_version", &self.python_version)
            .field("next_id", &self.next_id)
            .finish_non_exhaustive()
    }
}

impl LiveKernel {
    async fn spawn(
        sandbox: &SandboxPolicy,
        workspace_root: &Path,
        config: &PythonReplConfig,
    ) -> std::result::Result<Self, String> {
        let mut env = config.extra_env.clone();
        env.insert(
            "CARNOT_REPL_KERNEL_B64".into(),
            base64::engine::general_purpose::STANDARD.encode(KERNEL_PY.as_bytes()),
        );
        env.entry("PYTHONIOENCODING".into())
            .or_insert_with(|| "utf-8".into());
        env.entry("PYTHONDONTWRITEBYTECODE".into())
            .or_insert_with(|| "1".into());
        env.entry("MPLBACKEND".into())
            .or_insert_with(|| "Agg".into());

        let bootstrap = "import base64,os; exec(compile(base64.b64decode(os.environ.pop('CARNOT_REPL_KERNEL_B64')).decode('utf-8'), '<carnot_repl>', 'exec'))";
        let quoted_bootstrap = shell_single_quote(bootstrap);
        let shell_cmd = match config.python_bin.as_deref().map(str::trim) {
            Some(bin) if !bin.is_empty() => format!(
                "exec {} -u -B -c {quoted_bootstrap}",
                shell_single_quote(bin)
            ),
            _ => format!(
                "if [ -n \"${{VIRTUAL_ENV:-}}\" ] && [ -x \"${{VIRTUAL_ENV}}/bin/python3\" ]; then exec \"${{VIRTUAL_ENV}}/bin/python3\" -u -B -c {quoted_bootstrap}; else exec python3 -u -B -c {quoted_bootstrap}; fi"
            ),
        };

        let mut cmd = build_sandboxed_shell_in_dir(sandbox, &shell_cmd, workspace_root, &env)?;
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn sandboxed PythonRepl kernel: {e}"))?;
        #[cfg(unix)]
        let pgid = child.id();

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "PythonRepl child stdin missing".to_string())?;
        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| "PythonRepl child stdout missing".to_string())?;
        let stderr_pipe = child.stderr.take();

        let native_stderr = Arc::new(Mutex::new(VecDeque::new()));
        let stderr_buf = Arc::clone(&native_stderr);
        let stderr_task = tokio::spawn(async move {
            let Some(mut err) = stderr_pipe else {
                return;
            };
            let mut chunk = [0u8; 4096];
            loop {
                match err.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut g = stderr_buf
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.extend(&chunk[..n]);
                        if g.len() > MAX_NATIVE_STDERR_BYTES {
                            let excess = g.len() - MAX_NATIVE_STDERR_BYTES;
                            g.drain(..excess);
                        }
                    }
                }
            }
        });

        let mut kernel = Self {
            child,
            #[cfg(unix)]
            pgid,
            stdin,
            stdout: BufReader::new(stdout_pipe),
            native_stderr,
            stderr_task,
            next_id: 1,
            python_version: String::new(),
        };

        let ready_line = tokio::time::timeout(
            Duration::from_millis(STARTUP_TIMEOUT_MS),
            read_bounded_line(&mut kernel.stdout, MAX_PROTO_LINE_BYTES),
        )
        .await;

        match ready_line {
            Ok(Ok(Some(line))) => {
                let ready: KernelReady = serde_json::from_str(&line).map_err(|e| {
                    let stderr_note = kernel.take_native_stderr();
                    format!(
                        "PythonRepl kernel failed handshake ({e}): {line}{}",
                        if stderr_note.is_empty() {
                            String::new()
                        } else {
                            format!("\nstderr:\n{stderr_note}")
                        }
                    )
                })?;
                if ready.op != "ready" {
                    kernel.terminate().await;
                    return Err(format!(
                        "PythonRepl unexpected handshake message: {}",
                        ready.op
                    ));
                }
                kernel.python_version = ready.python;
                Ok(kernel)
            }
            Ok(Ok(None)) => {
                let stderr_note = kernel.take_native_stderr();
                kernel.terminate().await;
                Err(format!(
                    "PythonRepl kernel exited before ready (is python3 installed?){}",
                    if stderr_note.is_empty() {
                        String::new()
                    } else {
                        format!(":\n{stderr_note}")
                    }
                ))
            }
            Ok(Err(e)) => {
                kernel.terminate().await;
                Err(format!("PythonRepl handshake I/O error: {e}"))
            }
            Err(_) => {
                kernel.terminate().await;
                Err(format!(
                    "PythonRepl kernel timed out starting after {STARTUP_TIMEOUT_MS}ms"
                ))
            }
        }
    }

    fn take_native_stderr(&self) -> String {
        let mut g = self
            .native_stderr
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.is_empty() {
            return String::new();
        }
        let bytes: Vec<u8> = g.drain(..).collect();
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    #[cfg(unix)]
    fn signal_interrupt(&self) {
        if let Some(pgid) = self.pgid {
            signal_process_group(pgid, rustix::process::Signal::INT);
        }
    }

    #[cfg(not(unix))]
    fn signal_interrupt(&self) {
        let _ = self;
    }

    async fn terminate(&mut self) {
        self.stderr_task.abort();
        #[cfg(unix)]
        if let Some(pgid) = self.pgid {
            signal_process_group(pgid, rustix::process::Signal::TERM);
            tokio::time::sleep(Duration::from_millis(80)).await;
            signal_process_group(pgid, rustix::process::Signal::KILL);
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for LiveKernel {
    fn drop(&mut self) {
        self.stderr_task.abort();
        #[cfg(unix)]
        if let Some(pgid) = self.pgid {
            signal_process_group(pgid, rustix::process::Signal::KILL);
        }
        let _ = self.child.start_kill();
    }
}

#[cfg(unix)]
fn signal_process_group(raw_pid: u32, sig: rustix::process::Signal) {
    if let Ok(signed) = i32::try_from(raw_pid)
        && let Some(pid) = rustix::process::Pid::from_raw(signed)
    {
        let _ = rustix::process::kill_process_group(pid, sig);
    }
}

fn shell_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

async fn read_bounded_line(
    reader: &mut BufReader<ChildStdout>,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::with_capacity(1024);
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_bytes {
                reader.consume(pos + 1);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("PythonRepl response exceeded {max_bytes} bytes limit"),
                ));
            }
            buf.extend_from_slice(&avail[..pos]);
            reader.consume(pos + 1);
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        if buf.len() + avail.len() > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("PythonRepl response exceeded {max_bytes} bytes limit"),
            ));
        }
        let len = avail.len();
        buf.extend_from_slice(avail);
        reader.consume(len);
    }
}

enum CellWaitResult {
    Line(std::io::Result<Option<String>>),
    TimedOut,
    Cancelled,
}

/// Clears `live_vars` if an in-flight `run_cell` future is dropped before completing cleanly
/// (e.g. cancelled by the outer tool runner), matching the dropped in-flight `LiveKernel`.
struct ClearVarsOnDrop<'a> {
    vars: &'a Mutex<Vec<String>>,
    armed: bool,
}

impl Drop for ClearVarsOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.vars
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
    }
}

/// Persistent, OS-sandboxed Python REPL tool.
pub struct PythonReplTool {
    workspace_root: PathBuf,
    sandbox: SandboxPolicy,
    cas: Arc<CasStore>,
    cas_handles: bool,
    spill_threshold: usize,
    preview_max: usize,
    redact_secrets: bool,
    config: PythonReplConfig,
    kernel: tokio::sync::Mutex<Option<LiveKernel>>,
    live_vars: Arc<Mutex<Vec<String>>>,
}

impl std::fmt::Debug for PythonReplTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PythonReplTool")
            .field("workspace_root", &self.workspace_root)
            .field("sandbox_enabled", &self.sandbox.enabled)
            .field("defer_loading", &self.config.defer_loading)
            .finish_non_exhaustive()
    }
}

impl PythonReplTool {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors BashTool constructor for sandbox + CAS + redaction wiring"
    )]
    pub fn new(
        workspace_root: PathBuf,
        sandbox: SandboxPolicy,
        cas: Arc<CasStore>,
        cas_handles: bool,
        spill_threshold: usize,
        preview_max: usize,
        redact_secrets: bool,
        config: PythonReplConfig,
    ) -> Self {
        Self {
            workspace_root,
            sandbox,
            cas,
            cas_handles,
            spill_threshold,
            preview_max,
            redact_secrets,
            config,
            kernel: tokio::sync::Mutex::new(None),
            live_vars: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns a compact summary of live `__main__` variables in the persistent kernel, or `None`
    /// if the REPL has not been used or has no user-defined variables.
    pub fn state_summary(&self) -> Option<String> {
        let vars = self
            .live_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if vars.is_empty() {
            return None;
        }
        Some(format!("PythonRepl live variables: {}", vars.join(", ")))
    }

    fn update_vars(&self, vars: Vec<String>) {
        *self
            .live_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = vars;
    }

    fn format_shaped(&self, raw: &str) -> Result<(String, Option<String>, usize)> {
        let shaped = shape_command_output_with_redaction(
            Some("PythonRepl"),
            raw,
            self.cas_handles.then_some(self.cas.as_ref()),
            self.spill_threshold,
            self.preview_max,
            self.redact_secrets,
        )?;
        let saved = shaped.raw_bytes.saturating_sub(shaped.shaped_bytes);
        Ok((shaped.text, shaped.spilled.map(|h| h.rel_path), saved))
    }

    async fn take_or_spawn_kernel(
        &self,
        slot: &mut Option<LiveKernel>,
    ) -> std::result::Result<LiveKernel, String> {
        if let Some(k) = slot.take() {
            return Ok(k);
        }
        LiveKernel::spawn(&self.sandbox, &self.workspace_root, &self.config).await
    }

    async fn run_cell(&self, input: Value, cancel: CancellationToken) -> Result<ToolOutput> {
        let reset = input.get("reset").and_then(Value::as_bool).unwrap_or(false);
        let code = input.get("code").and_then(Value::as_str).unwrap_or("");
        if !reset && code.trim().is_empty() {
            return Ok(ToolOutput::err_text(
                "PythonRepl requires non-empty `code` (or `reset: true`)",
            ));
        }

        let max_secs = self.config.max_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        let default_secs = self.config.default_timeout_secs.clamp(1, max_secs);
        let timeout_secs = input
            .get("timeout")
            .and_then(Value::as_u64)
            .filter(|&s| s > 0)
            .map_or(default_secs, |s| s.clamp(1, max_secs));

        let mut slot = self.kernel.lock().await;
        if reset {
            if let Some(mut old) = slot.take() {
                old.terminate().await;
            }
            self.update_vars(Vec::new());
            if code.trim().is_empty() {
                return Ok(ToolOutput::ok_text("[PythonRepl namespace reset]")
                    .with_details(json!({"reset": true, "vars": []})));
            }
        }

        // Take ownership of the kernel out of `slot` for the duration of the cell so if this
        // future is dropped mid-flight (cancellation by the tool loop), the kernel is killed on
        // drop and never left in `slot` with an unread desynced response.
        let mut kernel = match self.take_or_spawn_kernel(&mut slot).await {
            Ok(k) => k,
            Err(msg) => return Ok(ToolOutput::err_text(msg)),
        };
        let mut vars_guard = ClearVarsOnDrop {
            vars: &self.live_vars,
            armed: true,
        };

        // Drain any leftover process-level stderr before running the cell.
        let _ = kernel.take_native_stderr();
        let req_id = kernel.next_id;
        kernel.next_id = kernel.next_id.saturating_add(1);
        let req_line = json!({
            "id": req_id,
            "op": "exec",
            "code": code,
            "timeout_s": timeout_secs,
        })
        .to_string();

        let started = Instant::now();
        let write_res = async {
            kernel.stdin.write_all(req_line.as_bytes()).await?;
            kernel.stdin.write_all(b"\n").await?;
            kernel.stdin.flush().await
        }
        .await;
        if let Err(e) = write_res {
            kernel.terminate().await;
            return Ok(ToolOutput::err_text(format!(
                "PythonRepl kernel connection broken ({e}); kernel reset for next call"
            )));
        }

        // Allow a short margin past in-process `SIGALRM` (`timeout_s`) so graceful timeout works
        // even inside `bwrap --new-session`, while still enforcing an outer host-side kill cap.
        let outer_timeout = Duration::from_secs(timeout_secs) + Duration::from_millis(500);
        let wait_res = tokio::select! {
            biased;
            () = cancel.cancelled() => CellWaitResult::Cancelled,
            res = read_bounded_line(&mut kernel.stdout, MAX_PROTO_LINE_BYTES) => CellWaitResult::Line(res),
            () = tokio::time::sleep(outer_timeout) => CellWaitResult::TimedOut,
        };

        let response_line = match wait_res {
            CellWaitResult::Line(res) => res,
            CellWaitResult::TimedOut | CellWaitResult::Cancelled => {
                let was_cancel = matches!(wait_res, CellWaitResult::Cancelled);
                // Try graceful SIGINT first so previous variables survive cleanly where possible.
                kernel.signal_interrupt();
                let grace = tokio::time::timeout(
                    Duration::from_millis(INTERRUPT_GRACE_MS),
                    read_bounded_line(&mut kernel.stdout, MAX_PROTO_LINE_BYTES),
                )
                .await;
                if was_cancel {
                    let synced_vars = match grace {
                        Ok(Ok(Some(line))) => serde_json::from_str::<KernelResponse>(&line)
                            .ok()
                            .filter(|r| r.id == req_id)
                            .map(|r| r.vars),
                        _ => None,
                    };
                    if let Some(vars) = synced_vars {
                        self.update_vars(vars);
                        vars_guard.armed = false;
                        *slot = Some(kernel);
                    } else {
                        kernel.terminate().await;
                    }
                    return Err(CarnotError::Cancelled);
                }
                if let Ok(Ok(Some(line))) = grace {
                    Ok(Some(line))
                } else {
                    let native_err = kernel.take_native_stderr();
                    kernel.terminate().await;
                    let mut msg = format!(
                        "PythonRepl timed out after {timeout_secs}s and ignored interrupt; kernel restarted (previous variables cleared)."
                    );
                    if !native_err.is_empty() {
                        let _ = write!(msg, "\n{native_err}");
                    }
                    let (shaped, handle, bytes_saved) = self.format_shaped(&msg)?;
                    return Ok(ToolOutput::err_text(shaped).with_details(json!({
                        "timed_out": true,
                        "kernel_restarted": true,
                        "handle": handle,
                        "bytes_saved": bytes_saved,
                    })));
                }
            }
        };

        let native_stderr = kernel.take_native_stderr();
        let line = match response_line {
            Ok(Some(l)) => l,
            Ok(None) => {
                kernel.terminate().await;
                let mut msg = "PythonRepl kernel exited unexpectedly; kernel reset for next call."
                    .to_string();
                if !native_stderr.is_empty() {
                    let _ = write!(msg, "\n{native_stderr}");
                }
                let (shaped, _, _) = self.format_shaped(&msg)?;
                return Ok(ToolOutput::err_text(shaped).with_details(json!({
                    "kernel_restarted": true,
                })));
            }
            Err(e) => {
                kernel.terminate().await;
                return Ok(ToolOutput::err_text(format!(
                    "PythonRepl protocol read error ({e}); kernel restarted."
                )));
            }
        };

        let resp: KernelResponse = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                kernel.terminate().await;
                return Ok(ToolOutput::err_text(format!(
                    "PythonRepl malformed kernel JSON ({e}); kernel restarted."
                )));
            }
        };
        if resp.id != req_id {
            kernel.terminate().await;
            return Ok(ToolOutput::err_text(format!(
                "PythonRepl protocol desync (expected id {req_id}, got {}); kernel restarted.",
                resp.id
            )));
        }

        let py_ver = kernel.python_version.clone();
        self.update_vars(resp.vars.clone());
        vars_guard.armed = false;
        *slot = Some(kernel);
        drop(slot);

        let mut raw = String::new();
        if !resp.stdout.is_empty() {
            raw.push_str(&resp.stdout);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }
        if !resp.stderr.is_empty() {
            raw.push_str(&resp.stderr);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }
        if !resp.native_out.is_empty() {
            raw.push_str(&resp.native_out);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }
        if !native_stderr.is_empty() {
            raw.push_str(&native_stderr);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }
        if let Some(ref res_repr) = resp.result
            && !res_repr.is_empty()
        {
            raw.push_str(res_repr);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }
        if let Some(ref err_text) = resp.error
            && !err_text.is_empty()
        {
            raw.push_str(err_text);
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
        }

        let (shaped, handle, bytes_saved) = self.format_shaped(raw.trim_end_matches('\n'))?;
        let elapsed_ms = if resp.duration_ms > 0 {
            resp.duration_ms
        } else {
            u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
        };
        let status = if resp.ok {
            "ok"
        } else if resp.interrupted {
            "interrupted"
        } else {
            "error"
        };

        let mut body = String::with_capacity(shaped.len() + 128);
        if !shaped.is_empty() {
            body.push_str(&shaped);
            body.push('\n');
        }
        let _ = write!(
            body,
            "[PythonRepl {status} | py {py_ver} | {elapsed_ms}ms | {} var(s)]",
            resp.vars.len()
        );

        let details = json!({
            "ok": resp.ok,
            "interrupted": resp.interrupted,
            "duration_ms": elapsed_ms,
            "python_version": py_ver,
            "vars": resp.vars,
            "handle": handle,
            "bytes_saved": bytes_saved,
        });
        if resp.ok {
            Ok(ToolOutput::ok_text(body).with_details(details))
        } else {
            Ok(ToolOutput::err_text(body).with_details(details))
        }
    }
}

impl Tool for PythonReplTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "PythonRepl".into(),
            description: "Run Python in a persistent OS-sandboxed workspace REPL. Variables, imports, DataFrames, arrays, and functions stay live across calls and survive compaction (last expression auto-prints; pass `reset: true` to clear state). Prefer PythonRepl over one-shot `python3 -c` Bash calls for iterative math, scientific computing, data analysis, parsing, and verification.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in the persistent namespace"
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Seconds (default 60, max 300)"
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "Restart and clear the persistent Python namespace"
                    }
                }
            }),
            defer_loading: self.config.defer_loading,
        }
    }

    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::serial()
    }

    fn execute(
        &self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        Box::pin(async move { self.run_cell(input, cancel).await })
    }
}

/// Official `PythonRepl` module registering the persistent OS-sandboxed Python REPL tool and
/// exporting live variable state across compaction.
#[derive(Debug)]
pub struct PythonReplModule {
    tool: Arc<PythonReplTool>,
    available: bool,
}

impl PythonReplModule {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PythonReplTool::new wiring"
    )]
    pub fn new(
        workspace_root: PathBuf,
        sandbox: SandboxPolicy,
        cas: Arc<CasStore>,
        cas_handles: bool,
        spill_threshold: usize,
        preview_max: usize,
        redact_secrets: bool,
        config: PythonReplConfig,
    ) -> Self {
        let available = !config.require_python_on_path
            || is_python_available_for_sandbox(&workspace_root, &sandbox, &config);
        let tool = Arc::new(PythonReplTool::new(
            workspace_root,
            sandbox,
            cas,
            cas_handles,
            spill_threshold,
            preview_max,
            redact_secrets,
            config,
        ));
        Self { tool, available }
    }

    /// Returns whether the module registered `PythonRepl` (true unless `require_python_on_path`
    /// is enabled and no executable Python interpreter was found on the host).
    pub fn is_available(&self) -> bool {
        self.available
    }
}

impl Module for PythonReplModule {
    fn name(&self) -> &'static str {
        "repl"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        if self.available {
            vec![Arc::clone(&self.tool) as Arc<dyn Tool>]
        } else {
            Vec::new()
        }
    }

    fn compaction_state_note(&self) -> carnot_ext::BoxFuture<'_, Result<Option<String>>> {
        let note = self.tool.state_summary();
        Box::pin(async move { Ok(note) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_repl(sandbox_enabled: bool) -> (PythonReplTool, PathBuf) {
        let dir = std::env::temp_dir().join(format!("carnot-repl-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cas = Arc::new(CasStore::open(&dir).expect("cas"));
        let sandbox = SandboxPolicy::for_workspace(dir.clone(), sandbox_enabled, false);
        let tool = PythonReplTool::new(
            dir.clone(),
            sandbox,
            cas,
            true,
            4096,
            2048,
            true,
            PythonReplConfig::default(),
        );
        (tool, dir)
    }

    #[tokio::test]
    async fn persistent_state_auto_repr_fd_isolation_sigint_and_reset() {
        let (tool, dir) = test_repl(false);
        assert!(
            tool.state_summary().is_none(),
            "unused PythonRepl must report no compaction state"
        );

        // 1. State + imports + functions persist across cells; bare final expression auto-prints.
        let r1 = tool
            .execute(
                json!({"code": "import math\ndef hypot3(a, b): return math.hypot(a, b)\ndata = [3, 4]\nhypot3(*data)"}),
                CancellationToken::new(),
            )
            .await
            .expect("cell 1");
        assert!(!r1.is_error, "cell 1 failed: {}", r1.text_only());
        assert!(
            r1.text_only().contains("5.0"),
            "last expression must auto-repr: {}",
            r1.text_only()
        );
        let summary = tool
            .state_summary()
            .expect("state summary must exist after binding vars");
        assert!(
            summary.contains("data: list(len=2)") && summary.contains("hypot3: fn"),
            "unexpected compaction state summary: {summary}"
        );

        // 2. Subsequent cell reuses prior variables/functions AND C-level fd 1 writes don't break NDJSON!
        let r2 = tool
            .execute(
                json!({"code": "import os\nos.write(1, b'raw-fd1-noise\\n')\nhypot3(data[0] * 2, data[1] * 2)"}),
                CancellationToken::new(),
            )
            .await
            .expect("cell 2");
        assert!(!r2.is_error, "cell 2 failed: {}", r2.text_only());
        assert!(
            r2.text_only().contains("10.0") && r2.text_only().contains("raw-fd1-noise"),
            "persistent state + isolated fd1 capture must both work: {}",
            r2.text_only()
        );

        // 3. SystemExit is intercepted cleanly without killing the kernel.
        let r3 = tool
            .execute(
                json!({"code": "raise SystemExit(2)"}),
                CancellationToken::new(),
            )
            .await
            .expect("cell 3");
        assert!(r3.is_error, "SystemExit must report cell error");
        let r4 = tool
            .execute(json!({"code": "data"}), CancellationToken::new())
            .await
            .expect("cell 4");
        assert!(
            !r4.is_error && r4.text_only().contains("[3, 4]"),
            "vars must survive SystemExit"
        );

        // 4. Timeout triggers SIGINT interrupt while preserving prior variables on Unix.
        #[cfg(unix)]
        {
            let r_to = tool
                .execute(
                    json!({"code": "import time\ntime.sleep(10)", "timeout": 1}),
                    CancellationToken::new(),
                )
                .await
                .expect("timeout cell");
            assert!(r_to.is_error, "timed out cell must fail");
            assert_eq!(
                r_to.details["interrupted"],
                true,
                "graceful SIGINT must interrupt sleep: {}",
                r_to.text_only()
            );
            let r_after = tool
                .execute(json!({"code": "sum(data)"}), CancellationToken::new())
                .await
                .expect("post-timeout cell");
            assert!(
                !r_after.is_error && r_after.text_only().contains('7'),
                "variables must survive graceful SIGINT timeout: {}",
                r_after.text_only()
            );
        }

        // 5. `reset: true` wipes namespace cleanly.
        let r_reset = tool
            .execute(json!({"reset": true}), CancellationToken::new())
            .await
            .expect("reset");
        assert!(!r_reset.is_error);
        assert!(
            tool.state_summary().is_none(),
            "reset must clear state summary"
        );
        let r_post = tool
            .execute(
                json!({"code": "'data' in globals()"}),
                CancellationToken::new(),
            )
            .await
            .expect("post reset");
        assert!(
            !r_post.is_error && r_post.text_only().contains("False"),
            "reset must clear previous namespace: {}",
            r_post.text_only()
        );

        // 6. Dropping an in-flight cell future cleanly kills and respawns on next call (no desync).
        let dropped = tokio::time::timeout(
            Duration::from_millis(120),
            tool.execute(
                json!({"code": "import time\ntime.sleep(5)\n'never'"}),
                CancellationToken::new(),
            ),
        )
        .await;
        assert!(
            dropped.is_err(),
            "outer timeout must drop in-flight cell future"
        );
        let recovered = tool
            .execute(json!({"code": "6 * 7"}), CancellationToken::new())
            .await
            .expect("post-drop recovery cell");
        assert!(
            !recovered.is_error && recovered.text_only().contains("42"),
            "kernel must cleanly respawn after dropped future without protocol desync: {}",
            recovered.text_only()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn sandboxed_repl_blocks_writes_outside_workspace() {
        if !carnot_sandbox::detect_sandbox_backend().available {
            return;
        }
        let dir = std::env::temp_dir().join(format!("carnot-repl-sb-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join(".git")).expect("mkdir .git");
        let cas = Arc::new(CasStore::open(&dir).expect("cas"));
        let sandbox = SandboxPolicy::for_workspace(dir.clone(), true, false);
        let tool = PythonReplTool::new(
            dir.clone(),
            sandbox,
            cas,
            true,
            4096,
            2048,
            true,
            PythonReplConfig::default(),
        );

        // 1. Writing outside workspace (`/tmp/...`) must NEVER reach the host filesystem
        //    (macOS Seatbelt denies it directly; Linux bwrap isolates `/tmp` in a private tmpfs).
        let outside =
            std::env::temp_dir().join(format!("carnot-repl-outside-{}.txt", uuid::Uuid::new_v4()));
        let code_out = format!(
            "open({:?}, 'w').write('escaped')",
            outside.to_string_lossy()
        );
        let _ = tool
            .execute(json!({"code": code_out}), CancellationToken::new())
            .await
            .expect("sandboxed outside probe");
        assert!(
            !outside.exists(),
            "OS sandbox must prevent writes from reaching host filesystem outside workspace"
        );

        // 2. Writing into `<workspace>/.git` (mounted read-only on Seatbelt, bwrap, and Landlock)
        //    must fail with an OS permission error on every sandbox backend.
        let git_probe = dir.join(".git").join("escaped.txt");
        let out = tool
            .execute(
                json!({"code": "open('.git/escaped.txt', 'w').write('nope')"}),
                CancellationToken::new(),
            )
            .await
            .expect("sandboxed .git probe");
        assert!(
            out.is_error && !git_probe.exists(),
            "OS sandbox must block writes into read-only .git: {}",
            out.text_only()
        );

        // 3. In-process SIGALRM timeout must still interrupt cleanly inside the OS sandbox
        //    (including Linux `bwrap --new-session`) while preserving live variables.
        #[cfg(unix)]
        {
            let _ = tool
                .execute(json!({"code": "keep_me = 123"}), CancellationToken::new())
                .await
                .expect("seed sandboxed var");
            let timed = tool
                .execute(
                    json!({"code": "import time\ntime.sleep(10)", "timeout": 1}),
                    CancellationToken::new(),
                )
                .await
                .expect("sandboxed timeout cell");
            assert!(
                timed.is_error && timed.details["interrupted"] == true,
                "sandboxed SIGALRM timeout must interrupt cleanly: {}",
                timed.text_only()
            );
            let after = tool
                .execute(json!({"code": "keep_me"}), CancellationToken::new())
                .await
                .expect("sandboxed post-timeout cell");
            assert!(
                !after.is_error && after.text_only().contains("123"),
                "sandboxed variables must survive timeout: {}",
                after.text_only()
            );
        }

        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn python_availability_probe_gates_module_registration() {
        let dir = std::env::temp_dir().join(format!("carnot-repl-probe-{}", uuid::Uuid::new_v4()));
        let bin_dir = dir.join("fake-bin");
        let venv_bin = dir.join("venv").join("bin");
        std::fs::create_dir_all(&bin_dir).expect("mkdir bin");
        std::fs::create_dir_all(&venv_bin).expect("mkdir venv");
        let cas = Arc::new(CasStore::open(&dir).expect("cas"));
        let sandbox = SandboxPolicy::for_workspace(dir.clone(), false, false);

        // 1. Bare container (empty PATH + empty VIRTUAL_ENV) omits PythonRepl cleanly.
        let mut bare_cfg = PythonReplConfig::default();
        bare_cfg.extra_env.insert("PATH".into(), String::new());
        bare_cfg
            .extra_env
            .insert("VIRTUAL_ENV".into(), String::new());
        assert!(!is_python_available_in(&dir, &bare_cfg));
        let bare_mod = PythonReplModule::new(
            dir.clone(),
            sandbox.clone(),
            Arc::clone(&cas),
            true,
            4096,
            2048,
            true,
            bare_cfg.clone(),
        );
        assert!(!bare_mod.is_available());
        assert!(bare_mod.tools().is_empty());

        // 2. Escape hatch `require_python_on_path: false` registers unconditionally.
        let mut forced_cfg = bare_cfg.clone();
        forced_cfg.require_python_on_path = false;
        let forced_mod = PythonReplModule::new(
            dir.clone(),
            sandbox.clone(),
            Arc::clone(&cas),
            true,
            4096,
            2048,
            true,
            forced_cfg,
        );
        assert!(forced_mod.is_available());
        assert_eq!(forced_mod.tools().len(), 1);

        // 3. Non-executable file named `python3` on PATH is rejected on Unix; chmod +x accepts it.
        let fake_py = bin_dir.join("python3");
        std::fs::write(&fake_py, "#!/bin/sh\n").expect("write fake py");
        let mut path_cfg = bare_cfg.clone();
        path_cfg
            .extra_env
            .insert("PATH".into(), bin_dir.to_string_lossy().into_owned());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&fake_py, std::fs::Permissions::from_mode(0o644))
                .expect("chmod 644");
            assert!(
                !is_python_available_in(&dir, &path_cfg),
                "non-executable python3 must be ignored"
            );
            std::fs::set_permissions(&fake_py, std::fs::Permissions::from_mode(0o755))
                .expect("chmod 755");
        }
        assert!(is_python_available_in(&dir, &path_cfg));
        let path_mod =
            PythonReplModule::new(dir.clone(), sandbox, cas, true, 4096, 2048, true, path_cfg);
        assert!(path_mod.is_available());
        assert_eq!(path_mod.tools().len(), 1);

        // 4. `$VIRTUAL_ENV/bin/python3` satisfies availability even with empty PATH.
        let venv_py = venv_bin.join("python3");
        std::fs::write(&venv_py, "#!/bin/sh\n").expect("write venv py");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&venv_py, std::fs::Permissions::from_mode(0o755))
                .expect("chmod venv 755");
        }
        let mut venv_cfg = bare_cfg.clone();
        venv_cfg.extra_env.insert(
            "VIRTUAL_ENV".into(),
            dir.join("venv").to_string_lossy().into_owned(),
        );
        assert!(is_python_available_in(&dir, &venv_cfg));

        // 5. Explicit relative `python_bin` resolves against workspace_root.
        let mut custom_cfg = bare_cfg.clone();
        custom_cfg.python_bin = Some("venv/bin/python3".into());
        assert!(is_python_available_in(&dir, &custom_cfg));
        custom_cfg.python_bin = Some("venv/bin/does-not-exist".into());
        assert!(!is_python_available_in(&dir, &custom_cfg));

        // 6. Relative PATH entry and empty PATH segment resolve against workspace_root (not CWD).
        let mut rel_path_cfg = bare_cfg.clone();
        rel_path_cfg
            .extra_env
            .insert("PATH".into(), "fake-bin".into());
        assert!(is_python_available_in(&dir, &rel_path_cfg));
        let empty_ws = dir.join("empty-ws");
        std::fs::create_dir_all(&empty_ws).expect("mkdir empty-ws");
        assert!(
            !is_python_available_in(&empty_ws, &rel_path_cfg),
            "relative PATH entry must resolve against workspace_root"
        );
        // Empty PATH segment (`""`) means workspace_root in POSIX.
        assert!(!is_python_available_in(&empty_ws, &bare_cfg));
        assert!(is_python_available_in(&bin_dir, &bare_cfg));

        // 7. Linux bwrap visibility filter rejects paths outside mounted roots while skipping to
        //    mounted fallback entries on PATH.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let hidden_bin = dir.join("hidden-pyenv");
            let mounted_bin = dir.join("mounted-usr-bin");
            std::fs::create_dir_all(&hidden_bin).expect("mkdir hidden");
            std::fs::create_dir_all(&mounted_bin).expect("mkdir mounted");
            let hidden_py = hidden_bin.join("python3");
            let mounted_py = mounted_bin.join("python3");
            std::fs::write(&hidden_py, "#!/bin/sh\n").expect("write hidden");
            std::fs::write(&mounted_py, "#!/bin/sh\n").expect("write mounted");
            std::fs::set_permissions(&hidden_py, std::fs::Permissions::from_mode(0o755))
                .expect("chmod hidden");
            std::fs::set_permissions(&mounted_py, std::fs::Permissions::from_mode(0o755))
                .expect("chmod mounted");
            let roots = vec![mounted_bin.clone()];

            let mut only_hidden = bare_cfg.clone();
            only_hidden
                .extra_env
                .insert("PATH".into(), hidden_bin.to_string_lossy().into_owned());
            assert!(!probe_python(&empty_ws, &only_hidden, Some(&roots)));

            let mut hidden_then_mounted = bare_cfg;
            hidden_then_mounted.extra_env.insert(
                "PATH".into(),
                format!("{}:{}", hidden_bin.display(), mounted_bin.display()),
            );
            assert!(probe_python(&empty_ws, &hidden_then_mounted, Some(&roots)));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
