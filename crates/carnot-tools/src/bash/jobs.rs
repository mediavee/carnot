//! Background job registry, bounded output ring buffer, PTY handles, live progress throttling,
//! and safe process-group signal cleanup for `BashTool`.

use crate::ToolProgressSink;
use portable_pty::MasterPty;
use std::collections::HashMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, watch};
use tokio_util::sync::CancellationToken;

pub(super) const MAX_JOB_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const MAX_RETAINED_JOBS: usize = 64;
const PROGRESS_THROTTLE_MS: u64 = 120;
const PROGRESS_MAX_LINES: usize = 4;
const PROGRESS_MAX_CHARS: usize = 400;
pub(super) const DEFAULT_PTY_COLS: u16 = 120;
pub(super) const DEFAULT_PTY_ROWS: u16 = 36;

#[derive(Debug, Default)]
pub(super) struct BoundedOutput {
    /// Raw unread byte ring (O(1) front eviction capped at `MAX_JOB_BUFFER_BYTES`).
    pending_bytes: std::collections::VecDeque<u8>,
    omitted_bytes: usize,
    /// Small rolling tail used solely for live progress previews (never drained by `take_delta`).
    live_tail: std::collections::VecDeque<u8>,
    /// Once sealed at exit publication, late bytes from lingering blocking readers are ignored.
    sealed: bool,
}

const LIVE_TAIL_CAP_BYTES: usize = 4096;

impl BoundedOutput {
    pub(super) fn seal(&mut self) {
        self.sealed = true;
    }

    fn push_bytes(&mut self, chunk: &[u8]) {
        if self.sealed {
            return;
        }
        self.pending_bytes.extend(chunk);
        if self.pending_bytes.len() > MAX_JOB_BUFFER_BYTES {
            let excess = self.pending_bytes.len() - MAX_JOB_BUFFER_BYTES;
            self.pending_bytes.drain(..excess);
            self.omitted_bytes += excess;
        }
        self.live_tail.extend(chunk);
        if self.live_tail.len() > LIVE_TAIL_CAP_BYTES {
            let excess = self.live_tail.len() - LIVE_TAIL_CAP_BYTES;
            self.live_tail.drain(..excess);
        }
    }

    fn live_preview(&self, redact_secrets: bool) -> String {
        if self.live_tail.is_empty() {
            return String::new();
        }
        let bytes: Vec<u8> = self.live_tail.iter().copied().collect();
        format_live_preview(&String::from_utf8_lossy(&bytes), redact_secrets)
    }

    pub(super) fn take_delta(&mut self) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        if self.omitted_bytes > 0 {
            let _ = writeln!(
                s,
                "[... {} older bytes omitted after 8 MiB ring cap ...]",
                self.omitted_bytes
            );
            self.omitted_bytes = 0;
        }
        if !self.pending_bytes.is_empty() {
            let bytes: Vec<u8> = self.pending_bytes.drain(..).collect();
            s.push_str(&String::from_utf8_lossy(&bytes));
        }
        s
    }

    /// Drains incremental output from a still-running job while holding back unclosed PEM
    /// private-key blocks (and, for non-PTY pipes, unterminated trailing lines) so secret
    /// redaction never runs on a split token or half-streamed key.
    pub(super) fn take_running_delta(&mut self, allow_unterminated_line: bool) -> String {
        use std::fmt::Write as _;
        let mut drain_len = if allow_unterminated_line {
            self.pending_bytes.len()
        } else {
            let Some(last_nl) = self.pending_bytes.iter().rposition(|&b| b == b'\n') else {
                return String::new();
            };
            last_nl + 1
        };
        if drain_len > 0 {
            let prefix: Vec<u8> = self.pending_bytes.iter().take(drain_len).copied().collect();
            if let Some(unclosed_pem_start) = find_unclosed_pem_private_key_start(&prefix) {
                drain_len = unclosed_pem_start;
            }
        }
        let mut s = String::new();
        if self.omitted_bytes > 0 {
            let _ = writeln!(
                s,
                "[... {} older bytes omitted after 8 MiB ring cap ...]",
                self.omitted_bytes
            );
            self.omitted_bytes = 0;
        }
        if drain_len > 0 {
            let bytes: Vec<u8> = self.pending_bytes.drain(..drain_len).collect();
            s.push_str(&String::from_utf8_lossy(&bytes));
        }
        s
    }

    pub(super) fn take_all(&mut self) -> String {
        self.take_delta()
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn find_pem_private_key_marker(line: &[u8], prefix: &[u8]) -> Option<usize> {
    let mut start = 0;
    while let Some(rel) = find_subslice(&line[start..], prefix) {
        let pos = start + rel;
        let tail = &line[pos + prefix.len()..];
        if let Some(end_rel) = find_subslice(tail, b"PRIVATE KEY-----")
            && tail[..end_rel]
                .iter()
                .all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ')
        {
            return Some(pos);
        }
        start = pos + 1;
    }
    None
}

/// Returns the byte offset of the line starting an unclosed `-----BEGIN ...PRIVATE KEY-----`
/// block inside `buf`, or `None` when every PEM private-key header has a matching `-----END`.
fn find_unclosed_pem_private_key_start(buf: &[u8]) -> Option<usize> {
    let mut open_start: Option<usize> = None;
    let mut offset = 0usize;
    for line in buf.split_inclusive(|&b| b == b'\n') {
        if open_start.is_none() {
            if let Some(begin_pos) = find_pem_private_key_marker(line, b"-----BEGIN ")
                && find_pem_private_key_marker(&line[begin_pos..], b"-----END ").is_none()
            {
                open_start = Some(offset);
            }
        } else if find_pem_private_key_marker(line, b"-----END ").is_some() {
            open_start = None;
        }
        offset += line.len();
    }
    open_start
}

/// Strips ANSI CSI/OSC escape sequences and carriage returns, optionally redacts secrets across
/// the full rolling buffer BEFORE truncating, and returns up to the last `PROGRESS_MAX_LINES`
/// non-empty lines capped at `PROGRESS_MAX_CHARS`.
pub(super) fn format_live_preview(raw: &str, redact_secrets: bool) -> String {
    let cleaned = strip_ansi_escapes(raw);
    let safe = if redact_secrets {
        carnot_cas::redact_secrets_cow(&cleaned)
    } else {
        std::borrow::Cow::Borrowed(cleaned.as_str())
    };
    let mut lines: Vec<&str> = safe
        .lines()
        .map(|l| l.rsplit('\r').next().unwrap_or(l).trim_end())
        .filter(|l| !l.trim().is_empty())
        .collect();
    if lines.len() > PROGRESS_MAX_LINES {
        lines = lines.split_off(lines.len() - PROGRESS_MAX_LINES);
    }
    let joined = lines.join("\n");
    if joined.chars().count() > PROGRESS_MAX_CHARS {
        let tail: String = joined
            .chars()
            .rev()
            .take(PROGRESS_MAX_CHARS)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("…{tail}")
    } else {
        joined
    }
}

pub(super) fn strip_ansi_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            let _ = chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    let _ = chars.next();
                }
                None => {}
            }
        } else if c != '\0' {
            out.push(c);
        }
    }
    out
}

pub(super) struct ProgressSlot {
    sink: Option<ToolProgressSink>,
    last_emit: Option<Instant>,
    last_text: String,
}

impl ProgressSlot {
    pub(super) fn new(sink: Option<ToolProgressSink>) -> Self {
        Self {
            sink,
            last_emit: None,
            last_text: String::new(),
        }
    }

    fn set_sink(&mut self, sink: Option<ToolProgressSink>) {
        self.sink = sink;
        self.last_emit = None;
        self.last_text.clear();
    }

    pub(super) fn maybe_emit(&mut self, preview: &str, force: bool) {
        let Some(ref sink) = self.sink else {
            return;
        };
        if preview.is_empty() || preview == self.last_text {
            return;
        }
        let now = Instant::now();
        if !force
            && let Some(prev) = self.last_emit
            && now.duration_since(prev) < Duration::from_millis(PROGRESS_THROTTLE_MS)
        {
            return;
        }
        self.last_emit = Some(now);
        self.last_text = preview.to_string();
        sink(self.last_text.clone());
    }
}

pub(super) struct PtyHandle {
    pub(super) writer: Box<dyn std::io::Write + Send>,
    pub(super) _master: Box<dyn MasterPty + Send>,
}

const MAX_YIELDED_FOLLOWUP_BYTES: usize = 256 * 1024;

pub(super) struct BackgroundJob {
    pub(super) command: String,
    pub(super) exec_dir: PathBuf,
    pub(super) is_pty: bool,
    pub(super) detached: bool,
    pub(super) redact_secrets: bool,
    pub(super) started: Instant,
    pub(super) output: Mutex<BoundedOutput>,
    /// Bounded tail of chunks already drained on earlier yields so completion can still compute
    /// `[carnot:delta]` and `[carnot:diagnostic-context]` across the whole job.
    pub(super) yielded_raw: Mutex<String>,
    pub(super) progress: Mutex<ProgressSlot>,
    pub(super) pty: Option<Mutex<Option<PtyHandle>>>,
    pub(super) exit_rx: watch::Receiver<Option<i32>>,
    pub(super) cancel: CancellationToken,
    /// Set once the model explicitly collects or kills this job via `Bash{"job":"..."}`, or once
    /// a post-turn wake-up has already delivered its completion notice.
    pub(super) consumed: AtomicBool,
}

/// Snapshot of a yielded background `Bash` job that finished without being manually collected.
#[derive(Debug, Clone)]
pub struct CompletedBashJob {
    pub job_id: String,
    pub command: String,
    pub exec_dir: PathBuf,
    pub is_pty: bool,
    pub exit_code: i32,
    pub elapsed_s: f64,
    pub delta_raw: String,
    pub combined_raw: String,
}

/// Snapshot of a still-running yielded background `Bash` job emitted on a progress check-in
/// when `bash_wake_wait_ms` elapses before exit.
#[derive(Debug, Clone)]
pub struct RunningBashJob {
    pub job_id: String,
    pub command: String,
    pub is_pty: bool,
    pub elapsed_s: f64,
    pub delta_raw: String,
}

impl std::fmt::Debug for BackgroundJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundJob")
            .field("command", &self.command)
            .field("is_pty", &self.is_pty)
            .field("started", &self.started)
            .finish_non_exhaustive()
    }
}

impl BackgroundJob {
    pub(super) fn push_and_notify(&self, chunk: &[u8]) {
        let preview = {
            let mut out = self
                .output
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.push_bytes(chunk);
            out.live_preview(self.redact_secrets)
        };
        self.progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .maybe_emit(&preview, false);
    }

    pub(super) fn flush_progress(&self) {
        let preview = self
            .output
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .live_preview(self.redact_secrets);
        self.progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .maybe_emit(&preview, true);
    }

    pub(super) fn attach_progress(&self, sink: Option<ToolProgressSink>) {
        self.progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .set_sink(sink);
    }

    fn write_stdin_blocking(&self, data: &str) -> std::result::Result<(), String> {
        let Some(ref pty_lock) = self.pty else {
            return Err("Job was not started with `pty: true`; `stdin` requires a PTY job".into());
        };
        let mut guard = pty_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ref mut handle) = *guard else {
            return Err("PTY job has already exited; stdin is closed".into());
        };
        handle
            .writer
            .write_all(data.as_bytes())
            .and_then(|()| handle.writer.flush())
            .map_err(|e| format!("failed to write to PTY stdin: {e}"))
    }

    /// Writes `data` to the PTY stdin off the async executor with a bounded timeout and
    /// cancellation check so a stalled child can never freeze a single-threaded Tokio runtime.
    pub(super) async fn write_stdin_async(
        self: &Arc<Self>,
        data: String,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> std::result::Result<(), String> {
        let job = Arc::clone(self);
        let mut task = tokio::task::spawn_blocking(move || job.write_stdin_blocking(&data));
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err("Cancelled while writing to PTY stdin".into()),
            res = &mut task => res.map_err(|e| format!("PTY stdin task failed: {e}"))?,
            () = tokio::time::sleep(timeout) => {
                Err(format!(
                    "Timed out after {}ms writing to PTY stdin (child not reading input)",
                    timeout.as_millis()
                ))
            }
        }
    }

    pub(super) fn append_yielded_raw(&self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        let mut buf = self
            .yielded_raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if chunk.len() >= MAX_YIELDED_FOLLOWUP_BYTES {
            let tail = carnot_core::clip_utf8_tail(chunk, MAX_YIELDED_FOLLOWUP_BYTES);
            buf.clear();
            buf.shrink_to(MAX_YIELDED_FOLLOWUP_BYTES);
            buf.reserve_exact(tail.len());
            buf.push_str(tail);
            return;
        }
        let overflow = (buf.len() + chunk.len()).saturating_sub(MAX_YIELDED_FOLLOWUP_BYTES);
        if overflow > 0 {
            let mut drop_n = overflow;
            while drop_n < buf.len() && !buf.is_char_boundary(drop_n) {
                drop_n += 1;
            }
            buf.drain(..drop_n);
        }
        if buf.len() + chunk.len() > buf.capacity() {
            buf.reserve_exact(chunk.len());
        }
        buf.push_str(chunk);
        if buf.capacity() > MAX_YIELDED_FOLLOWUP_BYTES {
            buf.shrink_to(MAX_YIELDED_FOLLOWUP_BYTES);
        }
    }

    pub(super) fn take_combined_raw(&self, final_chunk: &str) -> String {
        let mut buf = self
            .yielded_raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if buf.is_empty() {
            return final_chunk.to_string();
        }
        let mut combined = std::mem::take(&mut *buf);
        combined.push_str(final_chunk);
        combined
    }

    pub(super) fn close_pty(&self) {
        if let Some(ref pty_lock) = self.pty {
            let _ = pty_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
        }
    }

    pub(super) fn mark_consumed(&self) {
        self.consumed.store(true, Ordering::Release);
    }

    /// Atomically claims sole delivery of this job's final result (`true` on first claim only).
    pub(super) fn claim_consumed(&self) -> bool {
        !self.consumed.swap(true, Ordering::AcqRel)
    }

    pub(super) fn is_consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
pub struct JobRegistry {
    jobs: Mutex<HashMap<String, Arc<BackgroundJob>>>,
    counter: Mutex<u64>,
    notify: Arc<Notify>,
}

impl Default for JobRegistry {
    fn default() -> Self {
        Self {
            jobs: Mutex::new(HashMap::new()),
            counter: Mutex::new(0),
            notify: Arc::new(Notify::new()),
        }
    }
}

impl JobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Notification triggered whenever any background `Bash` job exits.
    pub fn notify(&self) -> Arc<Notify> {
        Arc::clone(&self.notify)
    }

    pub(super) fn notify_completion(&self) {
        self.notify.notify_waiters();
    }

    /// True if at least one non-detached, non-consumed yielded job is either running or waiting
    /// to deliver its completion notice (checked atomically under one lock so an exit cannot slip
    /// between separate running and completed checks).
    pub fn has_wakeable_jobs(&self) -> bool {
        let map = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values().any(|j| !j.detached && !j.is_consumed())
    }

    /// True if at least one non-detached, non-consumed yielded job is still running.
    pub fn has_pending_wake_jobs(&self) -> bool {
        let map = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values()
            .any(|j| !j.detached && !j.is_consumed() && j.exit_rx.borrow().is_none())
    }

    /// True if at least one non-detached, non-consumed yielded job has already exited.
    pub fn has_completed_unconsumed(&self) -> bool {
        let map = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values()
            .any(|j| !j.detached && !j.is_consumed() && j.exit_rx.borrow().is_some())
    }

    /// Atomically claims and removes all completed, non-detached, unconsumed background jobs in
    /// deterministic `job-N` order so each completion is delivered at most once.
    pub fn take_completed_unconsumed(&self) -> Vec<CompletedBashJob> {
        let claimed: Vec<(String, Arc<BackgroundJob>, i32)> = {
            let mut map = self
                .jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut ready: Vec<(String, i32)> = map
                .iter()
                .filter_map(|(id, j)| {
                    if j.detached || j.is_consumed() {
                        return None;
                    }
                    (*j.exit_rx.borrow()).map(|code| (id.clone(), code))
                })
                .collect();
            ready.sort_by_key(|(id, _)| {
                id.strip_prefix("job-")
                    .and_then(|n| n.parse::<u64>().ok())
                    .unwrap_or(u64::MAX)
            });
            ready
                .into_iter()
                .filter_map(|(id, code)| {
                    let job = map.remove(&id)?;
                    if job.consumed.swap(true, Ordering::AcqRel) {
                        return None;
                    }
                    Some((id, job, code))
                })
                .collect()
        };

        claimed
            .into_iter()
            .map(|(job_id, job, exit_code)| {
                let (delta_raw, combined_raw) = {
                    let mut out_guard = job
                        .output
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let delta = out_guard.take_delta();
                    let combined = job.take_combined_raw(&delta);
                    (delta, combined)
                };
                CompletedBashJob {
                    job_id,
                    command: job.command.clone(),
                    exec_dir: job.exec_dir.clone(),
                    is_pty: job.is_pty,
                    exit_code,
                    elapsed_s: job.started.elapsed().as_secs_f64(),
                    delta_raw,
                    combined_raw,
                }
            })
            .collect()
    }

    /// Snapshots all still-running, non-detached, unconsumed background jobs in deterministic
    /// `job-N` order, draining any new unread output delta (while appending it to `yielded_raw`
    /// so final completion diagnostics remain complete).
    pub fn snapshot_pending_wake_jobs(&self) -> Vec<RunningBashJob> {
        let mut active: Vec<(String, Arc<BackgroundJob>)> = {
            let map = self
                .jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.iter()
                .filter_map(|(id, j)| {
                    if !j.detached && !j.is_consumed() && j.exit_rx.borrow().is_none() {
                        Some((id.clone(), Arc::clone(j)))
                    } else {
                        None
                    }
                })
                .collect()
        };
        active.sort_by_key(|(id, _)| {
            id.strip_prefix("job-")
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(u64::MAX)
        });
        active
            .into_iter()
            .filter_map(|(job_id, job)| {
                if job.exit_rx.borrow().is_some() || job.is_consumed() {
                    return None;
                }
                let delta_raw = {
                    let mut out_guard = job
                        .output
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let delta = out_guard.take_running_delta(job.is_pty);
                    job.append_yielded_raw(&delta);
                    delta
                };
                Some(RunningBashJob {
                    job_id,
                    command: job.command.clone(),
                    is_pty: job.is_pty,
                    elapsed_s: job.started.elapsed().as_secs_f64(),
                    delta_raw,
                })
            })
            .collect()
    }

    /// Compact summary of all still-running background `Bash` jobs (yielded and detached) for
    /// compaction's ground-truth workspace footer. Returns `None` when no jobs are live.
    pub fn active_jobs_summary(&self) -> Option<String> {
        let mut running: Vec<(String, bool, bool, bool, u64, String)> = {
            let map = self
                .jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.iter()
                .filter_map(|(id, j)| {
                    if !j.is_consumed() && j.exit_rx.borrow().is_none() {
                        Some((
                            id.clone(),
                            j.detached,
                            j.is_pty,
                            j.redact_secrets,
                            j.started.elapsed().as_secs(),
                            j.command.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        };
        if running.is_empty() {
            return None;
        }
        running.sort_by_key(|(id, ..)| {
            id.strip_prefix("job-")
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(u64::MAX)
        });
        let total = running.len();
        let parts: Vec<String> = running
            .into_iter()
            .take(8)
            .map(|(id, detached, is_pty, redact, secs, cmd)| {
                let kind = match (detached, is_pty) {
                    (true, true) => "detached-pty",
                    (true, false) => "detached",
                    (false, true) => "pty",
                    (false, false) => "running",
                };
                // Redact BEFORE clipping so a secret crossing column 120 never leaks its prefix.
                let safe_cmd = if redact {
                    carnot_cas::redact_secrets_cow(&cmd)
                } else {
                    std::borrow::Cow::Borrowed(cmd.as_str())
                };
                let one_line: String = safe_cmd
                    .replace(['\r', '\n'], " ")
                    .chars()
                    .take(120)
                    .collect();
                format!("{id} ({kind}, {secs}s): `{one_line}`")
            })
            .collect();
        let more = if total > 8 {
            format!(" (+{} more)", total - 8)
        } else {
            String::new()
        };
        Some(format!(
            "Active background Bash jobs: {}{more}",
            parts.join("; ")
        ))
    }

    pub(super) fn insert(&self, job: Arc<BackgroundJob>) -> String {
        let mut c = self
            .counter
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *c += 1;
        let id = format!("job-{}", *c);
        let mut map = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Evict oldest finished jobs if cap exceeded.
        if map.len() >= MAX_RETAINED_JOBS {
            let finished: Vec<String> = map
                .iter()
                .filter(|(_, j)| j.exit_rx.borrow().is_some())
                .map(|(k, _)| k.clone())
                .collect();
            for k in finished {
                map.remove(&k);
            }
        }
        map.insert(id.clone(), job);
        id
    }

    pub(super) fn get(&self, id: &str) -> Option<Arc<BackgroundJob>> {
        self.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(id)
            .cloned()
    }

    pub(super) fn remove(&self, id: &str) {
        self.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(id);
    }

    pub fn kill_all(&self) {
        if let Ok(map) = self.jobs.lock() {
            for j in map.values() {
                j.cancel.cancel();
            }
        }
    }
}

impl Drop for JobRegistry {
    fn drop(&mut self) {
        self.kill_all();
    }
}

#[cfg(unix)]
pub(super) fn status_to_exit_code(status: std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    if let Some(code) = status.code() {
        code
    } else if let Some(sig) = status.signal() {
        128 + sig
    } else {
        -1
    }
}

#[cfg(not(unix))]
pub(super) fn status_to_exit_code(status: std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

pub(super) fn pty_exit_status_to_code(status: &portable_pty::ExitStatus) -> i32 {
    if let Some(sig_name) = status.signal() {
        let lower = sig_name.to_ascii_lowercase();
        let sig_num = if let Some(rest) = lower.strip_prefix("signal ")
            && let Ok(n) = rest.trim().parse::<i32>()
        {
            n
        } else if lower.contains("hangup") || lower == "sighup" {
            1
        } else if lower.contains("interrupt") || lower == "sigint" {
            2
        } else if lower.contains("quit") || lower == "sigquit" {
            3
        } else if lower.contains("abort") || lower == "sigabrt" {
            6
        } else if lower.contains("killed") || lower == "sigkill" {
            9
        } else if lower.contains("segmentation") || lower == "sigsegv" {
            11
        } else if lower.contains("broken pipe") || lower == "sigpipe" {
            13
        } else {
            15
        };
        return 128 + sig_num;
    }
    i32::try_from(status.exit_code()).unwrap_or(-1)
}

#[cfg(unix)]
pub(super) fn signal_process_group(raw_pid: u32, sig: rustix::process::Signal) {
    if let Ok(signed) = i32::try_from(raw_pid)
        && let Some(pid) = rustix::process::Pid::from_raw(signed)
    {
        let _ = rustix::process::kill_process_group(pid, sig);
    }
}

/// Kills the child's entire process group (`process_group(0)` => pgid == pid) via native
/// `rustix::process::kill_process_group` syscalls — zero `unsafe` and zero `/bin/kill` subprocess.
pub(super) async fn kill_process_group(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        signal_process_group(pid, rustix::process::Signal::TERM);
        tokio::time::sleep(Duration::from_millis(80)).await;
        signal_process_group(pid, rustix::process::Signal::KILL);
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_delta_holds_unterminated_tokens_and_unclosed_pem_blocks() {
        let mut out = BoundedOutput::default();
        // Split API token without newline stays buffered until line completes.
        out.push_bytes(b"ok line\nsk-ant-api03-partial");
        assert_eq!(out.take_running_delta(false), "ok line\n");
        assert_eq!(out.take_running_delta(false), "");
        out.push_bytes(b"1234567890abcdefghij\n");
        let done_tok = out.take_running_delta(false);
        assert_eq!(done_tok, "sk-ant-api03-partial1234567890abcdefghij\n");
        assert_eq!(
            carnot_cas::redact_secrets(&done_tok),
            "[REDACTED:ANTHROPIC_KEY]\n"
        );

        // Multi-line PEM private key stays buffered from `-----BEGIN` until `-----END` (pipe & PTY).
        out.push_bytes(b"before pem\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpart1\n");
        assert_eq!(out.take_running_delta(false), "before pem\n");
        assert_eq!(out.take_running_delta(true), "");
        out.push_bytes(b"MIIEpart2\n-----END RSA PRIVATE KEY-----\nafter pem\n");
        let done_pem = out.take_running_delta(false);
        assert_eq!(
            carnot_cas::redact_secrets(&done_pem),
            "[REDACTED:PRIVATE_KEY]\nafter pem\n"
        );
    }
}
