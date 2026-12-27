//! Disk-coherent read tracker using direct BLAKE3 hashing of file contents and per-line views,
//! plus task-scoped tracking suppression for nested orchestration tools (`CodeMode`) and
//! deadlock-free per-path async write locks.
//!
//! Tracks two distinct facts per file:
//! - `disk_hash`: the last full-file BLAKE3 digest known to the harness (updated by `Read`, `Edit`,
//!   and `Write`) — used by `Write` to prevent overwriting unread or externally modified files.
//! - `view`: the 1-based line hashes corresponding to the model's current view (populated by `Read`,
//!   `Grep` matches, `Bash` diagnostic context and failed-`Edit` windows, and rebased in-place after
//!   model-initiated `Edit`s so current file line numbers are always the single unambiguous
//!   coordinate system; never updated by external or `CodeMode` changes).

use carnot_core::{ContentBlock, Message, Role, ToolResultBlock};
use carnot_sandbox::WorkspaceDenyPolicy;
use similar::{ChangeTag, DiffOp, TextDiff};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

tokio::task_local! {
    static SUPPRESS_MODEL_READ_TRACKING: bool;
}

/// Runs `fut` with model-facing `ReadTracker` view updates and stub/diff short-circuits disabled.
///
/// Used by `Agent::invoke_tool_gated` (e.g. `CodeMode` scripts) so:
/// - `tools.Read(...)` inside JS always returns actual file content (never an `[unchanged]` stub),
/// - reads performed inside JS never trick the harness into thinking the LLM saw the file,
/// - edits/writes performed inside JS invalidate the model's line view for that path.
pub async fn with_suppressed_read_tracking<F: std::future::Future>(fut: F) -> F::Output {
    SUPPRESS_MODEL_READ_TRACKING.scope(true, fut).await
}

/// Returns `true` when executing inside [`with_suppressed_read_tracking`].
pub fn is_read_tracking_suppressed() -> bool {
    SUPPRESS_MODEL_READ_TRACKING
        .try_with(|&v| v)
        .unwrap_or(false)
}

/// Per-path async mutex pool shared by `EditTool` and `WriteTool` so concurrent mutations to the
/// same canonical file path (e.g. via `CodeMode` `Promise.all` or direct `ToolRegistry` calls)
/// serialize cleanly without losing updates or corrupting `undo_stack`.
#[derive(Debug, Default)]
pub struct PathLockPool {
    locks: Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>,
}

impl PathLockPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lock_for(&self, path: &Path) -> Arc<tokio::sync::Mutex<()>> {
        let key = tracker_key(path);
        let mut g = self
            .locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            g.entry(key)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }
}

/// Compact fingerprint of a single line as shown to the model by `Read` (or written by `Edit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewedLine {
    pub hash: u64,
    pub trimmed_len: u32,
}

/// Computes a deterministic 64-bit BLAKE3 prefix hash of one line (ignoring any trailing `\r`).
pub fn hash_line(line: &str) -> u64 {
    let clean = line.trim_end_matches('\r');
    let digest = blake3::hash(clean.as_bytes());
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Builds a [`ViewedLine`] fingerprint for one raw line.
pub fn viewed_line(line: &str) -> ViewedLine {
    let clean = line.trim_end_matches('\r');
    ViewedLine {
        hash: hash_line(clean),
        trimmed_len: u32::try_from(clean.trim().chars().count()).unwrap_or(u32::MAX),
    }
}

/// Splits file text into logical lines identically to `EditTool::apply_line_range_hunks`.
pub(crate) fn split_logical_lines(content: &str) -> Vec<&str> {
    let has_trailing_nl = content.ends_with('\n');
    let body = content
        .strip_suffix("\r\n")
        .or_else(|| content.strip_suffix('\n'))
        .unwrap_or(content);
    if body.is_empty() && !has_trailing_nl {
        Vec::new()
    } else {
        body.split('\n').map(|l| l.trim_end_matches('\r')).collect()
    }
}

/// Budget for the `last_slice` texts kept to diff re-reads; the oldest are dropped beyond it
/// (their re-read then returns the full slice instead of a diff).
const MAX_RAW_SLICE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
struct LastSlice {
    range: (usize, usize),
    is_full_file: bool,
    /// `None` once evicted to stay within [`MAX_RAW_SLICE_BYTES`].
    raw_content: Option<String>,
    hash: [u8; 32],
    /// Recording order, used to evict the oldest `raw_content` first.
    seq: u64,
}

/// Lock-free `Send + Sync + Clone` slot for the last stubbed `(start, end)` range so
/// `ReadTracker::check_reread` keeps its `&self` signature while preventing consecutive stubs.
#[derive(Debug, Default)]
struct StubCell(AtomicU64);

impl Clone for StubCell {
    fn clone(&self) -> Self {
        Self(AtomicU64::new(self.0.load(Ordering::Relaxed)))
    }
}

impl StubCell {
    fn pack(range: (usize, usize)) -> u64 {
        if range.0 < 1 {
            return 0;
        }
        match (u32::try_from(range.0), u32::try_from(range.1)) {
            (Ok(s32), Ok(e32)) => (u64::from(s32) << 32) | u64::from(e32),
            _ => 0,
        }
    }

    fn set(&self, range: Option<(usize, usize)>) {
        let packed = range.map_or(0, Self::pack);
        self.0.store(packed, Ordering::Release);
    }

    /// Atomically toggles `range`: returns `true` (and clears the slot) if the previous stub was
    /// already `range` so the caller escapes to full text; otherwise records `range` and returns
    /// `false` so the caller emits a stub.
    fn record_or_escape(&self, range: (usize, usize)) -> bool {
        let packed = Self::pack(range);
        if packed == 0 {
            self.0.store(0, Ordering::Release);
            return false;
        }
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            let next = if cur == packed { 0 } else { packed };
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => return prev == packed,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackedFile {
    /// Full-file BLAKE3 digest last observed/written by the harness.
    pub disk_hash: [u8; 32],
    /// Full-file BLAKE3 digest corresponding to `view` (cleared whenever `Read` sees a new digest
    /// so `view` never mixes lines from two different file versions).
    pub view_disk_hash: Option<[u8; 32]>,
    /// 1-based line number -> line fingerprint matching the model's current view.
    pub view: BTreeMap<usize, ViewedLine>,
    last_slice: Option<LastSlice>,
    /// Path as recorded (tracker keys are case-folded on macOS and Windows).
    path: PathBuf,
    /// Sequence number of the latest view update (0 = never viewed).
    last_view_seq: u64,
    /// Sequence number and changed line range (current coordinates) of the latest mutation.
    last_edit: Option<(u64, (usize, usize))>,
    /// Range of the last `UnchangedStub`; an identical follow-up read gets the full text.
    last_stub: StubCell,
    /// True only when an explicit `Read`/`Edit`/`Write` observed this exact `disk_hash`.
    /// Partial snippets from `Grep` or `Bash` diagnostics seed `view` for targeted `Edit`
    /// without unlocking whole-file `Write` overwrites.
    write_anchored: bool,
}

impl TrackedFile {
    fn new(path: &Path, disk_hash: [u8; 32], view_disk_hash: Option<[u8; 32]>) -> Self {
        Self {
            disk_hash,
            view_disk_hash,
            view: BTreeMap::new(),
            last_slice: None,
            path: path.to_path_buf(),
            last_view_seq: 0,
            last_edit: None,
            last_stub: StubCell::default(),
            write_anchored: false,
        }
    }
}

/// A file the model recently changed, with the line range of its latest change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditedFile {
    pub path: PathBuf,
    pub changed: (usize, usize),
}

/// Recency signals used to rank search results toward the files the model is working on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FileActivity {
    pub edited: bool,
    pub viewed: bool,
}

#[derive(Debug, Default)]
pub struct ReadTracker {
    files: HashMap<PathBuf, TrackedFile>,
    raw_bytes: usize,
    next_seq: u64,
}

fn raw_len(file: Option<&TrackedFile>) -> usize {
    file.and_then(|f| f.last_slice.as_ref())
        .and_then(|s| s.raw_content.as_ref())
        .map_or(0, String::len)
}

#[derive(Debug)]
pub enum ReadDelta {
    FullNeeded,
    UnchangedStub(String),
    UnifiedDiff(String),
}

pub(crate) fn tracker_key(path: &Path) -> PathBuf {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        PathBuf::from(path.to_string_lossy().to_ascii_lowercase())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        path.to_path_buf()
    }
}

/// Formats a unified diff between `old_raw` and `new_raw` with **absolute 1-based file line numbers**
/// starting at `start_line`, plus an explicit line-shift note whenever line count changes.
fn format_absolute_unified_diff(
    old_raw: &str,
    new_raw: &str,
    start_line: usize,
    end_line: usize,
) -> String {
    let old_norm;
    let old_src = if !old_raw.is_empty() && !old_raw.ends_with('\n') {
        old_norm = format!("{old_raw}\n");
        old_norm.as_str()
    } else {
        old_raw
    };
    let new_norm;
    let new_src = if !new_raw.is_empty() && !new_raw.ends_with('\n') {
        new_norm = format!("{new_raw}\n");
        new_norm.as_str()
    } else {
        new_raw
    };

    let diff = TextDiff::from_lines(old_src, new_src);
    let groups = diff.grouped_ops(2);
    if groups.is_empty() {
        return String::new();
    }

    let base_offset = start_line.saturating_sub(1);
    let mut out = String::from("--- prev\n+++ curr\n");
    let mut cum_delta: isize = 0;
    let mut any_hunk_shifted = false;
    let mut last_shift_old_line: usize = start_line;

    for group in &groups {
        let (Some(first), Some(last)) = (group.first(), group.last()) else {
            continue;
        };
        let old_start = first.old_range().start;
        let old_end = last.old_range().end;
        let new_start = first.new_range().start;
        let new_end = last.new_range().end;
        let old_len = old_end.saturating_sub(old_start);
        let new_len = new_end.saturating_sub(new_start);

        let old_hdr = if old_len == 0 {
            base_offset + old_start
        } else {
            base_offset + old_start + 1
        };
        let new_hdr = if new_len == 0 {
            base_offset + new_start
        } else {
            base_offset + new_start + 1
        };
        let _ = writeln!(out, "@@ -{old_hdr},{old_len} +{new_hdr},{new_len} @@");

        let hunk_delta = new_len.cast_signed() - old_len.cast_signed();
        if hunk_delta != 0 {
            any_hunk_shifted = true;
            cum_delta += hunk_delta;
            let non_eq_old_end = group
                .iter()
                .rev()
                .find(|op| !matches!(op, DiffOp::Equal { .. }))
                .map_or(old_end, |op| op.old_range().end);
            last_shift_old_line = (base_offset + non_eq_old_end).max(start_line);
        }

        for op in group {
            for change in diff.iter_changes(op) {
                let sign = match change.tag() {
                    ChangeTag::Delete => '-',
                    ChangeTag::Insert => '+',
                    ChangeTag::Equal => ' ',
                };
                out.push(sign);
                out.push_str(change.value());
                if !change.value().ends_with('\n') {
                    out.push('\n');
                }
            }
        }
    }

    if cum_delta != 0 {
        let _ = writeln!(
            out,
            "[lines after L{last_shift_old_line} shifted by {cum_delta:+}]"
        );
    } else if any_hunk_shifted {
        let _ = writeln!(
            out,
            "[line numbers inside L{start_line}-L{end_line} shifted; see @@ headers]"
        );
    }

    out
}

impl ReadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.files.clear();
        self.raw_bytes = 0;
    }

    fn bump_seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    /// Forgets every line view and stored slice while keeping each file's `disk_hash` (and edit
    /// history), so `Edit`/`Write` conflict detection survives compaction while content that left
    /// the context must be shown again.
    pub fn clear_views_keep_disk_hashes(&mut self) {
        for f in self.files.values_mut() {
            f.view.clear();
            f.view_disk_hash = None;
            f.last_slice = None;
            f.last_stub.set(None);
            f.last_view_seq = 0;
        }
        self.raw_bytes = 0;
    }

    /// Returns whether `start..=end` of `path` is fully in the model's view of the file version
    /// hashed as `file_hash`.
    pub fn is_range_viewed(
        &self,
        path: &Path,
        file_hash: &[u8; 32],
        start: usize,
        end: usize,
    ) -> bool {
        if start == 0 || end < start {
            return false;
        }
        self.files.get(&tracker_key(path)).is_some_and(|f| {
            f.view_disk_hash.as_ref() == Some(file_hash)
                && (start..=end).all(|ln| f.view.contains_key(&ln))
        })
    }

    /// Whether `path` was recently edited or viewed by the model.
    pub fn activity(&self, path: &Path) -> FileActivity {
        self.files
            .get(&tracker_key(path))
            .map_or_else(FileActivity::default, |f| FileActivity {
                edited: f.last_edit.is_some(),
                viewed: f.last_view_seq > 0,
            })
    }

    /// Up to `limit` model-edited files, most recent first.
    pub fn edited_files_snapshot(&self, limit: usize) -> Vec<EditedFile> {
        let mut edited: Vec<(u64, EditedFile)> = self
            .files
            .values()
            .filter_map(|f| {
                let (seq, changed) = f.last_edit?;
                Some((
                    seq,
                    EditedFile {
                        path: f.path.clone(),
                        changed,
                    },
                ))
            })
            .collect();
        edited.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        edited.into_iter().take(limit).map(|(_, f)| f).collect()
    }

    /// Invalidates one path (used when an eager Read is aborted or discarded, or on Undo).
    pub fn invalidate(&mut self, path: &Path) {
        let removed = self.files.remove(&tracker_key(path));
        self.raw_bytes -= raw_len(removed.as_ref());
    }

    /// Drops the oldest `last_slice` texts until the total fits [`MAX_RAW_SLICE_BYTES`].
    fn evict_raw_slices(&mut self) {
        if self.raw_bytes <= MAX_RAW_SLICE_BYTES {
            return;
        }
        let mut by_age: Vec<(u64, PathBuf)> = self
            .files
            .iter()
            .filter_map(|(k, f)| {
                let s = f.last_slice.as_ref()?;
                s.raw_content.as_ref()?;
                Some((s.seq, k.clone()))
            })
            .collect();
        by_age.sort_unstable();
        for (_, key) in by_age {
            if self.raw_bytes <= MAX_RAW_SLICE_BYTES {
                break;
            }
            if let Some(raw) = self
                .files
                .get_mut(&key)
                .and_then(|f| f.last_slice.as_mut())
                .and_then(|s| s.raw_content.take())
            {
                self.raw_bytes -= raw.len();
            }
        }
    }

    /// Records only the full-file `disk_hash` without touching `view` or `last_slice`.
    /// Used by `Read` in `outline`/empty mode.
    pub fn record_disk_hash(&mut self, path: &Path, full_file_bytes: &[u8]) {
        let disk_hash = *blake3::hash(full_file_bytes).as_bytes();
        let entry = self
            .files
            .entry(tracker_key(path))
            .or_insert_with(|| TrackedFile::new(path, disk_hash, None));
        entry.disk_hash = disk_hash;
        entry.write_anchored = true;
    }

    /// Records that the model currently holds an image view of `path` matching `full_file_bytes`.
    pub fn record_image_view(&mut self, path: &Path, full_file_bytes: &[u8]) {
        let disk_hash = *blake3::hash(full_file_bytes).as_bytes();
        let seq = self.bump_seq();
        let entry = self
            .files
            .entry(tracker_key(path))
            .or_insert_with(|| TrackedFile::new(path, disk_hash, Some(disk_hash)));
        entry.disk_hash = disk_hash;
        entry.view_disk_hash = Some(disk_hash);
        entry.write_anchored = true;
        entry.last_view_seq = seq;
        entry.last_stub.set(None);
    }

    /// Returns `true` when the exact image bytes are already in the model's current view and
    /// should return an `[unchanged: ...]` stub; a back-to-back repeat escapes to the full image.
    pub fn check_image_unchanged(&self, path: &Path, full_file_bytes: &[u8]) -> bool {
        let disk_hash = *blake3::hash(full_file_bytes).as_bytes();
        self.files.get(&tracker_key(path)).is_some_and(|entry| {
            entry.view_disk_hash == Some(disk_hash) && !entry.last_stub.record_or_escape((1, 1))
        })
    }

    /// Returns the `disk_hash` only when an explicit `Read`/`Edit`/`Write` anchored this file
    /// version (used by `Write` so partial `Grep`/`Bash` snippets never unlock blind overwrites).
    pub fn write_anchor_hash(&self, path: &Path) -> Option<[u8; 32]> {
        self.files
            .get(&tracker_key(path))
            .filter(|e| e.write_anchored)
            .map(|e| e.disk_hash)
    }

    /// Rebases `view` and updates `disk_hash` after a model-initiated `Edit` transforms `before`
    /// into `after`. Returns an optional line-shift note (`[lines after Lx shifted by ±n]`) when
    /// the line count changed.
    ///
    /// Keeping `view` rebased to current file line numbers makes current numbering the single
    /// unambiguous convention for follow-up `Edit`s while preserving `last_slice` so a subsequent
    /// `Read` still produces a compact unified diff.
    pub fn rebase_after_edit(&mut self, path: &Path, before: &str, after: &str) -> Option<String> {
        let before_hash = *blake3::hash(before.as_bytes()).as_bytes();
        let after_hash = *blake3::hash(after.as_bytes()).as_bytes();
        let before_lines = split_logical_lines(before);
        let after_lines = split_logical_lines(after);
        let diff = TextDiff::from_slices(&before_lines, &after_lines);
        let ops = diff.ops();
        let changed = changed_new_range(ops, after_lines.len());
        let seq = self.bump_seq();

        let entry = self
            .files
            .entry(tracker_key(path))
            .or_insert_with(|| TrackedFile::new(path, after_hash, None));
        entry.disk_hash = after_hash;
        entry.write_anchored = true;
        entry.last_edit = Some((seq, changed));
        entry.last_stub.set(None);

        if entry.view_disk_hash == Some(before_hash) && !entry.view.is_empty() {
            // If any deleted or replaced source line was never in view (e.g., a truncated >2000-char
            // line touched by `old_string`), skip seeding `Insert` hunks too so diff rearrangement
            // (`Delete` + `Insert`) cannot promote an unviewed line's unseen tail into `view`.
            let any_unviewed_deleted = ops.iter().any(|op| match *op {
                DiffOp::Delete {
                    old_index, old_len, ..
                }
                | DiffOp::Replace {
                    old_index, old_len, ..
                } => {
                    !(old_index..old_index + old_len).all(|idx| entry.view.contains_key(&(idx + 1)))
                }
                DiffOp::Equal { .. } | DiffOp::Insert { .. } => false,
            });
            let mut new_view = BTreeMap::new();
            for op in ops {
                match *op {
                    DiffOp::Equal {
                        old_index,
                        new_index,
                        len,
                    } => {
                        for k in 0..len {
                            if entry.view.contains_key(&(old_index + k + 1)) {
                                new_view.insert(
                                    new_index + k + 1,
                                    viewed_line(after_lines[new_index + k]),
                                );
                            }
                        }
                    }
                    DiffOp::Replace {
                        old_index,
                        old_len,
                        new_index,
                        new_len,
                    } => {
                        if (old_index..old_index + old_len)
                            .all(|idx| entry.view.contains_key(&(idx + 1)))
                        {
                            for k in 0..new_len {
                                new_view.insert(
                                    new_index + k + 1,
                                    viewed_line(after_lines[new_index + k]),
                                );
                            }
                        }
                    }
                    DiffOp::Insert {
                        new_index, new_len, ..
                    } => {
                        if !any_unviewed_deleted {
                            for k in 0..new_len {
                                new_view.insert(
                                    new_index + k + 1,
                                    viewed_line(after_lines[new_index + k]),
                                );
                            }
                        }
                    }
                    DiffOp::Delete { .. } => {}
                }
            }
            entry.view = new_view;
            entry.view_disk_hash = Some(after_hash);
        }

        let net_delta = after_lines.len().cast_signed() - before_lines.len().cast_signed();
        if net_delta != 0 {
            let anchor = ops
                .iter()
                .rev()
                .find(|op| !matches!(op, DiffOp::Equal { .. }))
                .map_or(1, |op| op.old_range().end.max(1));
            Some(format!("[lines after L{anchor} shifted by {net_delta:+}]"))
        } else {
            None
        }
    }

    /// Records a full-file `Write` (or suppressed `CodeMode` mutation): updates `disk_hash` and
    /// clears `view`/`last_slice` so stale pre-write line numbers can never match post-write text.
    pub fn record_write(&mut self, path: &Path, full_file_bytes: &[u8]) {
        let disk_hash = *blake3::hash(full_file_bytes).as_bytes();
        let total_lines = memchr::memchr_iter(b'\n', full_file_bytes).count() + 1;
        let mut file = TrackedFile::new(path, disk_hash, None);
        file.write_anchored = true;
        file.last_edit = Some((self.bump_seq(), (1, total_lines)));
        let replaced = self.files.insert(tracker_key(path), file);
        self.raw_bytes -= raw_len(replaced.as_ref());
    }

    /// Records a contiguous `Read` slice (full, partial, or diff-updated) into `disk_hash`,
    /// `view`, and `last_slice`.
    pub fn record_slice(
        &mut self,
        path: &Path,
        full_file_bytes: &[u8],
        raw_slice: &str,
        range: (usize, usize),
        is_full_file: bool,
    ) {
        let file_hash = *blake3::hash(full_file_bytes).as_bytes();
        let slice_hash = *blake3::hash(raw_slice.as_bytes()).as_bytes();
        let key = tracker_key(path);
        self.raw_bytes -= raw_len(self.files.get(&key));
        let seq = self.bump_seq();
        let entry = self
            .files
            .entry(key)
            .or_insert_with(|| TrackedFile::new(path, file_hash, Some(file_hash)));
        entry.disk_hash = file_hash;
        entry.write_anchored = true;
        entry.last_view_seq = seq;
        entry.last_stub.set(None);
        if entry.view_disk_hash != Some(file_hash) {
            entry.view.clear();
            entry.view_disk_hash = Some(file_hash);
        }
        if range.0 >= 1 && range.1 >= range.0 {
            for (idx, line) in raw_slice.split('\n').enumerate() {
                let ln = range.0 + idx;
                if ln > range.1 {
                    break;
                }
                entry.view.insert(ln, viewed_line(line));
            }
        }
        entry.last_slice = Some(LastSlice {
            range,
            is_full_file,
            raw_content: Some(raw_slice.to_string()),
            hash: slice_hash,
            seq,
        });
        self.raw_bytes += raw_slice.len();
        self.evict_raw_slices();
    }

    /// Records a `Read` slice that contained at least one truncated line: anchors `disk_hash`,
    /// clears stale cached slices or views from older file versions, and seeds only the lines
    /// shown in full so line-range `Edit` can never clobber unseen characters past truncation.
    pub fn record_partial_read(
        &mut self,
        path: &Path,
        full_file_bytes: &[u8],
        untruncated_lines: &[(usize, &str)],
    ) {
        let file_hash = *blake3::hash(full_file_bytes).as_bytes();
        let key = tracker_key(path);
        self.raw_bytes -= raw_len(self.files.get(&key));
        let seq = self.bump_seq();
        let entry = self
            .files
            .entry(key)
            .or_insert_with(|| TrackedFile::new(path, file_hash, Some(file_hash)));
        entry.disk_hash = file_hash;
        entry.write_anchored = true;
        entry.last_stub.set(None);
        entry.last_slice = None;
        if entry.view_disk_hash != Some(file_hash) {
            entry.view.clear();
            entry.view_disk_hash = Some(file_hash);
        }
        for &(ln, line) in untruncated_lines {
            if ln >= 1 {
                entry.view.insert(ln, viewed_line(line));
            }
        }
        if !untruncated_lines.is_empty() {
            entry.last_view_seq = seq;
        }
    }

    /// Records one or more displayed spans (`Read(symbol=...)`, diagnostic windows, failed-`Edit`
    /// windows) into `disk_hash` and `view`.
    pub fn record_viewed_spans(
        &mut self,
        path: &Path,
        full_file_bytes: &[u8],
        spans: &[(usize, &[&str])],
    ) {
        let file_hash = *blake3::hash(full_file_bytes).as_bytes();
        let lines: Vec<(usize, &str)> = spans
            .iter()
            .flat_map(|&(start, lines)| lines.iter().enumerate().map(move |(i, l)| (start + i, *l)))
            .collect();
        self.record_viewed_lines(path, file_hash, &lines);
        if let Some(entry) = self.files.get_mut(&tracker_key(path)) {
            entry.write_anchored = true;
        }
    }

    /// Records individual displayed lines `(line_no, text)` of the file version hashed as
    /// `file_hash` into `disk_hash` and `view` (used by `Grep`, `Bash` diagnostic prefetch, and
    /// failed-`Edit` windows without unlocking whole-file `Write` overwrites).
    pub fn record_viewed_lines(
        &mut self,
        path: &Path,
        file_hash: [u8; 32],
        lines: &[(usize, &str)],
    ) {
        if lines.is_empty() {
            return;
        }
        let seq = self.bump_seq();
        let entry = self
            .files
            .entry(tracker_key(path))
            .or_insert_with(|| TrackedFile::new(path, file_hash, Some(file_hash)));
        if entry.disk_hash != file_hash {
            entry.write_anchored = false;
        }
        entry.disk_hash = file_hash;
        if entry.view_disk_hash != Some(file_hash) {
            entry.view.clear();
            entry.view_disk_hash = Some(file_hash);
        }
        for &(ln, line) in lines {
            if ln >= 1 {
                entry.view.insert(ln, viewed_line(line));
            }
        }
        entry.last_view_seq = seq;
        entry.last_stub.set(None);
    }

    /// Rebuilds views from the `Read` results still present in `messages` (after `--resume`,
    /// `load_session` or cold-pruning): every numbered line is checked against the file on disk
    /// and only lines that still match are seeded, under the file's current `disk_hash`.
    /// Does not grant a `Write` anchor on newly created entries because historical full-file
    /// hashes cannot be proven from `Read` text alone.
    pub fn rehydrate_from_messages(
        &mut self,
        workspace_root: &Path,
        deny_patterns: &[String],
        messages: &[Arc<Message>],
    ) {
        const MAX_FILES: usize = 64;
        const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;

        let mut read_calls: HashMap<&str, &str> = HashMap::new();
        for msg in messages.iter().filter(|m| m.role == Role::Assistant) {
            for block in &msg.content {
                if let ContentBlock::ToolUse {
                    id, name, input, ..
                } = block
                    && name == "Read"
                    && let Some(fp) = input.get("file_path").and_then(serde_json::Value::as_str)
                {
                    read_calls.insert(id.as_str(), fp);
                }
            }
        }
        if read_calls.is_empty() {
            return;
        }
        // raw path -> line -> shown text (later results win).
        let mut shown: BTreeMap<&str, BTreeMap<usize, &str>> = BTreeMap::new();
        for msg in messages.iter().filter(|m| m.role == Role::User) {
            for block in &msg.content {
                let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error: false,
                } = block
                else {
                    continue;
                };
                let Some(&raw_path) = read_calls.get(tool_use_id.as_str()) else {
                    continue;
                };
                for tb in content {
                    if let ToolResultBlock::Text { text } = tb {
                        let lines = shown.entry(raw_path).or_default();
                        for (ln, line) in parse_numbered_lines(text) {
                            lines.insert(ln, line);
                        }
                    }
                }
            }
        }

        let deny = WorkspaceDenyPolicy::from_patterns_fail_closed(deny_patterns);
        for (raw_path, lines) in shown
            .into_iter()
            .filter(|(_, l)| !l.is_empty())
            .take(MAX_FILES)
        {
            let Some((path, content)) = crate::files::read_confined_utf8_bounded(
                workspace_root,
                &deny,
                raw_path,
                MAX_FILE_BYTES,
            ) else {
                continue;
            };
            let disk: Vec<&str> = content.lines().collect();
            let matching: Vec<(usize, &str)> = lines
                .into_iter()
                .filter(|&(ln, text)| {
                    disk.get(ln - 1)
                        .is_some_and(|d| hash_line(d) == hash_line(text))
                })
                .collect();
            let file_hash = *blake3::hash(content.as_bytes()).as_bytes();
            self.record_viewed_lines(&path, file_hash, &matching);
        }
    }

    /// Returns the last full-file BLAKE3 digest known to the harness for `path`, if any.
    pub fn disk_hash(&self, path: &Path) -> Option<[u8; 32]> {
        self.files.get(&tracker_key(path)).map(|f| f.disk_hash)
    }

    /// Returns the exact sequence of [`ViewedLine`] fingerprints for `start_line..=end_line`
    /// if and only if every line in that inclusive range was previously shown to the model.
    pub fn viewed_range(
        &self,
        path: &Path,
        start_line: usize,
        end_line: usize,
    ) -> Option<Vec<ViewedLine>> {
        if start_line == 0 || end_line < start_line {
            return None;
        }
        let entry = self.files.get(&tracker_key(path))?;
        let count = end_line.checked_sub(start_line)?.checked_add(1)?;
        if count > entry.view.len() {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for ln in start_line..=end_line {
            let vl = *entry.view.get(&ln)?;
            out.push(vl);
        }
        Some(out)
    }

    /// Checks whether a re-read of `path` over `range` can return a 1-line stub or compact diff.
    ///
    /// Only returns [`ReadDelta::UnchangedStub`] when BOTH the slice AND the full-file
    /// `disk_hash` are unchanged, preventing a stale-`Write` / unchanged-`Read` deadlock when
    /// only line endings, trailing newline, or lines outside a partial slice changed on disk.
    /// A range inside lines already in view (same file version) also stubs. Two identical
    /// consecutive stubbed reads never happen: the second one returns [`ReadDelta::FullNeeded`].
    pub fn check_reread(
        &self,
        path: &Path,
        full_file_bytes: &[u8],
        current_raw: &str,
        range: (usize, usize),
        is_full_file: bool,
    ) -> ReadDelta {
        let Some(entry) = self.files.get(&tracker_key(path)) else {
            return ReadDelta::FullNeeded;
        };
        let delta = classify_reread(
            entry,
            path,
            full_file_bytes,
            current_raw,
            range,
            is_full_file,
        );
        if matches!(delta, ReadDelta::UnchangedStub(_)) {
            if entry.last_stub.record_or_escape(range) {
                return ReadDelta::FullNeeded;
            }
        } else {
            entry.last_stub.set(None);
        }
        delta
    }
}

fn classify_reread(
    entry: &TrackedFile,
    path: &Path,
    full_file_bytes: &[u8],
    current_raw: &str,
    range: (usize, usize),
    is_full_file: bool,
) -> ReadDelta {
    let cur_file_hash = *blake3::hash(full_file_bytes).as_bytes();
    if let Some(ref prev) = entry.last_slice {
        let same_window = prev.range == range;
        let both_full = prev.is_full_file && is_full_file && prev.range.0 == range.0;
        if same_window || both_full {
            let cur_slice_hash = *blake3::hash(current_raw.as_bytes()).as_bytes();
            if same_window && cur_slice_hash == prev.hash {
                if cur_file_hash == entry.disk_hash {
                    return ReadDelta::UnchangedStub(format!(
                        "[unchanged: {} lines {}-{} identical to previous read]",
                        path.display(),
                        range.0,
                        range.1
                    ));
                }
                // Full file bytes changed (e.g. CRLF/trailing newline or out-of-window edit):
                // force a fresh read so `disk_hash` syncs and `Write` never loops on stale hash.
                return ReadDelta::FullNeeded;
            }
            if let Some(prev_raw) = prev.raw_content.as_deref() {
                let unified = format_absolute_unified_diff(prev_raw, current_raw, range.0, range.1);
                if !unified.is_empty() && unified.len() + 64 < current_raw.len() {
                    return ReadDelta::UnifiedDiff(format!(
                        "[changed since previous read — unified diff for {} lines {}-{}]\n{unified}",
                        path.display(),
                        range.0,
                        range.1
                    ));
                }
            }
        }
    }
    // Sub-range of lines already in view for this exact file version.
    let in_view = cur_file_hash == entry.disk_hash
        && entry.view_disk_hash == Some(cur_file_hash)
        && range.0 >= 1
        && current_raw.split('\n').enumerate().all(|(i, line)| {
            entry
                .view
                .get(&(range.0 + i))
                .is_some_and(|v| v.hash == hash_line(line))
        });
    if in_view {
        return ReadDelta::UnchangedStub(format!(
            "[unchanged: {} lines {}-{} match what you last saw; Read again or pass fresh:true for the full text]",
            path.display(),
            range.0,
            range.1
        ));
    }
    ReadDelta::FullNeeded
}

fn is_truncated_read_rendering(rest: &str) -> bool {
    let Some((_, tail)) = rest.rsplit_once(" [... line truncated; ") else {
        return false;
    };
    let Some(body) = tail.strip_suffix(']') else {
        return false;
    };
    let Some(digits_end) = body.find(' ') else {
        return false;
    };
    let (digits, after_digits) = body.split_at(digits_end);
    let valid_tail = after_digits == " total chars"
        || after_digits
            .strip_prefix(" total chars; use Bash or Edit(old_string) past col ")
            .is_some_and(|cols| !cols.is_empty() && cols.bytes().all(|b| b.is_ascii_digit()));
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && valid_tail
}

/// Parses `N\ttext` lines as rendered by `Read` (skipping truncated renderings).
pub(crate) fn parse_numbered_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.split('\n').filter_map(|line| {
        let (num, rest) = line.split_once('\t')?;
        let ln: usize = num.parse().ok()?;
        (ln >= 1 && !is_truncated_read_rendering(rest)).then_some((ln, rest))
    })
}

/// Changed line range in the new file for `ops` (an insertion-free deletion maps to one line).
fn changed_new_range(ops: &[DiffOp], new_len: usize) -> (usize, usize) {
    let mut changed = ops.iter().filter(|op| !matches!(op, DiffOp::Equal { .. }));
    let Some(first) = changed.next() else {
        return (1, new_len.max(1));
    };
    let last = changed.next_back().unwrap_or(first);
    let start = (first.new_range().start + 1).min(new_len.max(1));
    let end = last.new_range().end.max(start).min(new_len.max(1));
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_slice_budget_evicts_oldest_but_keeps_hash_stubs() {
        let mut tracker = ReadTracker::new();
        let big = "x".repeat(MAX_RAW_SLICE_BYTES / 3 + 1);
        let paths: Vec<PathBuf> = (0..4).map(|i| PathBuf::from(format!("/ws/f{i}"))).collect();
        for p in &paths {
            tracker.record_slice(p, big.as_bytes(), &big, (1, 1), true);
        }
        assert!(
            tracker.raw_bytes <= MAX_RAW_SLICE_BYTES,
            "budget exceeded: {}",
            tracker.raw_bytes
        );
        let oldest = tracker.files[&tracker_key(&paths[0])]
            .last_slice
            .as_ref()
            .expect("slice");
        assert!(oldest.raw_content.is_none(), "oldest raw text evicted");
        assert!(
            matches!(
                tracker.check_reread(&paths[0], big.as_bytes(), &big, (1, 1), true),
                ReadDelta::UnchangedStub(_)
            ),
            "unchanged re-read still stubs from the hash"
        );
        let changed = format!("{big}y");
        assert!(
            matches!(
                tracker.check_reread(&paths[0], changed.as_bytes(), &changed, (1, 1), true),
                ReadDelta::FullNeeded
            ),
            "evicted slice falls back to a full read"
        );
        tracker.invalidate(&paths[3]);
        tracker.record_write(&paths[2], b"new");
        assert_eq!(tracker.raw_bytes, 0, "accounting returns to zero");
    }

    #[test]
    fn subrange_stub_escapes_on_repeat_and_compaction_keeps_disk_hashes() {
        fn assert_sync<T: Send + Sync>() {}
        assert_sync::<ReadTracker>();

        let mut tracker = ReadTracker::new();
        let p = Path::new("/ws/sub.rs");
        let full: Vec<String> = (1..=20).map(|i| format!("let v{i} = {i};")).collect();
        let full_raw = full.join("\n");
        let bytes = full_raw.as_bytes();
        tracker.record_slice(p, bytes, &full_raw, (1, 20), true);
        let sub = full[4..8].join("\n");
        let shared: &ReadTracker = &tracker;
        assert!(matches!(
            shared.check_reread(p, bytes, &sub, (5, 8), false),
            ReadDelta::UnchangedStub(_)
        ));
        assert!(
            matches!(
                shared.check_reread(p, bytes, &sub, (5, 8), false),
                ReadDelta::FullNeeded
            ),
            "second identical stubbed read gets the full text"
        );
        // A different file version never stubs.
        let changed = format!("{full_raw}\n");
        assert!(matches!(
            tracker.check_reread(p, changed.as_bytes(), &sub, (5, 8), false),
            ReadDelta::FullNeeded
        ));

        let hash = *blake3::hash(bytes).as_bytes();
        assert!(tracker.is_range_viewed(p, &hash, 1, 20));
        tracker.clear_views_keep_disk_hashes();
        assert_eq!(tracker.disk_hash(p), Some(hash));
        assert!(!tracker.is_range_viewed(p, &hash, 1, 1));
        assert_eq!(tracker.raw_bytes, 0);
    }

    #[test]
    fn edited_files_snapshot_lists_latest_changes_first() {
        let mut tracker = ReadTracker::new();
        let a = Path::new("/ws/a.rs");
        let b = Path::new("/ws/b.rs");
        tracker.rebase_after_edit(a, "x\ny\nz\n", "x\nY\nY2\nz\n");
        tracker.record_write(b, b"one\ntwo");
        let snap = tracker.edited_files_snapshot(5);
        assert_eq!(
            snap,
            vec![
                EditedFile {
                    path: b.to_path_buf(),
                    changed: (1, 2)
                },
                EditedFile {
                    path: a.to_path_buf(),
                    changed: (2, 3)
                },
            ]
        );
        assert!(tracker.activity(a).edited && !tracker.activity(a).viewed);
        assert_eq!(tracker.edited_files_snapshot(1).len(), 1);
    }

    #[test]
    fn unchanged_and_same_second_edit_detected_by_blake3() {
        let mut tracker = ReadTracker::new();
        let p = Path::new("/ws/a.rs");
        let v1 = "fn a() {\n    let x = 1;\n    let y = 2;\n    let z = 3;\n    let w = 4;\n    let q = 5;\n    let r = 6;\n}";
        let v2 = "fn a() {\n    let x = 9;\n    let y = 2;\n    let z = 3;\n    let w = 4;\n    let q = 5;\n    let r = 6;\n}";
        tracker.record_slice(p, v1.as_bytes(), v1, (1, 8), true);
        assert!(
            matches!(
                tracker.check_reread(p, v1.as_bytes(), v1, (1, 8), true),
                ReadDelta::UnchangedStub(_)
            ),
            "identical content should return UnchangedStub"
        );
        // Trailing-newline-only change MUST NOT return UnchangedStub (avoids Write/Read deadlock!).
        let v1_nl = format!("{v1}\n");
        assert!(
            matches!(
                tracker.check_reread(p, v1_nl.as_bytes(), v1, (1, 8), true),
                ReadDelta::FullNeeded
            ),
            "trailing-newline change must refresh disk_hash instead of stubbing"
        );
        // Even with identical byte length and same mtime, BLAKE3 catches the edit!
        assert!(
            matches!(
                tracker.check_reread(p, v2.as_bytes(), v2, (1, 8), true),
                ReadDelta::FullNeeded | ReadDelta::UnifiedDiff(_)
            ),
            "edited content must not return UnchangedStub"
        );
    }

    #[test]
    fn reread_diff_uses_absolute_line_numbers_and_reports_line_shifts() {
        let mut tracker = ReadTracker::new();
        let p = Path::new("/ws/big.rs");

        // 1. Offset slice starting at line 100: diff header must say @@ -100,... @@, NEVER @@ -1,... @@
        let mut old_lines: Vec<String> = (100..=140)
            .map(|i| format!("    let line_{i} = compute_value({i});"))
            .collect();
        let old_raw = old_lines.join("\n");
        tracker.record_slice(p, old_raw.as_bytes(), &old_raw, (100, 140), false);

        old_lines[2] = "    let line_102 = compute_value(999);".to_string();
        let new_raw = old_lines.join("\n");

        match tracker.check_reread(p, new_raw.as_bytes(), &new_raw, (100, 140), false) {
            ReadDelta::UnifiedDiff(diff) => {
                assert!(
                    diff.contains("@@ -100,5 +100,5 @@"),
                    "expected absolute @@ header starting at 100, got:\n{diff}"
                );
                assert!(
                    !diff.contains("@@ -1,"),
                    "must never emit slice-relative @@ -1 header, got:\n{diff}"
                );
            }
            other => panic!("expected UnifiedDiff, got: {other:?}"),
        }

        // 2. Full-file re-read after inserting 3 lines reports exact shift note
        let full_v1: Vec<String> = (1..=40)
            .map(|i| format!("pub fn item_{i}() -> usize {{ {i} }}"))
            .collect();
        let full_v1_raw = full_v1.join("\n");
        tracker.record_slice(p, full_v1_raw.as_bytes(), &full_v1_raw, (1, 40), true);

        let mut full_v2 = full_v1;
        full_v2.splice(
            9..10,
            vec![
                "pub fn item_10_a() -> usize { 101 }".to_string(),
                "pub fn item_10_b() -> usize { 102 }".to_string(),
                "pub fn item_10_c() -> usize { 103 }".to_string(),
                "pub fn item_10_d() -> usize { 104 }".to_string(),
            ],
        );
        let full_v2_raw = full_v2.join("\n");
        match tracker.check_reread(p, full_v2_raw.as_bytes(), &full_v2_raw, (1, 43), true) {
            ReadDelta::UnifiedDiff(diff) => {
                assert!(
                    diff.contains("@@ -8,5 +8,8 @@"),
                    "expected absolute @@ -8,5 +8,8 @@ header, got:\n{diff}"
                );
                assert!(
                    diff.contains("[lines after L10 shifted by +3]"),
                    "expected shift note, got:\n{diff}"
                );
            }
            other => panic!("expected UnifiedDiff for shifted full file, got: {other:?}"),
        }
    }

    #[test]
    fn image_view_dedups_unchanged_reread_escapes_on_repeat_and_clears_on_compaction() {
        let mut tracker = ReadTracker::new();
        let p = Path::new("/ws/shot.png");
        let v1 = b"png-bytes-v1";
        let v2 = b"png-bytes-v2";

        assert!(!tracker.check_image_unchanged(p, v1));
        tracker.record_image_view(p, v1);

        // First unchanged re-read emits stub; immediate second repeat escapes to full image.
        assert!(tracker.check_image_unchanged(p, v1));
        assert!(!tracker.check_image_unchanged(p, v1));

        // Recording again re-arms the view; changing bytes invalidates unchanged check.
        tracker.record_image_view(p, v1);
        assert!(!tracker.check_image_unchanged(p, v2));

        // Compaction / cold-prune clears views while keeping disk hashes.
        tracker.clear_views_keep_disk_hashes();
        assert!(!tracker.check_image_unchanged(p, v1));
        assert!(tracker.disk_hash(p).is_some());
    }
}
