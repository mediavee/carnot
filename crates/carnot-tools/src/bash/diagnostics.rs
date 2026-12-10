//! Failure follow-ups for `Bash`: numbered source around reported error sites (seeded into the
//! [`ReadTracker`] so the model can `Edit` them directly) and a per-command delta of failure
//! signatures between consecutive runs.

use crate::files::{reject_denied_workspace_path, resolve_confined_path};
use crate::tracker::ReadTracker;
use carnot_sandbox::WorkspaceDenyPolicy;
use regex::Regex;
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

const MAX_SITES: usize = 3;
/// Candidate sites inspected before giving up (bounds filesystem work on huge logs).
const MAX_CANDIDATES: usize = 24;
const WINDOW_RADIUS: usize = 6;
const MAX_CONTEXT_BYTES: usize = 2_560;
const MAX_SOURCE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_LINE_CHARS: usize = 240;
const HEADER: &str = "[carnot:diagnostic-context]";

static RUST_SITE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-->\s+([^\s:]+):(\d+)").expect("valid rustc site regex"));
static PYTHON_SITE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"File "([^"]+)", line (\d+)"#).expect("valid python site regex"));
static GENERIC_SITE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[\s(\['"])((?:\.{0,2}/)?[\w.\-/]*[\w\-]\.[A-Za-z][A-Za-z0-9]{0,9}):(\d+)"#)
        .expect("valid path:line regex")
});

/// Up to [`MAX_CANDIDATES`] unique `(path, line)` sites in order of appearance (rustc
/// `--> path:line:col`, Python `File "path", line N`, and `path:line(:col)?`).
pub(super) fn extract_error_sites(output: &str) -> Vec<(String, usize)> {
    let mut seen: HashSet<(String, usize)> = HashSet::new();
    let mut out = Vec::new();
    for line in output.lines() {
        if !line.contains(':') && !line.contains("File \"") {
            continue;
        }
        for re in [&*RUST_SITE, &*PYTHON_SITE, &*GENERIC_SITE] {
            for caps in re.captures_iter(line) {
                let (Some(p), Some(n)) = (caps.get(1), caps.get(2)) else {
                    continue;
                };
                let Ok(ln) = n.as_str().parse::<usize>() else {
                    continue;
                };
                let site = (p.as_str().to_string(), ln);
                if ln >= 1 && seen.insert(site.clone()) {
                    out.push(site);
                    if out.len() >= MAX_CANDIDATES {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Builds the `[carnot:diagnostic-context]` block for the error sites in `output` that are
/// confined to `workspace_root`, allowed by `deny`, readable text, and not already in the model's
/// view; every shown window is recorded into `tracker`.
pub(super) fn diagnostic_context(
    workspace_root: &Path,
    exec_dir: &Path,
    deny: &WorkspaceDenyPolicy,
    tracker: &Mutex<ReadTracker>,
    output: &str,
) -> Option<String> {
    let ws_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut block = String::new();
    let mut shown = 0usize;
    let mut done: HashSet<(PathBuf, usize)> = HashSet::new();
    for (raw, line_no) in extract_error_sites(output) {
        if shown >= MAX_SITES {
            break;
        }
        let Some((path, content)) = load_site(workspace_root, exec_dir, deny, &raw) else {
            continue;
        };
        if !done.insert((path.clone(), line_no)) {
            continue;
        }
        let lines: Vec<&str> = content.lines().collect();
        if line_no > lines.len() {
            continue;
        }
        let start = line_no.saturating_sub(WINDOW_RADIUS).max(1);
        let end = (line_no + WINDOW_RADIUS).min(lines.len());
        let window = &lines[start - 1..end];
        // Clipped lines would make the recorded view differ from what the model saw.
        if window.iter().any(|l| l.chars().count() > MAX_LINE_CHARS) {
            continue;
        }
        let file_hash = *blake3::hash(content.as_bytes()).as_bytes();
        let mut guard = tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_range_viewed(&path, &file_hash, start, end) {
            continue;
        }
        let display = path
            .strip_prefix(&ws_canon)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let mut section = format!("{display}:{line_no}\n");
        for (i, l) in window.iter().enumerate() {
            let _ = writeln!(section, "{}\t{l}", start + i);
        }
        let header_len = if block.is_empty() {
            HEADER.len() + 1
        } else {
            0
        };
        if header_len + block.len() + section.len() > MAX_CONTEXT_BYTES {
            continue;
        }
        if block.is_empty() {
            block.push_str(HEADER);
            block.push('\n');
        }
        block.push_str(&section);
        guard.record_viewed_lines(
            &path,
            file_hash,
            &window
                .iter()
                .enumerate()
                .map(|(i, l)| (start + i, *l))
                .collect::<Vec<_>>(),
        );
        shown += 1;
    }
    (!block.is_empty()).then(|| block.trim_end().to_string())
}

/// Resolves a reported path (relative to `exec_dir`, then to the workspace) to a confined,
/// allowed, regular UTF-8 text file and returns its canonical path and content.
fn load_site(
    workspace_root: &Path,
    exec_dir: &Path,
    deny: &WorkspaceDenyPolicy,
    raw: &str,
) -> Option<(PathBuf, String)> {
    let raw_path = Path::new(raw);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        [exec_dir.join(raw_path), workspace_root.join(raw_path)]
            .into_iter()
            .find(|p| p.is_file())?
    };
    let candidate_str = candidate.to_string_lossy();
    let path = resolve_confined_path(workspace_root, &[], &candidate_str).ok()?;
    reject_denied_workspace_path(workspace_root, deny, &candidate_str, &path).ok()?;
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() > MAX_SOURCE_BYTES {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    if bytes[..bytes.len().min(8_192)].contains(&0) {
        return None;
    }
    String::from_utf8(bytes).ok().map(|content| (path, content))
}

/// Failure signatures of the latest failing run of recent commands (bounded ring).
#[derive(Debug, Default)]
pub(super) struct FailureMemory {
    entries: VecDeque<(String, BTreeSet<String>)>,
}

const FAILURE_MEMORY_COMMANDS: usize = 16;

impl FailureMemory {
    /// Records the outcome of `command` and returns the delta line against its previous failing
    /// run, if there was one.
    pub(super) fn observe(&mut self, command: &str, exit: i32, output: &str) -> Option<String> {
        let key = command.split_whitespace().collect::<Vec<_>>().join(" ");
        let previous = self
            .entries
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|i| self.entries.remove(i))
            .map(|(_, sigs)| sigs);
        if exit == 0 {
            return previous
                .filter(|p| !p.is_empty())
                .map(|p| format!("[carnot:delta all {} previous failures fixed]", p.len()));
        }
        let current = carnot_cas::failure_signatures(output);
        let line = previous
            .filter(|p| !p.is_empty() || !current.is_empty())
            .map(|p| {
                let fixed = p.difference(&current).count();
                let new = current.difference(&p).count();
                let still = current.intersection(&p).count();
                format!("[carnot:delta fixed {fixed} · new {new} · still {still}]")
            });
        self.entries.push_back((key, current));
        while self.entries.len() > FAILURE_MEMORY_COMMANDS {
            self.entries.pop_front();
        }
        line
    }
}
