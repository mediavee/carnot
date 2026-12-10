//! Native workspace-confined `Grep` tool (regex search powered by `ignore` + `globset` —
//! the exact directory-walking and `.gitignore` engine of `ripgrep`).
//!
//! Runs concurrently with `Read` during streaming (`ToolEffects::global_read()`), honors
//! `.gitignore` + nested `.gitignore` + `.git/info/exclude` + `!` negations, skips binary files
//! and build artifacts, and enforces strict symlink confinement. It collects up to `4 * limit`
//! candidates, ranks them toward the model's working set (recently edited, then read files, then
//! definitions, then source over test/doc trees), keeps `limit`, groups them by file, and seeds the
//! shown lines into the [`ReadTracker`] so a follow-up `Edit` needs no extra `Read`.

use crate::files::{reject_denied_workspace_path, resolve_confined_path};
use crate::tracker::{ReadTracker, is_read_tracking_suppressed};
use crate::{BoxFuture, Tool};
use carnot_core::{Result, ToolEffects, ToolOutput, ToolSpec};
use carnot_sandbox::WorkspaceDenyPolicy;
use globset::{GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

const DEFAULT_MATCH_LIMIT: usize = 60;
const MAX_CONTEXT_LINES: usize = 3;
/// Candidates collected per shown match, so ranking can pick the best `limit` of them.
const CANDIDATE_FACTOR: usize = 4;
const MAX_MATCH_LIMIT: usize = 200;
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_FILES_VISITED: usize = 25_000;
const MAX_LINE_CHARS: usize = 240;

const ALWAYS_SKIP_DIRS: &[&str] = &[
    ".git",
    ".carnot",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".cache",
];

#[derive(Debug)]
pub struct GrepTool {
    workspace_root: PathBuf,
    extra_roots: Vec<PathBuf>,
    deny_policy: Arc<WorkspaceDenyPolicy>,
    tracker: Option<Arc<Mutex<ReadTracker>>>,
}

impl GrepTool {
    pub fn new(workspace_root: PathBuf, extra_roots: Vec<PathBuf>) -> Self {
        Self {
            workspace_root,
            extra_roots,
            deny_policy: Arc::new(WorkspaceDenyPolicy::default()),
            tracker: None,
        }
    }

    #[must_use]
    pub fn with_deny_policy(mut self, deny_policy: Arc<WorkspaceDenyPolicy>) -> Self {
        self.deny_policy = deny_policy;
        self
    }

    /// Ranks results by the model's recent activity and seeds shown lines into `tracker`.
    #[must_use]
    pub fn with_read_tracker(mut self, tracker: Arc<Mutex<ReadTracker>>) -> Self {
        self.tracker = Some(tracker);
        self
    }
}

impl Tool for GrepTool {
    fn spec(&self) -> ToolSpec {
        crate::canonical_tool_spec("Grep")
    }

    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::global_read()
    }

    fn execute(
        &self,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        let ws = self.workspace_root.clone();
        let extra = self.extra_roots.clone();
        let deny = Arc::clone(&self.deny_policy);
        let tracker = self.tracker.clone();

        Box::pin(async move {
            let suppress_tracking = is_read_tracking_suppressed();
            let Some(pattern) = input
                .get("pattern")
                .and_then(Value::as_str)
                .map(str::to_string)
            else {
                return Ok(ToolOutput::err_text("Grep requires `pattern`"));
            };
            if pattern.is_empty() {
                return Ok(ToolOutput::err_text("Grep `pattern` must not be empty"));
            }
            let raw_path = input
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(".")
                .to_string();
            let ext_filter = input
                .get("ext")
                .and_then(Value::as_str)
                .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            let glob_raw = input
                .get("glob")
                .and_then(Value::as_str)
                .map(|s| s.trim().trim_start_matches("./").trim_start_matches('/'))
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let case_insensitive = input
                .get("case_insensitive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let limit = input
                .get("limit")
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
                .map_or(DEFAULT_MATCH_LIMIT, |v| {
                    (v as usize).clamp(1, MAX_MATCH_LIMIT)
                });
            let context = input
                .get("context")
                .and_then(Value::as_u64)
                .map_or(0, |v| usize::try_from(v).unwrap_or(MAX_CONTEXT_LINES))
                .min(MAX_CONTEXT_LINES);

            tokio::task::spawn_blocking(move || -> Result<ToolOutput> {
                let re = match RegexBuilder::new(&pattern)
                    .case_insensitive(case_insensitive)
                    .size_limit(2 * 1024 * 1024)
                    .build()
                {
                    Ok(r) => r,
                    Err(e) => {
                        return Ok(ToolOutput::err_text(format!(
                            "Invalid regex `{pattern}`: {e}"
                        )));
                    }
                };
                let buffer_re = whole_buffer_regex(&pattern, case_insensitive);

                let glob_filter = match glob_raw {
                    Some(ref pat) => match GlobBuilder::new(pat).literal_separator(true).build() {
                        Ok(g) => Some((g.compile_matcher(), pat.contains('/'))),
                        Err(e) => {
                            return Ok(ToolOutput::err_text(format!("Invalid glob `{pat}`: {e}")));
                        }
                    },
                    None => None,
                };

                let target = match resolve_confined_path(&ws, &extra, &raw_path) {
                    Ok(p) => p,
                    Err(msg) => return Ok(ToolOutput::err_text(msg)),
                };
                if let Err(msg) = reject_denied_workspace_path(&ws, &deny, &raw_path, &target) {
                    return Ok(ToolOutput::err_text(msg));
                }
                let ws_canon = fs::canonicalize(&ws).unwrap_or_else(|_| ws.clone());
                let search_root_canon =
                    fs::canonicalize(&target).unwrap_or_else(|_| target.clone());

                let mut state = SearchState {
                    ws_canon: &ws_canon,
                    search_root_canon: &search_root_canon,
                    deny: &deny,
                    re: &re,
                    buffer_re: buffer_re.as_ref(),
                    buf: Vec::new(),
                    ext_filter: ext_filter.as_deref(),
                    glob_filter: glob_filter.as_ref().map(|(m, h)| (m, *h)),
                    cap: limit.saturating_mul(CANDIDATE_FACTOR),
                    context,
                    visited_files: 0,
                    files_scanned: 0,
                    candidates: Vec::new(),
                    files: Vec::new(),
                    truncated: false,
                };

                if target.is_file() {
                    state.search_file(&target, &target);
                } else if target.is_dir() {
                    let deny_filter = Arc::clone(&deny);
                    let ws_filter = ws_canon.clone();
                    let mut builder = WalkBuilder::new(&target);
                    builder
                        .hidden(false)
                        .ignore(false)
                        .parents(false)
                        .git_ignore(true)
                        .git_exclude(false)
                        .git_global(false)
                        .require_git(false)
                        .follow_links(false)
                        .sort_by_file_name(std::cmp::Ord::cmp)
                        .filter_entry(move |entry| {
                            if entry.depth() == 0 {
                                return true;
                            }
                            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
                            if is_dir
                                && let Some(name) = entry.file_name().to_str()
                                && ALWAYS_SKIP_DIRS.contains(&name)
                            {
                                return false;
                            }
                            !is_denied(&deny_filter, &ws_filter, entry.path(), is_dir)
                        });

                    // Confine ignore rules strictly inside `ws_canon` (never load `~/.gitignore`
                    // or parent dirs above the workspace!). Still honor `.git/info/exclude` and
                    // intermediate `.gitignore` files between `ws_canon` and a subdir `target`.
                    let git_exclude = ws_canon.join(".git").join("info").join("exclude");
                    if git_exclude.is_file() {
                        let _ = builder.add_ignore(&git_exclude);
                    }
                    if let Ok(rel_sub) = search_root_canon.strip_prefix(&ws_canon)
                        && !rel_sub.as_os_str().is_empty()
                    {
                        let mut cur = ws_canon.clone();
                        let root_gi = cur.join(".gitignore");
                        if root_gi.is_file() {
                            let _ = builder.add_ignore(&root_gi);
                        }
                        if let Some(parent) = rel_sub.parent() {
                            for comp in parent.components() {
                                cur.push(comp);
                                let gi = cur.join(".gitignore");
                                if gi.is_file() {
                                    let _ = builder.add_ignore(&gi);
                                }
                            }
                        }
                    }

                    for entry in builder.build().flatten() {
                        if state.truncated
                            || state.visited_files >= MAX_FILES_VISITED
                            || cancel.is_cancelled()
                        {
                            break;
                        }
                        if entry.depth() == 0 {
                            continue;
                        }
                        let Some(ft) = entry.file_type() else {
                            continue;
                        };
                        let path = entry.path();
                        if ft.is_symlink() {
                            let Ok(resolved) =
                                resolve_confined_path(&ws, &extra, &path.to_string_lossy())
                            else {
                                continue;
                            };
                            if !deny.is_empty()
                                && (is_denied(&deny, &ws_canon, path, false)
                                    || is_denied(&deny, &ws_canon, &resolved, resolved.is_dir()))
                            {
                                continue;
                            }
                            state.consider_file(&resolved, path);
                        } else if ft.is_file() {
                            // `filter_entry` already applied the deny policy to this path.
                            state.consider_file(path, path);
                        }
                    }
                } else {
                    return Ok(ToolOutput::err_text(format!("Path not found: {raw_path}")));
                }

                if cancel.is_cancelled() {
                    return Ok(ToolOutput::err_text("Grep cancelled"));
                }

                let scan_capped = state.visited_files >= MAX_FILES_VISITED && !state.truncated;
                let scan_warning = format!(
                    "\n[warning: file scan capped at {MAX_FILES_VISITED} files — narrow `path` or `ext`]"
                );
                if state.candidates.is_empty() {
                    let mut msg = format!("[no matches for `{pattern}` in {raw_path}]");
                    if scan_capped {
                        msg.push_str(&scan_warning);
                    }
                    return Ok(ToolOutput::ok_text(msg).with_details(json!({
                        "matches": 0,
                        "files_scanned": state.files_scanned,
                        "scan_capped": scan_capped,
                    })));
                }

                let found = state.candidates.len();
                let truncated = state.truncated || found > limit;
                let tracker = tracker.as_deref().filter(|_| !suppress_tracking);
                let shown = rank_and_trim(&state.files, state.candidates, limit, tracker);
                let mut out = render_and_seed(&state.files, &shown, tracker);
                if truncated {
                    let more = if state.truncated { "+" } else { "" };
                    let _ = write!(
                        out,
                        "\n[showing {} of {found}{more} matches, ranked by relevance — narrow `path`/`ext` or increase `limit`]",
                        shown.len()
                    );
                }
                if scan_capped {
                    out.push_str(&scan_warning);
                }
                Ok(ToolOutput::ok_text(out).with_details(json!({
                    "matches": shown.len(),
                    "truncated": truncated,
                    "files_scanned": state.files_scanned,
                    "scan_capped": scan_capped,
                })))
            })
            .await
            .map_err(|e| carnot_core::CarnotError::Tool {
                tool: "Grep".into(),
                message: format!("task join error: {e}"),
            })?
        })
    }
}

/// Ranks candidates (recently edited files, recently read files, definition lines, source trees
/// before test/doc trees, then path and line) and keeps the best `limit`.
fn rank_and_trim(
    files: &[HitFile],
    mut candidates: Vec<Candidate>,
    limit: usize,
    tracker: Option<&Mutex<ReadTracker>>,
) -> Vec<Candidate> {
    let file_rank: Vec<(u8, u8)> = {
        let guard = tracker.map(|t| t.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        files
            .iter()
            .map(|f| {
                let activity = guard
                    .as_ref()
                    .map(|g| g.activity(&f.path))
                    .unwrap_or_default();
                let recency = if activity.edited {
                    0
                } else if activity.viewed {
                    1
                } else {
                    2
                };
                (recency, tree_rank(&f.rel))
            })
            .collect()
    };
    candidates.sort_by(|a, b| {
        let (ra, ta) = file_rank[a.file];
        let (rb, tb) = file_rank[b.file];
        ra.cmp(&rb)
            .then_with(|| b.is_def.cmp(&a.is_def))
            .then_with(|| ta.cmp(&tb))
            .then_with(|| files[a.file].rel.cmp(&files[b.file].rel))
            .then_with(|| a.line_no.cmp(&b.line_no))
    });
    candidates.truncate(limit);
    candidates
}

/// Source trees first, then other paths, then test/doc/benchmark trees.
fn tree_rank(rel: &str) -> u8 {
    let mut parts = rel.split('/');
    parts.next_back();
    let dirs: Vec<&str> = parts.collect();
    let low = [
        "tests",
        "test",
        "docs",
        "doc",
        "benchmarks",
        "benches",
        "examples",
    ];
    if dirs.iter().any(|d| low.contains(d)) {
        2
    } else {
        u8::from(!dirs.iter().any(|d| matches!(*d, "src" | "crates" | "lib")))
    }
}

/// Whether `line` looks like a definition (`fn`, `struct`, `class`, `def`, ...).
fn is_definition(line: &str) -> bool {
    const KEYWORDS: &[&str] = &[
        "fn ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "class ",
        "def ",
        "func ",
        "type ",
        "interface ",
        "export ",
    ];
    let mut t = line.trim_start();
    loop {
        let rest = if let Some(r) = t.strip_prefix("pub(") {
            r.split_once(") ").map_or(t, |(_, r)| r)
        } else {
            ["pub ", "async ", "const ", "unsafe "]
                .iter()
                .find_map(|p| t.strip_prefix(p))
                .unwrap_or(t)
        };
        if rest.len() == t.len() {
            break;
        }
        t = rest;
    }
    KEYWORDS.iter().any(|k| t.starts_with(k))
}

/// Line text bounded at collection time so minified files never bloat memory before rendering.
#[derive(Debug)]
struct ClippedLine {
    text: String,
    clipped: bool,
}

impl ClippedLine {
    fn from_raw(line: &str) -> Self {
        let (text, clipped) = clip_line(line);
        Self {
            text: text.into_owned(),
            clipped,
        }
    }
}

fn clip_line(line: &str) -> (std::borrow::Cow<'_, str>, bool) {
    if line.chars().count() > MAX_LINE_CHARS {
        let s: String = line.chars().take(MAX_LINE_CHARS).collect();
        (format!("{s}...").into(), true)
    } else {
        (line.into(), false)
    }
}

/// Formats `shown` grouped by file (`path:` then `  L12: text`, context as `  L11- text`) and
/// records every unclipped shown line into the tracker.
fn render_and_seed(
    files: &[HitFile],
    shown: &[Candidate],
    tracker: Option<&Mutex<ReadTracker>>,
) -> String {
    let mut order: Vec<usize> = Vec::new();
    let mut per_file: HashMap<usize, Vec<usize>> = HashMap::new();
    for c in shown {
        let lines = per_file.entry(c.file).or_insert_with(|| {
            order.push(c.file);
            Vec::new()
        });
        lines.push(c.line_no);
    }
    let match_line: HashMap<(usize, usize), &ClippedLine> = shown
        .iter()
        .map(|c| ((c.file, c.line_no), &c.line))
        .collect();

    let mut out = String::new();
    let mut guard = tracker.map(|t| t.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    for file_idx in order {
        let file = &files[file_idx];
        let mut matches = per_file.remove(&file_idx).unwrap_or_default();
        matches.sort_unstable();
        // line -> (clipped line, is_match), in line order.
        let mut lines: BTreeMap<usize, (&ClippedLine, bool)> = BTreeMap::new();
        for &ln in &matches {
            for ctx in ln.saturating_sub(file.context_lines)..=ln + file.context_lines {
                if let Some(cl) = file.context.get(&ctx) {
                    lines.entry(ctx).or_insert((cl, false));
                }
            }
            if let Some(&cl) = match_line.get(&(file_idx, ln)) {
                lines.insert(ln, (cl, true));
            }
        }
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(out, "{}:", file.rel);
        let mut prev: Option<usize> = None;
        let mut seed: Vec<(usize, &str)> = Vec::with_capacity(lines.len());
        for (&ln, &(cl, is_match)) in &lines {
            if prev.is_some_and(|p| ln > p + 1) {
                out.push_str("\n  --");
            }
            prev = Some(ln);
            let sep = if is_match { ':' } else { '-' };
            let _ = write!(out, "\n  L{ln}{sep} {}", cl.text);
            if !cl.clipped {
                seed.push((ln, cl.text.as_str()));
            }
        }
        if let Some(g) = guard.as_mut() {
            g.record_viewed_lines(&file.path, file.hash, &seed);
        }
    }
    out
}

/// Deny check against an already-canonical workspace root (skips `check_path`'s per-call
/// `canonicalize` of the root). Fails closed on policy errors.
fn is_denied(deny: &WorkspaceDenyPolicy, ws_canon: &Path, path: &Path, is_dir: bool) -> bool {
    if deny.is_empty() {
        return false;
    }
    match path.strip_prefix(ws_canon) {
        Ok(rel) => deny
            .check_rel_str(&rel.to_string_lossy(), is_dir)
            .unwrap_or(true),
        Err(_) => deny.check_path(ws_canon, path, is_dir).unwrap_or(true),
    }
}

/// Builds a multi-line regex that finds exactly the lines `pattern` matches one by one in a
/// file without `\r`, or `None` when no such regex exists.
///
/// In multi-line mode `^`/`$` match at `\n`, and `\b` sees `\n` as a non-word character just as
/// a per-line search sees the line edge, so every other assertion behaves the same. Only text
/// anchors differ: `\A`, `\z`, `(?-m:^)` and `(?-m:$)` mark each line's edges in a per-line
/// search but the file's edges here.
fn whole_buffer_regex(pattern: &str, case_insensitive: bool) -> Option<Regex> {
    use regex_syntax::hir::Look;
    let hir = regex_syntax::ParserBuilder::new()
        .multi_line(true)
        .case_insensitive(case_insensitive)
        .build()
        .parse(pattern)
        .ok()?;
    let looks = hir.properties().look_set();
    if looks.contains(Look::Start) || looks.contains(Look::End) {
        return None;
    }
    RegexBuilder::new(pattern)
        .case_insensitive(case_insensitive)
        .multi_line(true)
        .size_limit(2 * 1024 * 1024)
        .build()
        .ok()
}

struct SearchState<'a> {
    ws_canon: &'a Path,
    search_root_canon: &'a Path,
    deny: &'a WorkspaceDenyPolicy,
    /// Per-line regex: the reference semantics of every search.
    re: &'a Regex,
    /// Multi-line twin of `re`, only when it finds exactly the same lines (see
    /// [`whole_buffer_regex`]).
    buffer_re: Option<&'a Regex>,
    /// Read buffer reused across files.
    buf: Vec<u8>,
    ext_filter: Option<&'a str>,
    glob_filter: Option<(&'a GlobMatcher, bool)>,
    /// Maximum candidates collected before the walk stops.
    cap: usize,
    /// Context lines kept around each match.
    context: usize,
    visited_files: usize,
    files_scanned: usize,
    candidates: Vec<Candidate>,
    files: Vec<HitFile>,
    truncated: bool,
}

/// One matching line (clipped at collection time) of `files[file]`.
#[derive(Debug)]
struct Candidate {
    file: usize,
    line_no: usize,
    line: ClippedLine,
    is_def: bool,
}

/// A file with at least one candidate.
#[derive(Debug)]
struct HitFile {
    rel: String,
    /// Path opened for the search (the tracker key).
    path: PathBuf,
    hash: [u8; 32],
    context_lines: usize,
    /// Clipped context lines around this file's candidates.
    context: BTreeMap<usize, ClippedLine>,
}

impl SearchState<'_> {
    fn rel_path(&self, path: &Path) -> String {
        path.strip_prefix(self.ws_canon)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    fn consider_file(&mut self, open_path: &Path, display_path: &Path) {
        self.visited_files += 1;
        if let Some(want_ext) = self.ext_filter {
            let got_ext = display_path
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase);
            if got_ext.as_deref() != Some(want_ext) {
                return;
            }
        }
        if let Some((gm, has_slash)) = self.glob_filter {
            let rel = self.rel_path(display_path);
            let rel_to_root = display_path
                .strip_prefix(self.search_root_canon)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"));
            let name = display_path
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            let matched = if has_slash {
                gm.is_match(&rel) || rel_to_root.as_deref().is_some_and(|r| gm.is_match(r))
            } else {
                gm.is_match(name.as_ref())
                    || gm.is_match(&rel)
                    || rel_to_root.as_deref().is_some_and(|r| gm.is_match(r))
            };
            if !matched {
                return;
            }
        }
        self.search_file(open_path, display_path);
    }

    fn search_file(&mut self, open_path: &Path, display_path: &Path) {
        let effective_open = if self.deny.is_empty() {
            open_path.to_path_buf()
        } else {
            // Re-resolve right before opening so a component swapped for a symlink since the
            // walk cannot reach a denied file.
            let Ok(canon) = fs::canonicalize(open_path) else {
                return;
            };
            if is_denied(self.deny, self.ws_canon, &canon, false) {
                return;
            }
            canon
        };
        // Single open + handle-bound metadata & bounded read eliminates size/symlink TOCTOU.
        let Ok(file) = fs::File::open(&effective_open) else {
            return;
        };
        let Ok(meta) = file.metadata() else { return };
        if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
            return;
        }
        let mut bytes = std::mem::take(&mut self.buf);
        bytes.clear();
        if file
            .take(MAX_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .is_ok()
            && (bytes.len() as u64) <= MAX_FILE_BYTES
            && !bytes[..bytes.len().min(4096)].contains(&0)
            && let Ok(text) = std::str::from_utf8(&bytes)
        {
            self.files_scanned += 1;
            let first = self.candidates.len();
            // With `\r` in the file, `str::lines` strips `\r\n` while a multi-line `$` would not
            // match before the `\r`, and treating a bare `\r` as a terminator would be wrong too.
            match self.buffer_re {
                Some(buffer_re) if memchr::memchr(b'\r', &bytes).is_none() => {
                    self.search_buffer(buffer_re, text);
                }
                _ => self.search_lines(text),
            }
            if self.candidates.len() > first {
                self.record_hit_file(&effective_open, display_path, text, first);
            }
        }
        self.buf = bytes;
    }

    fn record_hit_file(&mut self, open_path: &Path, display_path: &Path, text: &str, first: usize) {
        let mut context = BTreeMap::new();
        if self.context > 0 {
            let lines: Vec<&str> = text.lines().collect();
            for c in &self.candidates[first..] {
                let lo = c.line_no.saturating_sub(self.context).max(1);
                let hi = (c.line_no + self.context).min(lines.len());
                for ln in lo..=hi {
                    context
                        .entry(ln)
                        .or_insert_with(|| ClippedLine::from_raw(lines[ln - 1]));
                }
            }
        }
        self.files.push(HitFile {
            rel: self.rel_path(display_path),
            path: open_path.to_path_buf(),
            hash: *blake3::hash(text.as_bytes()).as_bytes(),
            context_lines: self.context,
            context,
        });
    }

    fn search_lines(&mut self, text: &str) {
        for (idx, line) in text.lines().enumerate() {
            if self.re.is_match(line) && !self.push_match(idx + 1, line) {
                break;
            }
        }
    }

    /// Finds candidates with one regex pass over the whole file (literal/SIMD prefilters apply),
    /// then confirms each candidate line on its own, which reproduces a per-line search: a match
    /// spanning a newline only counts if its line matches by itself. `text` holds no `\r`.
    fn search_buffer(&mut self, buffer_re: &Regex, text: &str) {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut line_no = 1usize;
        let mut counted_to = 0usize;
        while pos <= text.len() {
            let Some(m) = buffer_re.find_at(text, pos) else {
                break;
            };
            let start = m.start();
            // `str::lines` yields no empty line after a trailing newline (or for an empty file).
            if start == text.len() && (text.is_empty() || text.ends_with('\n')) {
                break;
            }
            let line_start = memchr::memrchr(b'\n', &bytes[..start]).map_or(0, |i| i + 1);
            let line_end = memchr::memchr(b'\n', &bytes[start..]).map_or(text.len(), |i| start + i);
            line_no += memchr::memchr_iter(b'\n', &bytes[counted_to..line_start]).count();
            counted_to = line_start;
            let line = &text[line_start..line_end];
            if (m.end() <= line_end || self.re.is_match(line)) && !self.push_match(line_no, line) {
                break;
            }
            pos = line_end + 1;
        }
    }

    /// Records one matching line; returns `false` once `cap` is exceeded.
    fn push_match(&mut self, line_no: usize, line: &str) -> bool {
        if self.candidates.len() >= self.cap {
            self.truncated = true;
            return false;
        }
        self.candidates.push(Candidate {
            file: self.files.len(),
            line_no,
            line: ClippedLine::from_raw(line),
            is_def: is_definition(line),
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The original engine: `str::lines` plus a plain (non-multi-line) regex per line.
    fn reference_search(pattern: &str, bytes: &[u8]) -> Vec<String> {
        let re = RegexBuilder::new(pattern).build().expect("regex");
        let Ok(text) = std::str::from_utf8(bytes) else {
            return Vec::new();
        };
        if bytes[..bytes.len().min(4096)].contains(&0) {
            return Vec::new();
        }
        text.lines()
            .enumerate()
            .filter(|(_, line)| re.is_match(line))
            .map(|(idx, line)| format!("f.txt:{}: {line}", idx + 1))
            .collect()
    }

    #[test]
    fn whole_buffer_search_matches_original_per_line_search() {
        let texts: &[&[u8]] = &[
            b"fn alpha() {}\nfn beta() {}\n",
            b"tail\nfoo\n",
            b"foo\rbar\n",
            b"foo\r",
            b"foo\r\nbar\r\n",
            b"a\nb\n\nfoo  \r\nbar\r\nfoo",
            b"x\nfoo\nlast foo",
            b"",
            b"\n\n",
            b"x\n  foo\nfoo\r",
            "\u{3b1}\u{3b2}\u{3b3} foo\nend".as_bytes(),
            b"foo\xff\nfoo\n",
        ];
        let patterns = [
            "fn \\w+",
            "^foo$",
            "(?-m:^foo$)",
            "(?m:^foo$)",
            "(?s:foo.bar)",
            "(?R)foo$",
            "\\Afoo",
            "foo\\z",
            "^foo",
            "foo$",
            "^$",
            "x*",
            "\\s+foo",
            "a\\nb",
            "a\\s*b|b",
            "[^a]$",
            "o\\r",
            "\\r$",
            "\\bfoo\\b",
            "(?i)FOO",
            "\u{3b3} foo",
        ];
        let ws = std::env::temp_dir().join(format!("carnot-grep-eq-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&ws).expect("mkdir");
        let ws = fs::canonicalize(&ws).expect("canon");
        let file = ws.join("f.txt");
        let deny = WorkspaceDenyPolicy::default();
        for pattern in patterns {
            let re = RegexBuilder::new(pattern).build().expect("regex");
            let buffer_re = whole_buffer_regex(pattern, false);
            for &text in texts {
                fs::write(&file, text).expect("write");
                let mut state = SearchState {
                    ws_canon: &ws,
                    search_root_canon: &ws,
                    deny: &deny,
                    re: &re,
                    buffer_re: buffer_re.as_ref(),
                    buf: Vec::new(),
                    ext_filter: None,
                    glob_filter: None,
                    cap: 1000,
                    context: 0,
                    visited_files: 0,
                    files_scanned: 0,
                    candidates: Vec::new(),
                    files: Vec::new(),
                    truncated: false,
                };
                state.search_file(&file, &file);
                let found: Vec<String> = state
                    .candidates
                    .iter()
                    .map(|c| format!("{}:{}: {}", state.files[c.file].rel, c.line_no, c.line.text))
                    .collect();
                assert_eq!(
                    found,
                    reference_search(pattern, text),
                    "pattern {pattern:?} on {:?}",
                    String::from_utf8_lossy(text)
                );
            }
        }
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn whole_buffer_regex_only_for_line_local_patterns() {
        for pattern in ["foo$", "^fn \\w+", "(?s:a.b)", "(?i)foo", "(?:a|b)\\b"] {
            assert!(whole_buffer_regex(pattern, false).is_some(), "{pattern}");
        }
        for pattern in ["(?-m:^foo$)", "(?-m)foo$", "\\Afoo", "foo\\z"] {
            assert!(whole_buffer_regex(pattern, false).is_none(), "{pattern}");
        }
    }

    #[tokio::test]
    async fn grep_finds_matches_and_skips_git_dir() {
        let dir = std::env::temp_dir().join(format!("carnot-grep-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("src")).expect("mkdir");
        fs::create_dir_all(dir.join(".git")).expect("mkdir git");
        fs::write(dir.join("src/main.rs"), "fn alpha() {}\nfn beta() {}\n").expect("w");
        fs::write(dir.join(".git/HEAD"), "fn alpha() {}\n").expect("w2");

        let grep = GrepTool::new(dir.clone(), Vec::new());
        let out = grep
            .execute(
                json!({"pattern": "fn alpha", "ext": "rs"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert!(!out.is_error, "grep error: {}", out.text_only());
        let txt = out.text_only();
        assert!(
            txt.contains("src/main.rs:\n  L1: fn alpha() {}"),
            "got: {txt}"
        );
        assert!(!txt.contains(".git/HEAD"), "got: {txt}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_honors_gitignore_wildcards_dir_rules_negation_and_nested_files() {
        let dir = std::env::temp_dir().join(format!("carnot-grep-gi-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("src")).expect("mkdir");
        fs::create_dir_all(dir.join("generated/sub")).expect("mkdir gen");
        fs::create_dir_all(dir.join("logs")).expect("mkdir logs");
        fs::write(
            dir.join(".gitignore"),
            "*.log\n!important.log\ngenerated/\n",
        )
        .expect("gi");
        fs::write(dir.join("logs/.gitignore"), "local_ignored.txt\n").expect("nested gi");
        fs::write(dir.join("src/app.rs"), "NEEDLE_TOKEN in src\n").expect("src");
        fs::write(dir.join("debug.log"), "NEEDLE_TOKEN in ignored log\n").expect("log");
        fs::write(dir.join("important.log"), "NEEDLE_TOKEN in kept log\n").expect("kept");
        fs::write(dir.join("generated/sub/a.rs"), "NEEDLE_TOKEN in gen\n").expect("gen");
        fs::write(
            dir.join("logs/local_ignored.txt"),
            "NEEDLE_TOKEN in nested\n",
        )
        .expect("nested");

        let grep = GrepTool::new(dir.clone(), Vec::new());
        let out = grep
            .execute(json!({"pattern": "NEEDLE_TOKEN"}), CancellationToken::new())
            .await
            .expect("exec");
        assert!(!out.is_error, "grep error: {}", out.text_only());
        let txt = out.text_only();
        assert!(txt.contains("src/app.rs:\n  L1:"), "got: {txt}");
        assert!(
            txt.contains("important.log:\n  L1:"),
            "negated rule must match: {txt}"
        );
        assert!(
            !txt.contains("debug.log"),
            "ignored *.log must be skipped: {txt}"
        );
        assert!(
            !txt.contains("generated/"),
            "ignored dir must be skipped: {txt}"
        );
        assert!(
            !txt.contains("local_ignored.txt"),
            "nested .gitignore must apply: {txt}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_honors_git_info_exclude() {
        let dir =
            std::env::temp_dir().join(format!("carnot-grep-exclude-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join(".git/info")).expect("mkdir git info");
        fs::write(dir.join(".git/info/exclude"), "secret_notes.txt\n").expect("exclude");
        fs::write(dir.join("secret_notes.txt"), "EXCLUDE_NEEDLE\n").expect("secret");
        fs::write(dir.join("public.txt"), "EXCLUDE_NEEDLE\n").expect("public");

        let grep = GrepTool::new(dir.clone(), Vec::new());
        let out = grep
            .execute(
                json!({"pattern": "EXCLUDE_NEEDLE"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert!(!out.is_error, "grep error: {}", out.text_only());
        let txt = out.text_only();
        assert!(txt.contains("public.txt:\n  L1:"), "got: {txt}");
        assert!(
            !txt.contains("secret_notes.txt"),
            ".git/info/exclude must be honored: {txt}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_streams_and_stops_early_when_limit_reached() {
        let dir = std::env::temp_dir().join(format!("carnot-grep-early-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        for i in 0..30 {
            fs::write(dir.join(format!("f_{i:02}.txt")), "HIT_LINE\n").expect("w");
        }
        let grep = GrepTool::new(dir.clone(), Vec::new());
        let out = grep
            .execute(
                json!({"pattern": "HIT_LINE", "limit": 3}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert_eq!(out.details["matches"], 3, "exact limit");
        assert_eq!(out.details["truncated"], true, "truncated flag");
        assert_eq!(
            out.details["files_scanned"], 13,
            "early stop right after confirming the (4 * limit + 1)-th candidate"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_supports_glob_paths_braces_and_empty_strict_default() {
        let dir = std::env::temp_dir().join(format!("carnot-grep-glob-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("crates/a/tests")).expect("mkdir");
        fs::create_dir_all(dir.join("crates/a/src")).expect("mkdir");
        fs::write(dir.join("crates/a/tests/unit.rs"), "needle_hit\n").expect("w");
        fs::write(dir.join("crates/a/src/lib.rs"), "needle_hit\n").expect("w");
        fs::write(dir.join("crates/a/Cargo.toml"), "needle_hit\n").expect("w");
        fs::write(dir.join("README.md"), "needle_hit\n").expect("w");

        let grep = GrepTool::new(dir.clone(), Vec::new());

        // Path glob: **/tests/*.rs
        let out_tests = grep
            .execute(
                json!({"pattern": "needle_hit", "glob": "**/tests/*.rs"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let txt_tests = out_tests.text_only();
        assert!(
            txt_tests.contains("crates/a/tests/unit.rs"),
            "got: {txt_tests}"
        );
        assert!(!txt_tests.contains("src/lib.rs"), "got: {txt_tests}");
        assert!(!txt_tests.contains("Cargo.toml"), "got: {txt_tests}");

        // Brace glob: *.{rs,toml}
        let out_braces = grep
            .execute(
                json!({"pattern": "needle_hit", "glob": "*.{rs,toml}"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let txt_braces = out_braces.text_only();
        assert!(
            txt_braces.contains("unit.rs") && txt_braces.contains("Cargo.toml"),
            "got: {txt_braces}"
        );
        assert!(!txt_braces.contains("README.md"), "got: {txt_braces}");

        // Empty strict-schema default: glob: "" -> ignored cleanly
        let out_empty = grep
            .execute(
                json!({"pattern": "needle_hit", "glob": ""}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert!(
            out_empty.text_only().contains("README.md"),
            "got: {}",
            out_empty.text_only()
        );

        // Wildcard inside brace alternation: {*.rs,*.md}
        let out_wild_braces = grep
            .execute(
                json!({"pattern": "needle_hit", "glob": "{*.rs,*.md}"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let txt_wb = out_wild_braces.text_only();
        assert!(
            txt_wb.contains("unit.rs") && txt_wb.contains("README.md"),
            "got: {txt_wb}"
        );
        assert!(!txt_wb.contains("Cargo.toml"), "got: {txt_wb}");

        // Negated character class `[!u]*.rs` matches `lib.rs` but excludes `unit.rs`
        let out_neg = grep
            .execute(
                json!({"pattern": "needle_hit", "glob": "[!u]*.rs"}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let txt_neg = out_neg.text_only();
        assert!(txt_neg.contains("src/lib.rs"), "got: {txt_neg}");
        assert!(!txt_neg.contains("unit.rs"), "got: {txt_neg}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_ignores_parent_gitignore_above_workspace_and_exact_limit_not_truncated() {
        let outer =
            std::env::temp_dir().join(format!("carnot-grep-outer-{}", uuid::Uuid::new_v4()));
        let ws = outer.join("workspace");
        fs::create_dir_all(ws.join("src")).expect("mkdir");
        // Hostile parent .gitignore above workspace root MUST NOT hide workspace files!
        fs::write(outer.join(".gitignore"), "*\n").expect("write outer gitignore");
        fs::write(ws.join("src/a.rs"), "needle_one\nneedle_two\n").expect("write a.rs");

        let grep = GrepTool::new(ws.clone(), Vec::new());
        let out = grep
            .execute(
                json!({"pattern": "needle_", "limit": 2}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert!(
            out.text_only().contains("needle_one") && out.text_only().contains("needle_two"),
            "parent .gitignore above workspace must not mask workspace files: {}",
            out.text_only()
        );
        assert_eq!(
            out.details["truncated"], false,
            "exactly `limit` matches must not report truncated"
        );
        assert!(
            !out.text_only().contains("truncated"),
            "unexpected truncated footer: {}",
            out.text_only()
        );

        let _ = fs::remove_dir_all(&outer);
    }

    #[tokio::test]
    async fn grep_clips_oversized_lines_at_collection_time_and_skips_seeding_them() {
        let dir = std::env::temp_dir().join(format!("carnot-grep-clip-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let huge_ctx = format!("// {}", "c".repeat(20_000));
        let huge_match = format!("fn needle_big() {{ /* {} */ }}", "x".repeat(20_000));
        fs::write(dir.join("min.rs"), format!("{huge_ctx}\n{huge_match}\n")).expect("write");

        let tracker = Arc::new(Mutex::new(ReadTracker::new()));
        let grep = GrepTool::new(dir.clone(), Vec::new()).with_read_tracker(Arc::clone(&tracker));
        let out = grep
            .execute(
                json!({"pattern": "needle_big", "context": 1}),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let txt = out.text_only();
        assert!(txt.contains("needle_big"), "got: {txt}");
        assert!(txt.len() < 1_024, "output must stay clipped: {}", txt.len());

        let path = fs::canonicalize(dir.join("min.rs")).expect("canon");
        let bytes = fs::read(&path).expect("read");
        let hash = *blake3::hash(&bytes).as_bytes();
        let guard = tracker.lock().expect("lock");
        assert!(
            !guard.is_range_viewed(&path, &hash, 2, 2),
            "clipped match line must not be seeded into ReadTracker"
        );
        assert!(
            !guard.is_range_viewed(&path, &hash, 1, 1),
            "clipped context line must not be seeded into ReadTracker"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
