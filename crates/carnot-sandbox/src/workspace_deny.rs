//! Opt-in workspace per-file deny policy shared across `carnot-sandbox` (Seatbelt & `bwrap`)
//! and in-process `carnot-tools` (`Read`, `Edit`, `Write`, `Grep`).
//!
//! Semantics mirror `.gitignore` precedence (last matching rule wins):
//! - Patterns without `/` (e.g. `.env`, `.env.*`, `*.pem`) match at workspace root and any nested subdir.
//! - Patterns with `/` (e.g. `secrets/**`, `config/prod.env`) match workspace-relative paths.
//! - Patterns ending in `/` (e.g. `secrets/`) match directories and all descendants.
//! - Patterns prefixed with `!` (e.g. `!.env.example`) re-allow previously matched paths.
//! - On case-insensitive filesystems (macOS, Windows), matching is ASCII case-insensitive.

use globset::{GlobBuilder, GlobMatcher};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

/// Convenience opt-in preset blocking `.env` and `.env.*` secrets while keeping common templates readable.
pub const DEFAULT_DENY_ENV_PATTERNS: &[&str] = &[
    ".env",
    ".env.*",
    "!.env.example",
    "!.env.template",
    "!.env.sample",
    "!.env.dist",
];

const MAX_WALK_ENTRIES: usize = 50_000;
const MAX_DISCOVERED_DENY_TARGETS: usize = 512;
const MAX_CACHED_SCANS: usize = 16;
/// A directory modified this recently may change again within the same mtime tick (2 s on FAT),
/// so a scan that saw one is not reused.
const RACY_MTIME_WINDOW: Duration = Duration::from_secs(2);

/// Result of one workspace walk plus the directory mtimes that prove it is still current.
#[derive(Debug)]
struct TargetScan {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
    /// Every directory whose entries the walk depended on, with its mtime before listing it.
    watched_dirs: Vec<(PathBuf, SystemTime)>,
    reusable: bool,
}

impl TargetScan {
    /// Adding, removing or renaming an entry bumps its parent directory's mtime, so unchanged
    /// mtimes mean the walk would find the same entries.
    fn is_current(&self) -> bool {
        self.reusable
            && self.watched_dirs.iter().all(|(dir, mtime)| {
                fs::symlink_metadata(dir)
                    .and_then(|m| m.modified())
                    .is_ok_and(|m| m == *mtime)
            })
    }
}

type ScanKey = (PathBuf, Vec<String>);

/// Process-wide cache so repeated sandboxed commands skip re-walking an unchanged workspace.
static SCAN_CACHE: LazyLock<Mutex<HashMap<ScanKey, Arc<TargetScan>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Debug, Clone)]
struct CompiledRule {
    raw: String,
    body: String,
    negated: bool,
    dir_only: bool,
    has_slash: bool,
    direct: GlobMatcher,
    descendant: GlobMatcher,
    basename: Option<GlobMatcher>,
}

impl CompiledRule {
    fn compile(raw_pattern: &str) -> Result<Option<Self>, String> {
        let trimmed = raw_pattern.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let (negated, rest) = match trimmed.strip_prefix('!') {
            Some(r) => (true, r.trim()),
            None => (false, trimmed),
        };
        let norm = rest.replace('\\', "/");
        let dir_only = norm.ends_with('/');
        let body = norm
            .trim_start_matches("./")
            .trim_start_matches('/')
            .trim_end_matches('/')
            .to_string();
        if body.is_empty() {
            return Err(format!("empty workspace deny pattern `{raw_pattern}`"));
        }

        let case_insensitive = cfg!(any(target_os = "macos", target_os = "windows"));
        let build = |pat: &str| -> Result<GlobMatcher, String> {
            GlobBuilder::new(pat)
                .literal_separator(true)
                .case_insensitive(case_insensitive)
                .build()
                .map(|g| g.compile_matcher())
                .map_err(|e| format!("invalid glob `{raw_pattern}`: {e}"))
        };

        let has_slash = body.contains('/');
        let (direct, descendant, basename) = if has_slash {
            let d = build(&body)?;
            let desc = build(&format!("{body}/**"))?;
            (d, desc, None)
        } else {
            let base = build(&body)?;
            let d = build(&format!("**/{body}"))?;
            let desc = build(&format!("**/{body}/**"))?;
            (d, desc, Some(base))
        };

        Ok(Some(Self {
            raw: trimmed.to_string(),
            body,
            negated,
            dir_only,
            has_slash,
            direct,
            descendant,
            basename,
        }))
    }

    fn matches(&self, rel_slash: &str, is_dir: bool) -> bool {
        if self.descendant.is_match(rel_slash) {
            return true;
        }
        if self.dir_only && !is_dir {
            return false;
        }
        if self.direct.is_match(rel_slash) {
            return true;
        }
        if let Some(ref base) = self.basename
            && let Some(name) = rel_slash.rsplit('/').next()
            && base.is_match(name)
        {
            return true;
        }
        false
    }
}

/// Compiled workspace-relative deny policy (fail-closed if any configured glob failed to compile).
#[derive(Debug, Clone, Default)]
pub struct WorkspaceDenyPolicy {
    rules: Vec<CompiledRule>,
    compile_error: Option<String>,
}

impl WorkspaceDenyPolicy {
    /// Compiles workspace deny glob patterns, returning `Err` if any pattern is invalid.
    pub fn try_from_patterns<S: AsRef<str>>(patterns: &[S]) -> Result<Self, String> {
        let mut rules = Vec::new();
        for pat in patterns {
            if let Some(rule) = CompiledRule::compile(pat.as_ref())? {
                rules.push(rule);
            }
        }
        Ok(Self {
            rules,
            compile_error: None,
        })
    }

    /// Compiles workspace deny glob patterns; stores any compile error internally so subsequent
    /// checks fail closed instead of silently allowing access.
    pub fn from_patterns_fail_closed<S: AsRef<str>>(patterns: &[S]) -> Self {
        match Self::try_from_patterns(patterns) {
            Ok(p) => p,
            Err(err) => Self {
                rules: Vec::new(),
                compile_error: Some(err),
            },
        }
    }

    /// Returns true if no rules are configured and compilation succeeded.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty() && self.compile_error.is_none()
    }

    /// Returns the stored compilation error, if any.
    pub fn compile_error(&self) -> Option<&str> {
        self.compile_error.as_deref()
    }

    /// Evaluates whether a workspace-relative path (forward-slash separated) is denied.
    pub fn check_rel_str(&self, rel_slash: &str, is_dir: bool) -> Result<bool, String> {
        if let Some(ref err) = self.compile_error {
            return Err(format!(
                "invalid deny_workspace_paths configuration ({err}); failing closed"
            ));
        }
        if self.rules.is_empty() {
            return Ok(false);
        }
        let clean = rel_slash
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_start_matches('/')
            .trim_end_matches('/')
            .to_string();
        if clean.is_empty() || clean == "." {
            return Ok(false);
        }
        let mut denied = false;
        for rule in &self.rules {
            if rule.matches(&clean, is_dir) {
                denied = !rule.negated;
            }
        }
        Ok(denied)
    }

    /// Evaluates whether `candidate` inside `workspace_root` is denied by this policy.
    /// Returns `Ok(false)` for paths outside `workspace_root` (handled by path confinement).
    pub fn check_path(
        &self,
        workspace_root: &Path,
        candidate: &Path,
        is_dir: bool,
    ) -> Result<bool, String> {
        if let Some(ref err) = self.compile_error {
            return Err(format!(
                "invalid deny_workspace_paths configuration ({err}); failing closed"
            ));
        }
        if self.rules.is_empty() {
            return Ok(false);
        }
        let ws_canon =
            fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
        let rel = if let Ok(r) = candidate.strip_prefix(&ws_canon) {
            r
        } else if let Ok(r) = candidate.strip_prefix(workspace_root) {
            r
        } else if !candidate.is_absolute() {
            candidate
        } else {
            return Ok(false);
        };
        let rel_slash = path_to_forward_slash(rel);
        self.check_rel_str(&rel_slash, is_dir)
    }

    /// Returns the raw pattern string of the last positive rule denying `candidate`, if any.
    pub fn matching_deny_pattern(
        &self,
        workspace_root: &Path,
        candidate: &Path,
        is_dir: bool,
    ) -> Result<Option<&str>, String> {
        if let Some(ref err) = self.compile_error {
            return Err(format!(
                "invalid deny_workspace_paths configuration ({err}); failing closed"
            ));
        }
        if self.rules.is_empty() {
            return Ok(None);
        }
        let ws_canon =
            fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
        let rel = if let Ok(r) = candidate.strip_prefix(&ws_canon) {
            r
        } else if let Ok(r) = candidate.strip_prefix(workspace_root) {
            r
        } else if !candidate.is_absolute() {
            candidate
        } else {
            return Ok(None);
        };
        let clean = path_to_forward_slash(rel);
        let clean = clean
            .trim_start_matches("./")
            .trim_start_matches('/')
            .trim_end_matches('/');
        if clean.is_empty() || clean == "." {
            return Ok(None);
        }
        let mut matched: Option<&str> = None;
        for rule in &self.rules {
            if rule.matches(clean, is_dir) {
                matched = if rule.negated {
                    None
                } else {
                    Some(rule.raw.as_str())
                };
            }
        }
        Ok(matched)
    }

    /// Walks `workspace_root` to discover existing denied regular files and directories
    /// for OS-level sandboxes (Seatbelt literals/subpaths and Linux `bwrap` bind masks).
    ///
    /// The walk is reused while no watched directory's mtime has changed.
    pub fn discover_targets(&self, workspace_root: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
        if self.rules.is_empty() || self.compile_error.is_some() {
            return (Vec::new(), Vec::new());
        }
        let ws_canon =
            fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
        let key: ScanKey = (
            ws_canon.clone(),
            self.rules.iter().map(|r| r.raw.clone()).collect(),
        );
        let cached = SCAN_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        if let Some(scan) = cached
            && scan.is_current()
        {
            return (scan.files.clone(), scan.dirs.clone());
        }
        let scan = self.scan_targets(&ws_canon);
        let out = (scan.files.clone(), scan.dirs.clone());
        if scan.reusable {
            let mut cache = SCAN_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
            if cache.len() >= MAX_CACHED_SCANS {
                cache.clear();
            }
            cache.insert(key, Arc::new(scan));
        }
        out
    }

    fn scan_targets(&self, ws_canon: &Path) -> TargetScan {
        let mut denied_files: Vec<PathBuf> = Vec::new();
        let mut denied_dirs: Vec<PathBuf> = Vec::new();
        let scan_start = SystemTime::now();
        let mut watched_dirs: Vec<(PathBuf, SystemTime)> = Vec::new();
        let mut reusable = true;
        let mut watch = |dir: &Path, meta: Option<&fs::Metadata>, reusable: &mut bool| {
            let mtime = match meta {
                Some(m) => m.modified(),
                None => fs::symlink_metadata(dir).and_then(|m| m.modified()),
            };
            match mtime {
                Ok(m) => {
                    if scan_start
                        .duration_since(m)
                        .map_or(true, |age| age < RACY_MTIME_WINDOW)
                    {
                        *reusable = false;
                    }
                    watched_dirs.push((dir.to_path_buf(), m));
                }
                Err(_) => *reusable = false,
            }
        };
        let mut seen_files: HashSet<PathBuf> = HashSet::new();
        let mut seen_dirs: HashSet<PathBuf> = HashSet::new();

        let skip_target = !self
            .rules
            .iter()
            .any(|r| r.body.contains("target") && !r.negated);
        let skip_node_modules = !self
            .rules
            .iter()
            .any(|r| r.body.contains("node_modules") && !r.negated);

        watch(ws_canon, None, &mut reusable);
        let mut stack: Vec<PathBuf> = vec![ws_canon.to_path_buf()];
        let mut visited = 0usize;

        while let Some(dir) = stack.pop() {
            if visited >= MAX_WALK_ENTRIES
                || denied_files.len() + denied_dirs.len() >= MAX_DISCOVERED_DENY_TARGETS
            {
                reusable = false;
                break;
            }
            let Ok(rd) = fs::read_dir(&dir) else {
                reusable = false;
                continue;
            };
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort_unstable();

            for entry in entries {
                if visited >= MAX_WALK_ENTRIES
                    || denied_files.len() + denied_dirs.len() >= MAX_DISCOVERED_DENY_TARGETS
                {
                    reusable = false;
                    break;
                }
                visited += 1;

                let Some(name) = entry.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if matches!(name, ".git" | ".carnot") {
                    continue;
                }
                if (skip_target && name == "target")
                    || (skip_node_modules && name == "node_modules")
                {
                    continue;
                }

                let Ok(meta) = fs::symlink_metadata(&entry) else {
                    reusable = false;
                    continue;
                };
                let ft = meta.file_type();
                let Ok(rel) = entry.strip_prefix(ws_canon) else {
                    continue;
                };
                let rel_slash = path_to_forward_slash(rel);

                if ft.is_dir() {
                    if self.check_rel_str(&rel_slash, true).unwrap_or(false) {
                        if seen_dirs.insert(entry.clone()) {
                            denied_dirs.push(entry);
                        }
                    } else {
                        watch(&entry, Some(&meta), &mut reusable);
                        stack.push(entry);
                    }
                } else if ft.is_file() {
                    if self.check_rel_str(&rel_slash, false).unwrap_or(false)
                        && seen_files.insert(entry.clone())
                    {
                        denied_files.push(entry);
                    }
                } else if ft.is_symlink() {
                    let link_denied = self.check_rel_str(&rel_slash, false).unwrap_or(false);
                    let canon_target = fs::canonicalize(&entry).ok();
                    match canon_target.as_ref().and_then(|t| t.parent()) {
                        // The target may sit in a directory the walk skips; watch it too.
                        Some(parent) if parent.starts_with(ws_canon) => {
                            watch(parent, None, &mut reusable);
                        }
                        Some(_) => {}
                        None => reusable = false,
                    }
                    let target_in_ws_denied = canon_target.as_ref().is_some_and(|t| {
                        t.starts_with(ws_canon)
                            && self.check_path(ws_canon, t, t.is_dir()).unwrap_or(false)
                    });
                    if link_denied && seen_files.insert(entry.clone()) {
                        denied_files.push(entry);
                    }
                    if target_in_ws_denied && let Some(target) = canon_target {
                        if target.is_dir() {
                            if seen_dirs.insert(target.clone()) {
                                denied_dirs.push(target);
                            }
                        } else if seen_files.insert(target.clone()) {
                            denied_files.push(target);
                        }
                    }
                }
            }
        }

        TargetScan {
            files: denied_files,
            dirs: denied_dirs,
            watched_dirs,
            reusable,
        }
    }

    /// Generates Seatbelt `(require-all ...)` predicate clauses scoped to `ws_canon` so even
    /// newly-created files matching deny rules (e.g. `echo x > sub/.env`) are blocked in-kernel.
    ///
    /// Preserves exact ordered negation precedence: if a subsequent `!` negation rule cannot be
    /// safely translated to POSIX ERE, the clause for that positive rule is omitted to avoid
    /// over-denying allowed files (existing targets remain protected via `discover_targets()`).
    pub(crate) fn seatbelt_regex_predicates(&self, ws_canon: &Path) -> Vec<String> {
        if self.rules.is_empty() || self.compile_error.is_some() {
            return Vec::new();
        }
        let ws_str = ws_canon.to_string_lossy();
        if ws_str.contains('"') || ws_str.contains('\n') || ws_str.contains('\r') {
            return Vec::new();
        }
        let ws_escaped = escape_posix_ere(&ws_str, false);
        let ws_prefix = ws_escaped.trim_end_matches('/');

        let mut clauses = Vec::new();
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.negated {
                continue;
            }
            let Some(pos_ere) = rule_to_seatbelt_ere(rule, ws_prefix) else {
                continue;
            };
            let mut neg_eres = Vec::new();
            let mut neg_ok = true;
            for later in &self.rules[idx + 1..] {
                if later.negated {
                    if let Some(ne) = rule_to_seatbelt_ere(later, ws_prefix) {
                        neg_eres.push(ne);
                    } else {
                        neg_ok = false;
                        break;
                    }
                }
            }
            if !neg_ok {
                continue;
            }
            let mut clause =
                format!("(require-all (subpath (param \"WORKSPACE\")) (regex #\"{pos_ere}\")");
            for ne in neg_eres {
                clause.push_str(" (require-not (regex #\"");
                clause.push_str(&ne);
                clause.push_str("\"))");
            }
            clause.push(')');
            clauses.push(clause);
        }
        clauses
    }
}

fn rule_to_seatbelt_ere(rule: &CompiledRule, ws_prefix_ere: &str) -> Option<String> {
    if rule.body.contains('"') || rule.body.contains('\n') || rule.body.contains('\r') {
        return None;
    }
    let body_ere = glob_to_posix_ere(&rule.body, true)?;
    if rule.has_slash {
        Some(format!("^{ws_prefix_ere}/{body_ere}(/|$)"))
    } else {
        Some(format!("^{ws_prefix_ere}/(.*/)?{body_ere}(/|$)"))
    }
}

/// Converts a standard glob (`*`, `?`, `**`) to a POSIX ERE string.
/// Returns `None` on brace alternations or character classes so callers fall back safely.
fn glob_to_posix_ere(glob: &str, ascii_case_insensitive: bool) -> Option<String> {
    let chars: Vec<char> = glob.chars().collect();
    let mut out = String::with_capacity(glob.len() * 2);
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '{' | '}' | '[' | ']' => return None,
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    // `**/` matches zero or more directories; bare `**` matches anything.
                    if i + 2 < chars.len() && chars[i + 2] == '/' {
                        out.push_str("(.*/)?");
                        i += 3;
                    } else {
                        out.push_str(".*");
                        i += 2;
                    }
                } else {
                    out.push_str("[^/]*");
                    i += 1;
                }
            }
            '?' => {
                out.push_str("[^/]");
                i += 1;
            }
            c => {
                push_escaped_ere_char(&mut out, c, ascii_case_insensitive);
                i += 1;
            }
        }
    }
    Some(out)
}

fn escape_posix_ere(raw: &str, ascii_case_insensitive: bool) -> String {
    let mut out = String::with_capacity(raw.len() * 2);
    for c in raw.chars() {
        push_escaped_ere_char(&mut out, c, ascii_case_insensitive);
    }
    out
}

fn push_escaped_ere_char(out: &mut String, c: char, ascii_case_insensitive: bool) {
    if ascii_case_insensitive && c.is_ascii_alphabetic() {
        out.push('[');
        out.push(c.to_ascii_lowercase());
        out.push(c.to_ascii_uppercase());
        out.push(']');
    } else if matches!(
        c,
        '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\'
    ) {
        out.push('\\');
        out.push(c);
    } else {
        out.push(c);
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_to_forward_slash(path: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    for comp in path.components() {
        if let Component::Normal(s) = comp {
            parts.push(s.to_string_lossy().into_owned());
        }
    }
    parts.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_env_preset_blocks_secrets_and_allows_templates() {
        let policy = WorkspaceDenyPolicy::try_from_patterns(DEFAULT_DENY_ENV_PATTERNS)
            .expect("valid default preset");

        for blocked in [
            ".env",
            ".env.local",
            ".env.production",
            ".env.example.local",
            "apps/api/.env",
            "apps/api/.env.staging",
            ".env/nested",
        ] {
            assert!(
                policy.check_rel_str(blocked, false).expect("check"),
                "expected `{blocked}` to be denied"
            );
        }

        for allowed in [
            ".env.example",
            ".env.template",
            ".env.sample",
            ".env.dist",
            "apps/api/.env.example",
            "apps/api/.env.template",
            "src/env.rs",
            "README.md",
        ] {
            assert!(
                !policy.check_rel_str(allowed, false).expect("check"),
                "expected `{allowed}` to be allowed"
            );
        }
    }

    #[test]
    fn directory_and_relative_path_rules_honor_precedence() {
        let policy = WorkspaceDenyPolicy::try_from_patterns(&[
            "secrets/",
            "!secrets/README.md",
            "config/prod.*.json",
        ])
        .expect("valid rules");

        assert!(policy.check_rel_str("secrets", true).expect("dir"));
        assert!(
            policy
                .check_rel_str("secrets/db.key", false)
                .expect("nested")
        );
        assert!(
            !policy
                .check_rel_str("secrets/README.md", false)
                .expect("negated")
        );
        assert!(
            policy
                .check_rel_str("config/prod.us.json", false)
                .expect("prod json")
        );
        assert!(
            !policy
                .check_rel_str("other/config/prod.us.json", false)
                .expect("anchored")
        );
    }

    #[test]
    fn target_scan_is_reused_until_a_directory_changes() {
        let ws = std::env::temp_dir().join(format!("carnot-deny-cache-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(ws.join("sub")).expect("mkdir");
        fs::write(ws.join(".env"), "A=1").expect("env");
        // Age the directories past the racy window so the first scan is cacheable.
        let old = SystemTime::now() - Duration::from_secs(60);
        for dir in [ws.clone(), ws.join("sub")] {
            fs::File::open(&dir)
                .and_then(|f| f.set_modified(old))
                .expect("age dir");
        }
        let policy = WorkspaceDenyPolicy::try_from_patterns(DEFAULT_DENY_ENV_PATTERNS).expect("p");
        let ws_canon = fs::canonicalize(&ws).expect("canon");

        let (files, _) = policy.discover_targets(&ws);
        assert_eq!(files, vec![ws_canon.join(".env")], "first scan");
        let key: ScanKey = (
            ws_canon.clone(),
            policy.rules.iter().map(|r| r.raw.clone()).collect(),
        );
        let cached = SCAN_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
            .expect("scan cached");
        assert!(cached.is_current(), "unchanged workspace reuses the scan");

        // A secret created later bumps its directory's mtime and forces a rescan.
        fs::write(ws.join("sub/.env.local"), "B=2").expect("new env");
        assert!(!cached.is_current(), "new file invalidates the scan");
        let (mut files, _) = policy.discover_targets(&ws);
        files.sort();
        assert_eq!(
            files,
            vec![ws_canon.join(".env"), ws_canon.join("sub/.env.local")],
            "rescan finds the new secret"
        );
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn invalid_glob_fails_closed() {
        let policy = WorkspaceDenyPolicy::from_patterns_fail_closed(&["[unclosed"]);
        assert!(policy.compile_error().is_some());
        assert!(
            policy.check_rel_str("src/main.rs", false).is_err(),
            "invalid glob must fail closed"
        );
    }

    #[test]
    fn seatbelt_regex_predicates_compile_for_env_preset() {
        let policy = WorkspaceDenyPolicy::try_from_patterns(DEFAULT_DENY_ENV_PATTERNS)
            .expect("valid preset");
        let preds = policy.seatbelt_regex_predicates(Path::new("/tmp/my.ws"));
        assert_eq!(preds.len(), 2, "expected 2 positive rules: {preds:?}");
        assert!(
            preds[0].contains(r"my\.ws"),
            "ws dots must be regex-escaped for SBPL: {}",
            preds[0]
        );
        assert!(
            preds[1].contains("require-not"),
            "negations must be attached as require-not: {}",
            preds[1]
        );
    }
}
