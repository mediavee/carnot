//! Execution-verified Turn-1 repo micro-skills + `AGENTS.md`/`CLAUDE.md`/`.carnot/skills/*.md` loader.
//!
//! Security & performance invariants:
//!   - Runs off the async runtime in `tokio::task::spawn_blocking`
//!   - Checks toolchain availability on `PATH` (ZERO untrusted repo binary execution!)
//!   - Uses `host_safe_git_command` (`-c core.fsmonitor=false -c core.hooksPath=/dev/null`)
//!   - Loads project instructions (`AGENTS.md`, `CLAUDE.md`, `.carnot/skills/*.md`) into Turn-1
//!     user context ONLY (capped at 8 KiB) — NEVER inside the static cached system prompt!

use crate::{BoxFuture, Module};
use carnot_core::{CarnotConfig, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_INSTRUCTIONS_BYTES: usize = 8 * 1024;
const OVERVIEW_MAX_FILES: usize = 60;
const OVERVIEW_MAX_PER_TOP_DIR: usize = 100;
const OVERVIEW_MAX_VISITED: usize = 600;
const OVERVIEW_MAX_DIRS: usize = 256;
const OVERVIEW_MAX_ROOT_ENTRIES: usize = 2_000;
const OVERVIEW_SKIP_DIRS: &[&str] = &[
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

#[derive(Debug, Default)]
pub struct ExecMicroSkillsModule;

impl ExecMicroSkillsModule {
    pub fn new() -> Self {
        Self
    }
}

fn path_search_dirs() -> Vec<PathBuf> {
    std::env::var_os("PATH").map_or_else(Vec::new, |v| std::env::split_paths(&v).collect())
}

fn has_binary_on_path(path_dirs: &[PathBuf], bin: &str) -> bool {
    path_dirs.iter().any(|dir| dir.join(bin).is_file())
}

fn read_confined_markdown(root: &Path, path: &Path) -> Option<String> {
    // Reject symlinks escaping workspace root (e.g. `.carnot/skills/a.md -> ~/.aws/credentials`).
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() {
        return None;
    }
    let resolved =
        carnot_tools::files::resolve_confined_path(root, &[], &path.to_string_lossy()).ok()?;
    if !resolved.is_file() {
        return None;
    }
    fs::read_to_string(resolved).ok()
}

fn load_global_instructions(max_bytes: usize) -> Option<String> {
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".carnot").join("AGENTS.md");
    let meta = fs::symlink_metadata(&p).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&p).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let slice = carnot_core::clip_utf8(trimmed, max_bytes);
    let suffix = if slice.len() < trimmed.len() {
        "\n[... truncated at global 2 KiB budget ...]"
    } else {
        ""
    };
    Some(format!(
        "[global-instructions:~/.carnot/AGENTS.md]\n{slice}{suffix}"
    ))
}

fn load_repo_instructions(root: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut budget = MAX_INSTRUCTIONS_BYTES;

    // Optional user-global instructions (~/.carnot/AGENTS.md), capped at 2 KiB so workspace
    // instructions always retain at least 6 KiB of the Turn-1 budget (0 static prefix cost).
    if let Some(global) = load_global_instructions(2048) {
        budget = budget.saturating_sub(global.len().min(2048));
        parts.push(global);
    }

    for fname in ["AGENTS.md", "CLAUDE.md"] {
        if budget == 0 {
            break;
        }
        let p = root.join(fname);
        if let Some(txt) = read_confined_markdown(root, &p) {
            let trimmed = txt.trim();
            if !trimmed.is_empty() {
                let slice = carnot_core::clip_utf8(trimmed, budget);
                let suffix = if slice.len() < trimmed.len() {
                    "\n[... truncated at 8 KiB budget ...]"
                } else {
                    ""
                };
                parts.push(format!("[project-instructions:{fname}]\n{slice}{suffix}"));
                budget = budget.saturating_sub(slice.len());
            }
        }
    }

    let skills_dir = root.join(".carnot").join("skills");
    if budget > 0
        && skills_dir.is_dir()
        && !fs::symlink_metadata(&skills_dir).map_or(true, |m| m.file_type().is_symlink())
        && let Ok(rd) = fs::read_dir(&skills_dir)
    {
        let mut skill_files: Vec<_> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
            .collect();
        skill_files.sort();
        for sf in skill_files {
            if budget == 0 {
                break;
            }
            if let Some(txt) = read_confined_markdown(root, &sf) {
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    let slice = carnot_core::clip_utf8(trimmed, budget);
                    let name = sf
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("skill.md");
                    parts.push(format!("[carnot-skill:{name}]\n{slice}"));
                    budget = budget.saturating_sub(slice.len());
                }
            }
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

/// `name` and `description` of an Agent Skills `SKILL.md`: its frontmatter, with the first line
/// of prose standing in for a missing description.
fn parse_skill_frontmatter(raw: &str) -> (Option<String>, Option<String>) {
    let (name, desc) = carnot_core::parse_frontmatter(raw);
    let desc = desc.or_else(|| {
        raw.lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with("---") && !l.starts_with('#'))
            .map(|l| carnot_core::clip_utf8(l, 160).to_string())
    });
    (name, desc)
}

/// Discovers Agent Skills (`<skill>/SKILL.md`) under workspace directories
/// (`.agents/skills`, `.claude/skills`), user-global `~/.carnot/skills`, and any explicit
/// `--skills-dir` directories.
/// Returns `(name, display_path, description)` tuples in deterministic sorted order.
pub fn discover_agent_skills(root: &Path, extra_dirs: &[PathBuf]) -> Vec<(String, String, String)> {
    let mut search_roots: Vec<(PathBuf, bool)> = vec![
        (root.join(".agents").join("skills"), false),
        (root.join(".claude").join("skills"), false),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        search_roots.push((PathBuf::from(home).join(".carnot").join("skills"), true));
    }
    for d in extra_dirs {
        search_roots.push((d.clone(), true));
    }

    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut found: Vec<(String, String, String)> = Vec::new();

    for (dir, is_explicit) in search_roots {
        if !dir.is_dir() {
            continue;
        }
        if !is_explicit && fs::symlink_metadata(&dir).map_or(true, |m| m.file_type().is_symlink()) {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        subdirs.sort();
        for sub in subdirs {
            let skill_md = sub.join("SKILL.md");
            if !skill_md.is_file() {
                continue;
            }
            let canon = fs::canonicalize(&skill_md).unwrap_or_else(|_| skill_md.clone());
            if !seen_paths.insert(canon) {
                continue;
            }
            let content = if is_explicit {
                fs::read_to_string(&skill_md).ok()
            } else {
                read_confined_markdown(root, &skill_md)
            };
            let Some(raw) = content else {
                continue;
            };
            let (fm_name, fm_desc) = parse_skill_frontmatter(&raw);
            let fallback_name = sub
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("skill")
                .to_string();
            let name = fm_name.unwrap_or(fallback_name);
            let desc = fm_desc.unwrap_or_else(|| "Workspace skill instructions".to_string());
            let disp_path = skill_md
                .strip_prefix(root)
                .unwrap_or(&skill_md)
                .display()
                .to_string();
            found.push((
                name,
                disp_path,
                carnot_core::clip_utf8(&desc, 180).to_string(),
            ));
            if found.len() >= 32 {
                break;
            }
        }
    }
    found
}

/// Emits a compact progressive-disclosure index into Turn-1 user context ONLY (zero static prefix drift).
fn load_agent_skills(root: &Path, extra_dirs: &[PathBuf]) -> Option<String> {
    let found = discover_agent_skills(root, extra_dirs);
    if found.is_empty() {
        None
    } else {
        let entries: Vec<String> = found
            .into_iter()
            .map(|(name, disp_path, desc)| format!("- {name} ({disp_path}): {desc}"))
            .collect();
        Some(format!(
            "[agent-skills]\nRead a skill's SKILL.md with `Read` when relevant; resolve relative paths inside a skill against that skill's directory:\n{}",
            entries.join("\n")
        ))
    }
}

/// Pure-Rust bounded project file overview (0 subprocesses, < 1 ms even on huge monorepos,
/// injected ONLY into Turn-1 user context so the static cached prefix stays 100% invariant!).
fn build_project_overview(root: &Path) -> (Option<String>, bool) {
    let Ok(rd) = fs::read_dir(root) else {
        return (None, false);
    };
    let mut root_files: Vec<String> = Vec::new();
    let mut top_dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut has_py_file = false;
    let mut root_truncated = false;
    for (idx, entry) in rd.flatten().enumerate() {
        if idx >= OVERVIEW_MAX_ROOT_ENTRIES {
            root_truncated = true;
            break;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if ft.is_dir() {
            if !OVERVIEW_SKIP_DIRS.contains(&name.as_str()) {
                top_dirs.push((name, path));
            }
        } else if ft.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("py") {
                has_py_file = true;
            }
            root_files.push(name);
        }
    }
    root_files.sort();
    top_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut files: Vec<String> = root_files.clone();
    let mut top_counts: BTreeMap<String, (usize, bool)> = BTreeMap::new();
    for rf in &root_files {
        top_counts.insert(rf.clone(), (1, false));
    }
    let mut total_visited = root_files.len();
    let mut dirs_visited = 0usize;
    let mut detailed = !root_truncated && files.len() <= OVERVIEW_MAX_FILES;

    for (top_name, top_path) in &top_dirs {
        let mut dir_count = 0usize;
        let mut dir_truncated = false;
        let per_dir_cap =
            OVERVIEW_MAX_PER_TOP_DIR.min(OVERVIEW_MAX_VISITED.saturating_sub(total_visited));
        if per_dir_cap == 0 || dirs_visited >= OVERVIEW_MAX_DIRS {
            top_counts.insert(format!("{top_name}/"), (0, true));
            detailed = false;
            continue;
        }
        walk_top_dir(
            root,
            top_path,
            per_dir_cap,
            &mut dirs_visited,
            &mut dir_count,
            &mut dir_truncated,
            &mut has_py_file,
            &mut detailed,
            &mut files,
        );
        total_visited = total_visited.saturating_add(dir_count);
        if dir_count > 0 || dir_truncated {
            top_counts.insert(format!("{top_name}/"), (dir_count, dir_truncated));
        }
    }

    if top_counts.is_empty() {
        return (None, false);
    }

    let rendered = if detailed && files.len() <= OVERVIEW_MAX_FILES {
        files.sort();
        let mut plain_root: Vec<&str> = Vec::new();
        let mut by_dir: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for f in &files {
            match f.rsplit_once('/') {
                Some((dir, name)) => by_dir.entry(dir).or_default().push(name),
                None => plain_root.push(f.as_str()),
            }
        }
        let mut lines: Vec<String> = plain_root.into_iter().map(str::to_owned).collect();
        for (dir, names) in by_dir {
            lines.push(format!("{dir}/: {}", names.join(", ")));
        }
        lines.join("\n")
    } else {
        top_counts
            .into_iter()
            .map(|(k, (n, trunc))| {
                if k.ends_with('/') {
                    let more = if trunc { "+" } else { "" };
                    format!("{k} ({n}{more} files)")
                } else {
                    k
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    (Some(rendered), has_py_file)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive walker updates counters in place without extra heap state"
)]
fn walk_top_dir(
    root: &Path,
    dir: &Path,
    cap: usize,
    dirs_visited: &mut usize,
    count: &mut usize,
    truncated: &mut bool,
    has_py_file: &mut bool,
    detailed: &mut bool,
    files: &mut Vec<String>,
) {
    if *dirs_visited >= OVERVIEW_MAX_DIRS {
        *truncated = true;
        *detailed = false;
        return;
    }
    *dirs_visited += 1;
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if OVERVIEW_SKIP_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            if *count >= cap || *dirs_visited >= OVERVIEW_MAX_DIRS {
                *truncated = true;
                *detailed = false;
                break;
            }
            walk_top_dir(
                root,
                &path,
                cap,
                dirs_visited,
                count,
                truncated,
                has_py_file,
                detailed,
                files,
            );
            if *truncated {
                break;
            }
        } else if ft.is_file() {
            if *count >= cap {
                *truncated = true;
                *detailed = false;
                break;
            }
            *count += 1;
            if !*has_py_file && path.extension().and_then(|e| e.to_str()) == Some("py") {
                *has_py_file = true;
            }
            if *detailed {
                if files.len() >= OVERVIEW_MAX_FILES {
                    *detailed = false;
                    files.clear();
                } else if let Ok(rel) = path.strip_prefix(root) {
                    files.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
}

fn parse_git_head(head_path: &Path) -> Option<String> {
    let raw = fs::read_to_string(head_path).ok()?;
    let trimmed = raw.trim();
    if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
        if !branch.is_empty() {
            return Some(branch.to_string());
        }
    } else if !trimmed.is_empty() {
        return Some(trimmed.chars().take(12).collect());
    }
    None
}

/// Zero-subprocess git branch probe: walks ancestors for `.git` (supporting normal repos,
/// nested subdirectories, and worktree/submodule `.git` files with `gitdir: ...`).
fn fast_git_branch(root: &Path) -> Option<String> {
    let mut cur = Some(root);
    while let Some(dir) = cur {
        let dot_git = dir.join(".git");
        if let Ok(meta) = fs::metadata(&dot_git) {
            if meta.is_dir() {
                return parse_git_head(&dot_git.join("HEAD"));
            }
            if meta.is_file() {
                let raw = fs::read_to_string(&dot_git).ok()?;
                let gitdir_str = raw.trim().strip_prefix("gitdir:")?.trim();
                if gitdir_str.is_empty() {
                    return None;
                }
                let gitdir = Path::new(gitdir_str);
                let resolved = if gitdir.is_absolute() {
                    gitdir.to_path_buf()
                } else {
                    dir.join(gitdir)
                };
                return parse_git_head(&resolved.join("HEAD"));
            }
        }
        cur = dir.parent();
    }
    None
}

fn collect_workspace_facts(
    root: &Path,
    extra_skills_dirs: &[PathBuf],
    load_context_files: bool,
    load_skills: bool,
) -> String {
    // Worktree-invariant content first and `cwd`/`git_branch` last, so worktrees of one repo
    // produce identical turn-1 text up to the final lines.
    let mut facts: Vec<String> = Vec::new();

    let userland = if cfg!(target_os = "macos") {
        "macOS (BSD userland: `sed -i ''`, no GNU-only flags)"
    } else if cfg!(target_os = "windows") {
        "Windows"
    } else if cfg!(target_os = "linux") {
        "Linux (GNU userland)"
    } else {
        std::env::consts::OS
    };
    facts.push(format!("platform: {userland}"));

    let (overview, has_py_file) = build_project_overview(root);
    let path_dirs = path_search_dirs();

    if root.join("Cargo.toml").exists() && has_binary_on_path(&path_dirs, "cargo") {
        facts.push("toolchain: rust/cargo (`cargo check`, `cargo test`)".into());
    }
    if root.join("package.json").exists() {
        if root.join("bun.lock").exists() && has_binary_on_path(&path_dirs, "bun") {
            facts.push("toolchain: bun (`bun test`)".into());
        } else if root.join("pnpm-lock.yaml").exists() && has_binary_on_path(&path_dirs, "pnpm") {
            facts.push("toolchain: pnpm (`pnpm test`)".into());
        } else if has_binary_on_path(&path_dirs, "node") {
            facts.push("toolchain: node (`node --test`, `npm test`)".into());
        }
    }
    if (has_py_file
        || root.join("pyproject.toml").exists()
        || root.join("pytest.ini").exists()
        || root.join("setup.py").exists()
        || root.join("requirements.txt").exists())
        && has_binary_on_path(&path_dirs, "python3")
    {
        let cmd = if has_binary_on_path(&path_dirs, "pytest") {
            "pytest` or `python3 -m unittest"
        } else {
            "python3 -m unittest"
        };
        facts.push(format!("toolchain: python3 (`{cmd}`)"));
    }
    if root.join("go.mod").exists() && has_binary_on_path(&path_dirs, "go") {
        facts.push("toolchain: go (`go test ./...`)".into());
    }

    let mut sections: Vec<String> = Vec::new();
    if load_context_files && let Some(instr) = load_repo_instructions(root) {
        sections.push(instr);
    }
    if load_skills && let Some(skills) = load_agent_skills(root, extra_skills_dirs) {
        sections.push(skills);
    }
    let mut workspace = format!("[workspace-facts]\n{}", facts.join("\n"));
    if let Some(files_map) = overview {
        workspace.push_str("\nfiles:\n");
        workspace.push_str(files_map.trim_end());
    }
    let _ = write!(workspace, "\ncwd: {}", root.display());
    if let Some(branch) = fast_git_branch(root) {
        let _ = write!(workspace, "\ngit_branch: {branch}");
    }
    sections.push(workspace);
    sections.join("\n\n")
}

impl Module for ExecMicroSkillsModule {
    fn name(&self) -> &'static str {
        "exec_microskills"
    }

    fn on_session_start(&self, config: &CarnotConfig) -> BoxFuture<'_, Result<Option<String>>> {
        self.inspect_session_start(config)
    }

    fn inspect_session_start(
        &self,
        config: &CarnotConfig,
    ) -> BoxFuture<'_, Result<Option<String>>> {
        let root = config.workspace_root.clone();
        let extra_skills_dirs = config.skills_dirs.clone();
        let load_context_files = config.load_context_files;
        let load_skills = config.load_skills;
        Box::pin(async move {
            let is_multi_thread = tokio::runtime::Handle::try_current().is_ok_and(|h| {
                matches!(
                    h.runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::MultiThread
                )
            });
            let res = if is_multi_thread {
                tokio::task::spawn_blocking(move || {
                    collect_workspace_facts(
                        &root,
                        &extra_skills_dirs,
                        load_context_files,
                        load_skills,
                    )
                })
                .await
                .unwrap_or_default()
            } else {
                collect_workspace_facts(&root, &extra_skills_dirs, load_context_files, load_skills)
            };

            if res.is_empty() {
                Ok(None)
            } else {
                Ok(Some(res))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_agent_skills_from_workspace_and_explicit_dirs() {
        let dir = std::env::temp_dir().join(format!("carnot-skills-{}", uuid::Uuid::new_v4()));
        let ws_skill = dir.join(".agents/skills/perf-audit");
        fs::create_dir_all(&ws_skill).expect("mkdir");
        fs::write(
            ws_skill.join("SKILL.md"),
            "---\nname: perf-audit\ndescription: Profile web layout shifts and latency.\n---\n# Body\n",
        )
        .expect("write");

        let extra_root =
            std::env::temp_dir().join(format!("carnot-extra-skills-{}", uuid::Uuid::new_v4()));
        let extra_skill = extra_root.join("db-migrate");
        fs::create_dir_all(&extra_skill).expect("mkdir");
        fs::write(
            extra_skill.join("SKILL.md"),
            "---\nname: db-migrate\ndescription: Safe zero-downtime migrations.\n---\n",
        )
        .expect("write");

        let rendered =
            load_agent_skills(&dir, std::slice::from_ref(&extra_root)).expect("skills found");
        assert!(rendered.contains("[agent-skills]"));
        assert!(rendered.contains("perf-audit"));
        assert!(rendered.contains("Profile web layout shifts and latency."));
        assert!(rendered.contains("db-migrate"));
        assert!(rendered.contains("Safe zero-downtime migrations."));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&extra_root);
    }

    #[test]
    fn agent_skill_block_descriptions_stay_on_one_catalogue_line() {
        let root = std::env::temp_dir().join(format!("carnot-folded-{}", uuid::Uuid::new_v4()));
        for (dir, header) in [
            (
                "a",
                "name: folded\ndescription: >-\n  Modernize \"old\"\n  code.".to_string(),
            ),
            (
                "b",
                "name: literal\ndescription: |\n  One.\n  - two".to_string(),
            ),
            (
                "c",
                format!("name: long\ndescription: >-\n  {}", "word\n  ".repeat(60)),
            ),
        ] {
            fs::create_dir_all(root.join(dir)).expect("mkdir");
            fs::write(
                root.join(dir).join("SKILL.md"),
                format!("---\n{header}\n---\n# Body\n"),
            )
            .expect("write");
        }

        let found = discover_agent_skills(Path::new("/nonexistent"), std::slice::from_ref(&root));
        let desc = |name: &str| {
            let skill = found.iter().find(|(n, ..)| n == name);
            skill.map(|(_, _, desc)| desc.as_str()).expect(name)
        };
        assert_eq!(desc("folded"), "Modernize \"old\" code.");
        assert_eq!(desc("literal"), "One. - two");
        assert_eq!(
            desc("long").len(),
            180,
            "the description budget still applies"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn worktree_specific_facts_come_last() {
        let base = std::env::temp_dir().join(format!("carnot-order-{}", uuid::Uuid::new_v4()));
        let facts_for = |name: &str| {
            let root = base.join(name);
            fs::create_dir_all(root.join("src")).expect("mkdir");
            fs::write(root.join("AGENTS.md"), "Run the tests.").expect("agents");
            fs::write(root.join("src/lib.rs"), "").expect("src");
            collect_workspace_facts(&root, &[], true, false)
        };
        let (a, b) = (facts_for("wt-a"), facts_for("wt-b"));
        assert!(a.starts_with("[project-instructions:AGENTS.md]"), "{a}");
        let cwd_at = a.find("\ncwd: ").expect("cwd line");
        assert_eq!(
            a[..cwd_at],
            b[..cwd_at],
            "worktrees share everything before `cwd`"
        );
        assert!(!a[cwd_at + 1..].contains("files:"), "{a}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn fast_git_branch_handles_repo_subdir_worktree_and_nongit() {
        let base = std::env::temp_dir().join(format!("carnot-git-probe-{}", uuid::Uuid::new_v4()));
        let repo = base.join("repo");
        let subdir = repo.join("crates/app");
        fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        fs::create_dir_all(&subdir).expect("mkdir subdir");
        fs::write(repo.join(".git/HEAD"), "ref: refs/heads/main\n").expect("write HEAD");

        assert_eq!(
            fast_git_branch(&repo).as_deref(),
            Some("main"),
            "normal repo root should resolve branch"
        );
        assert_eq!(
            fast_git_branch(&subdir).as_deref(),
            Some("main"),
            "nested subdirectory should resolve parent repo branch"
        );

        let wt_gitdir = base.join("gitdir-wt");
        let wt_dir = base.join("worktree");
        fs::create_dir_all(&wt_gitdir).expect("mkdir wt gitdir");
        fs::create_dir_all(&wt_dir).expect("mkdir wt");
        fs::write(wt_gitdir.join("HEAD"), "ref: refs/heads/feat/perf\n").expect("write wt HEAD");
        fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .expect("write .git file");

        assert_eq!(
            fast_git_branch(&wt_dir).as_deref(),
            Some("feat/perf"),
            "worktree .git file should resolve branch without spawning git"
        );

        let nongit = base.join("plain");
        fs::create_dir_all(&nongit).expect("mkdir plain");
        assert_eq!(
            fast_git_branch(&nongit),
            None,
            "non-git directory should return None"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn project_overview_switches_to_bounded_top_level_counts_above_threshold() {
        let dir = std::env::temp_dir().join(format!("carnot-overview-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(dir.join("big")).expect("mkdir big");
        fs::create_dir_all(dir.join("small")).expect("mkdir small");
        for i in 0..120 {
            fs::write(dir.join(format!("big/f{i}.rs")), "").expect("write");
        }
        fs::write(dir.join("small/a.py"), "").expect("write py");
        fs::write(dir.join("README.md"), "").expect("write readme");

        let (overview, has_py) = build_project_overview(&dir);
        let overview = overview.expect("overview");
        assert!(
            has_py,
            "must still detect .py files in later top-level dirs"
        );
        assert!(overview.contains("README.md"), "{overview}");
        assert!(overview.contains("big/ (100+ files)"), "{overview}");
        assert!(overview.contains("small/ (1 files)"), "{overview}");

        // Exactly 100 files (plus a skipped `target/` dir) must NOT display `+`.
        let exact = std::env::temp_dir().join(format!("carnot-exact100-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(exact.join("pkg/target")).expect("mkdir");
        for i in 0..100 {
            fs::write(exact.join(format!("pkg/f{i}.rs")), "").expect("write");
        }
        let (ov_exact, _) = build_project_overview(&exact);
        let ov_exact = ov_exact.expect("exact overview");
        assert!(ov_exact.contains("pkg/ (100 files)"), "{ov_exact}");

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&exact);
    }
}
