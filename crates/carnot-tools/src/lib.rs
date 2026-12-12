//! The 5 Canonical Core Tools (`Bash`, `Read`, `Edit`, `Write`, `Grep`),
//! Tier-0 silent syntax delta & structural outliner, disk-coherent read tracker,
//! and adaptive-yield sandboxed shell.

pub mod bash;
pub mod files;
pub mod grep;
pub mod syntax;
pub mod tracker;
#[cfg(test)]
mod tracking_tests;

use carnot_cas::CasStore;
use carnot_core::{CarnotConfig, Result, ToolEffects, ToolOutput, ToolSpec};
use carnot_sandbox::{SandboxPolicy, WorkspaceDenyPolicy};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Callback receiving live incremental progress/output updates from long-running tools
/// (forwarded to `AgentEvent::ToolUpdate` across TUI, REPL, RPC, HTTP SSE, and ACP).
pub type ToolProgressSink = Arc<dyn Fn(String) + Send + Sync>;

/// Extensible runtime tool trait (implemented by built-ins, Rust modules, MCP, and extensions).
pub trait Tool: Send + Sync + std::fmt::Debug {
    fn spec(&self) -> ToolSpec;

    /// Declares read/write path effects for the effect-based parallel scheduler.
    /// Defaults to a global serial barrier for safety.
    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::serial()
    }

    fn execute(&self, input: Value, cancel: CancellationToken)
    -> BoxFuture<'_, Result<ToolOutput>>;

    /// Executes the tool with the provider's correlated `call_id` (used by host-RPC / MCP bridges
    /// that key approvals and UI visuals on the call id). Defaults to [`Tool::execute`].
    fn execute_with_id<'a>(
        &'a self,
        _call_id: &'a str,
        input: Value,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        self.execute(input, cancel)
    }

    /// Executes the tool with both `call_id` and an optional live [`ToolProgressSink`] for
    /// streaming incremental status or command output. Defaults to [`Tool::execute_with_id`].
    fn execute_with_progress<'a>(
        &'a self,
        call_id: &'a str,
        input: Value,
        cancel: CancellationToken,
        _progress: Option<ToolProgressSink>,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        self.execute_with_id(call_id, input, cancel)
    }
}

/// Optional decorator applied to every tool registered in a [`ToolRegistry`]
/// (e.g. deterministic cassette recording/replay wrappers without modifying `carnot-agent`).
pub trait ToolWrapper: Send + Sync + std::fmt::Debug {
    fn wrap(&self, tool: Arc<dyn Tool>) -> Arc<dyn Tool>;
}

/// Explicit pre-edit snapshot kind (never conflates newly created files with snapshot failures).
#[derive(Debug, Clone)]
pub enum UndoKind {
    Created {
        post_hash: String,
    },
    Restored {
        prev_hash: String,
        post_hash: String,
    },
}

/// One atomic pre-edit snapshot entry stored in CAS for instant rollback (`undo_last_edit`).
#[derive(Debug, Clone)]
pub struct UndoEntry {
    pub path: std::path::PathBuf,
    pub kind: UndoKind,
}

/// Registry holding built-in + extension + deferred MCP tools.
#[derive(Debug)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    order: Vec<String>,
    pub read_tracker: Arc<Mutex<tracker::ReadTracker>>,
    pub path_locks: Arc<tracker::PathLockPool>,
    pub seen_cas_hashes: Arc<Mutex<HashSet<String>>>,
    pub job_registry: Arc<bash::JobRegistry>,
    bash_tool: Option<Arc<bash::BashTool>>,
    pub undo_stack: Arc<Mutex<Vec<UndoEntry>>>,
    cas: Option<Arc<CasStore>>,
    wrappers: Vec<Arc<dyn ToolWrapper>>,
    /// Sorted, canonicalized `specs()`; reset by every `&mut self` method that changes the tools.
    specs_cache: OnceLock<Vec<ToolSpec>>,
}

impl ToolRegistry {
    pub fn with_canonical_lid_tools(config: &CarnotConfig, cas: Arc<CasStore>) -> Self {
        let read_tracker = Arc::new(Mutex::new(tracker::ReadTracker::new()));
        let path_locks = Arc::new(tracker::PathLockPool::new());
        let seen_cas_hashes = Arc::new(Mutex::new(HashSet::new()));
        let job_registry = Arc::new(bash::JobRegistry::new());
        let undo_stack = Arc::new(Mutex::new(Vec::new()));
        let deny_policy = Arc::new(WorkspaceDenyPolicy::from_patterns_fail_closed(
            &config.deny_workspace_paths,
        ));
        let sandbox = SandboxPolicy::for_workspace(
            config.workspace_root.clone(),
            config.modules.sandbox,
            config.modules.sandbox_network,
        )
        .with_extra_writable_roots(config.extra_writable_roots.clone())
        .with_scrubbed_env_vars(config.scrubbed_env_vars.clone())
        .with_deny_workspace_paths(config.deny_workspace_paths.clone())
        .with_egress_proxy(config.egress_proxy.clone());

        let bash_tool = Arc::new(
            bash::BashTool::new(
                config.workspace_root.clone(),
                sandbox,
                Arc::clone(&cas),
                Arc::clone(&job_registry),
                config.modules.cas_handles,
                config.cas_spill_threshold_bytes,
                config.cas_preview_max_bytes,
                if config.modules.adaptive_yield {
                    config.bash_yield_ms
                } else {
                    config.bash_max_timeout_ms
                },
                config.bash_max_timeout_ms,
                config.extra_env.clone(),
            )
            .with_redact_cas_secrets(config.redact_cas_secrets)
            .with_seen_cas_hashes(Arc::clone(&seen_cas_hashes))
            .with_read_tracker(Arc::clone(&read_tracker)),
        );

        let mut reg = Self {
            tools: HashMap::new(),
            order: Vec::new(),
            read_tracker: Arc::clone(&read_tracker),
            path_locks: Arc::clone(&path_locks),
            seen_cas_hashes: Arc::clone(&seen_cas_hashes),
            job_registry,
            bash_tool: Some(Arc::clone(&bash_tool)),
            undo_stack: Arc::clone(&undo_stack),
            cas: Some(Arc::clone(&cas)),
            wrappers: Vec::new(),
            specs_cache: OnceLock::new(),
        };

        reg.register(bash_tool);

        // Allow read-only access to configured `--skills-dir` and global `~/.carnot/skills`
        // without granting write access to Edit/Write/Bash sandbox.
        let mut extra_read_roots = config.extra_writable_roots.clone();
        for dir in &config.skills_dirs {
            if !extra_read_roots.iter().any(|r| r == dir) {
                extra_read_roots.push(dir.clone());
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            let global_skills = std::path::PathBuf::from(home)
                .join(".carnot")
                .join("skills");
            if global_skills.is_dir() && !extra_read_roots.iter().any(|r| r == &global_skills) {
                extra_read_roots.push(global_skills);
            }
        }

        reg.register(Arc::new(
            files::ReadTool::new(
                config.workspace_root.clone(),
                extra_read_roots.clone(),
                Arc::clone(&read_tracker),
            )
            .with_deny_policy(Arc::clone(&deny_policy)),
        ));

        reg.register(Arc::new(
            files::EditTool::new(
                config.workspace_root.clone(),
                config.extra_writable_roots.clone(),
                Arc::clone(&cas),
                Arc::clone(&undo_stack),
                Arc::clone(&read_tracker),
                Arc::clone(&path_locks),
                config.modules.tx_edit_syntax,
            )
            .with_deny_policy(Arc::clone(&deny_policy)),
        ));

        reg.register(Arc::new(
            files::WriteTool::new(
                config.workspace_root.clone(),
                config.extra_writable_roots.clone(),
                cas,
                undo_stack,
                read_tracker,
                path_locks,
                config.modules.tx_edit_syntax,
            )
            .with_deny_policy(Arc::clone(&deny_policy)),
        ));

        reg.register(Arc::new(
            grep::GrepTool::new(config.workspace_root.clone(), extra_read_roots)
                .with_deny_policy(deny_policy)
                .with_read_tracker(Arc::clone(&reg.read_tracker)),
        ));

        reg
    }

    /// Atomically rolls back the most recent `Edit`/`Write` using its verified BLAKE3 CAS snapshot.
    /// Refuses to clobber external modifications made after the edit.
    pub fn undo_last_edit(&self) -> Result<Option<std::path::PathBuf>> {
        let entry = self.undo_stack.lock().ok().and_then(|mut st| st.pop());
        let Some(entry) = entry else {
            return Ok(None);
        };
        let expected_post = match &entry.kind {
            UndoKind::Created { post_hash } | UndoKind::Restored { post_hash, .. } => post_hash,
        };
        let current_bytes = std::fs::read(&entry.path)?;
        let current_hash = blake3::hash(&current_bytes).to_hex().to_string();
        if current_hash != *expected_post {
            // Put entry back and refuse to silently overwrite concurrent external edits!
            if let Ok(mut st) = self.undo_stack.lock() {
                st.push(entry);
            }
            return Err(carnot_core::CarnotError::Tool {
                tool: "Undo".into(),
                message: "file was modified externally since last Carnot edit; refusing to clobber"
                    .into(),
            });
        }
        match entry.kind {
            UndoKind::Restored { prev_hash, .. } => {
                let Some(ref cas) = self.cas else {
                    return Ok(None);
                };
                let prev_bytes = cas.get_bytes_verified(&prev_hash)?;
                files::atomic_write_raw_bytes(&entry.path, &prev_bytes)?;
            }
            UndoKind::Created { .. } => {
                std::fs::remove_file(&entry.path)?;
            }
        }
        self.invalidate_read_path(&entry.path);
        Ok(Some(entry.path))
    }

    /// Installs a [`ToolWrapper`] on this registry, decorating all currently registered tools
    /// and any tools registered later (including module and deferred tools). Multiple wrappers
    /// compose in installation order (later wrappers sit on the outside).
    pub fn set_wrapper(&mut self, wrapper: Arc<dyn ToolWrapper>) {
        let keys: Vec<String> = self.order.clone();
        for k in keys {
            if let Some(existing) = self.tools.remove(&k) {
                self.tools.insert(k, wrapper.wrap(existing));
            }
        }
        self.wrappers.push(wrapper);
        self.specs_cache.take();
    }

    pub fn register(&mut self, mut tool: Arc<dyn Tool>) {
        let name = tool.spec().name;
        for w in &self.wrappers {
            tool = w.wrap(tool);
        }
        if !self.tools.contains_key(&name) {
            self.order.push(name.clone());
        }
        self.tools.insert(name, tool);
        self.specs_cache.take();
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Removes a registered tool by exact name, falling back to a deterministic case-insensitive
    /// match (first in registration order) before Turn-1 freeze.
    pub fn remove(&mut self, name: &str) -> bool {
        let key = if self.tools.contains_key(name) {
            Some(name.to_string())
        } else {
            self.order
                .iter()
                .find(|k| k.eq_ignore_ascii_case(name))
                .cloned()
        };
        if let Some(k) = key {
            self.tools.remove(&k);
            self.order.retain(|n| n != &k);
            if k.eq_ignore_ascii_case("Bash") {
                self.bash_tool = None;
            }
            self.specs_cache.take();
            true
        } else {
            false
        }
    }

    /// Formats a completed yielded `Bash` job through `BashTool`'s CAS, secret-redaction, delta,
    /// and diagnostic-context pipeline.
    pub fn format_completed_bash_job(&self, done: &bash::CompletedBashJob) -> Result<String> {
        if let Some(ref bash) = self.bash_tool {
            bash.format_completed_job(done)
        } else {
            Ok(format!(
                "{}\n[{} finished exit={} in {:.2}s: `{}`]",
                done.delta_raw, done.job_id, done.exit_code, done.elapsed_s, done.command
            ))
        }
    }

    /// Formats a still-running yielded `Bash` job for a periodic progress check-in wake-up.
    pub fn format_running_bash_job(&self, job: &bash::RunningBashJob) -> Result<String> {
        if let Some(ref bash) = self.bash_tool {
            bash.format_running_job(job)
        } else {
            let prefix = if job.delta_raw.is_empty() {
                String::new()
            } else {
                format!("{}\n", job.delta_raw)
            };
            Ok(format!(
                "{prefix}[{} still running after {:.1}s: `{}` — stop calling tools to keep waiting or call Bash{{\"job\":\"{}\",\"kill\":true}} to stop]",
                job.job_id, job.elapsed_s, job.command, job.job_id
            ))
        }
    }

    /// Returns all registered tool specifications in deterministic canonical order
    /// (`(defer_loading, name)`) with recursively sorted JSON schema keys so provider wire
    /// prefixes stay byte-identical regardless of module or async MCP registration order.
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.specs_ref().to_vec()
    }

    /// Borrows the canonical specs without copying every JSON schema.
    pub fn specs_ref(&self) -> &[ToolSpec] {
        self.specs_cache.get_or_init(|| self.build_specs())
    }

    fn build_specs(&self) -> Vec<ToolSpec> {
        let mut out: Vec<ToolSpec> = self
            .order
            .iter()
            .filter_map(|n| {
                self.tools.get(n).map(|t| {
                    let mut spec = t.spec();
                    spec.input_schema = carnot_core::canonicalize_json(&spec.input_schema);
                    spec
                })
            })
            .collect();
        out.sort_by(|a, b| {
            a.defer_loading
                .cmp(&b.defer_loading)
                .then_with(|| a.name.cmp(&b.name))
        });
        out
    }

    /// Returns all tools marked `defer_loading: true` in deterministic sorted order.
    pub fn deferred_tools(&self) -> Vec<Arc<dyn Tool>> {
        let mut out: Vec<Arc<dyn Tool>> = self
            .order
            .iter()
            .filter_map(|n| self.tools.get(n).cloned())
            .filter(|t| t.spec().defer_loading)
            .collect();
        out.sort_by_key(|t| t.spec().name);
        out
    }

    /// Resets disk-read tracking and seen CAS dedup hashes (called automatically after
    /// `Rewind-Receipt`, compaction, cold-pruning, or `load_session` so the model is never
    /// handed an "unchanged" or "identical output" stub for forgotten turns).
    pub fn reset_read_tracker(&self) {
        if let Ok(mut guard) = self.read_tracker.lock() {
            guard.clear();
        }
        if let Ok(mut seen) = self.seen_cas_hashes.lock() {
            seen.clear();
        }
    }

    /// Forgets the model's line views (keeping each file's `disk_hash` for `Edit`/`Write` conflict
    /// detection) and the seen CAS dedup hashes, after compaction or cold-pruning removed the
    /// content from the context.
    pub fn forget_read_views(&self) {
        if let Ok(mut guard) = self.read_tracker.lock() {
            guard.clear_views_keep_disk_hashes();
        }
        if let Ok(mut seen) = self.seen_cas_hashes.lock() {
            seen.clear();
        }
    }

    /// Re-seeds read views from the `Read` results still present in `messages`.
    pub fn rehydrate_read_tracker(
        &self,
        workspace_root: &std::path::Path,
        deny_patterns: &[String],
        messages: &[Arc<carnot_core::Message>],
    ) {
        if let Ok(mut guard) = self.read_tracker.lock() {
            guard.rehydrate_from_messages(workspace_root, deny_patterns, messages);
        }
    }

    /// Invalidates a single tracked path (called when a speculative eager `Read` is discarded).
    pub fn invalidate_read_path(&self, path: &std::path::Path) {
        if let Ok(mut guard) = self.read_tracker.lock() {
            guard.invalidate(path);
        }
    }
}

/// Returns the canonical 5-tool schema set (compact, static, cache-invariant).
pub fn canonical_tool_specs() -> Vec<ToolSpec> {
    CANONICAL_TOOL_SPECS.clone()
}

/// Returns one canonical tool spec by name (panics on an unknown name: a programming error).
pub(crate) fn canonical_tool_spec(name: &str) -> ToolSpec {
    CANONICAL_TOOL_SPECS
        .iter()
        .find(|s| s.name == name)
        .cloned()
        .unwrap_or_else(|| unreachable!("no canonical tool spec named {name}"))
}

static CANONICAL_TOOL_SPECS: LazyLock<Vec<ToolSpec>> = LazyLock::new(build_canonical_tool_specs);

fn build_canonical_tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "Bash".into(),
            description: "Run sandboxed shell command (auto-yields long jobs and auto-wakes on completion unless `detached`; supports `pty` + `stdin`).".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "command": { "type": "string" },
                    "cwd": { "type": "string", "description": "Workspace subdir" },
                    "detached": { "type": "boolean" },
                    "job": { "type": "string", "description": "Yielded job ID" },
                    "kill": { "type": "boolean" },
                    "pty": { "type": "boolean" },
                    "stdin": { "type": "string", "description": "PTY input" },
                    "timeout": { "type": "integer", "description": "Seconds" }
                }
            }),
            defer_loading: false,
        },
        ToolSpec {
            name: "Read".into(),
            description: "Read file (`N\\ttext`), image, or dir outline (`symbol`, `outline`). Unchanged re-reads stub; modified return a diff; `fresh` skips stubs/auto-outline.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["file_path"],
                "properties": {
                    "file_path": { "type": "string" },
                    "offset": { "type": "integer", "description": "1-based start line" },
                    "limit": { "type": "integer" },
                    "symbol": { "type": "string" },
                    "outline": { "type": "boolean" },
                    "fresh": { "type": "boolean" }
                }
            }),
            defer_loading: false,
        },
        ToolSpec {
            name: "Edit".into(),
            description: "Atomic edit via 1-based inclusive `start_line`+`end_line` or `old_string`, with `new_string` (empty deletes). Batch hunks in `edits` (original lines).".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["file_path"],
                "properties": {
                    "file_path": { "type": "string" },
                    "start_line": { "type": "integer" },
                    "end_line": { "type": "integer" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" },
                    "replace_all": { "type": "boolean" },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["new_string"],
                            "properties": {
                                "start_line": { "type": "integer" },
                                "end_line": { "type": "integer" },
                                "old_string": { "type": "string" },
                                "new_string": { "type": "string" },
                                "replace_all": { "type": "boolean" }
                            }
                        }
                    }
                }
            }),
            defer_loading: false,
        },
        ToolSpec {
            name: "Write".into(),
            description: "Atomically write a file.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": { "type": "string" },
                    "content": { "type": "string" }
                }
            }),
            defer_loading: false,
        },
        ToolSpec {
            name: "Grep".into(),
            description: "Regex search across workspace (skips .git/target/node_modules/binaries); matches grouped by file, `context` adds up to 3 lines around each.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["pattern"],
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" },
                    "ext": { "type": "string" },
                    "glob": { "type": "string" },
                    "case_insensitive": { "type": "boolean" },
                    "context": { "type": "integer", "description": "Lines around each match (0-3)" },
                    "limit": { "type": "integer" }
                }
            }),
            defer_loading: false,
        },
    ]
}
