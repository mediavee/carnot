//! Append-only, branching JSONL v2 session engine.
//!
//! Safety invariants enforced by construction:
//!   - Disk-first durability: serializes & writes to persistent `BufWriter` + `sync_data()` BEFORE
//!     mutating in-memory state (never diverges on I/O errors).
//!   - Crash recovery: `load()` tolerates a single truncated final JSONL line from a mid-write crash.
//!   - Zero-copy message sharing: `Vec<Arc<Message>>` avoids cloning base64 images on every turn.
//!   - Preserved-Thinking-safe Rewind-Receipt: trailing-only truncation back to Checkpoint C,
//!     refusing to cross any message containing user text (even mixed with `tool_result`).
//!   - Compaction safety: never strands an orphan `tool_result` (S-1) and strips `Thinking` /
//!     `redacted_thinking` blocks from the kept tail (S-2) so Anthropic signatures stay valid.

mod image;
pub mod lease;

pub use lease::SessionLease;

use carnot_core::{CarnotError, Message, Result, Role, ToolSpec, Usage};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Durable append-only JSONL entry stored on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "entry_type", rename_all = "snake_case")]
pub enum SessionEntry {
    Header {
        version: u32,
        session_id: String,
        /// Stable provider cache-routing key inherited across `--fork`, `/fork`, and forked
        /// subagents so `OpenAI` `prompt_cache_key` shards stay warm on forked branches.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_key_id: Option<String>,
        created_unix_ms: u64,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workspace_root: Option<PathBuf>,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        prefix_hash: String,
        /// BLAKE3 hash of `(static_system_prompt, tools, native_web)` matching the wire static
        /// prefix so `--resume` / `session/load` detects native-web changes as well as tool changes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        wire_prefix_hash: Option<String>,
    },
    Message {
        id: String,
        parent_id: Option<String>,
        timestamp_unix_ms: u64,
        message: Message,
    },
    Checkpoint {
        id: String,
        message_index: usize,
        reason: String,
        timestamp_unix_ms: u64,
    },
    Rewind {
        id: String,
        checkpoint_message_index: usize,
        shed_tokens: u64,
        expected_net_usd: f64,
        receipt_message: Message,
        timestamp_unix_ms: u64,
    },
    Usage {
        turn: u64,
        usage: Usage,
        timestamp_unix_ms: u64,
    },
    Compaction {
        id: String,
        summary_message: Message,
        kept_tail_count: usize,
        strip_thinking_from_tail: bool,
        timestamp_unix_ms: u64,
        /// Leading messages kept verbatim ahead of the summary (the turn-1 context message), so
        /// project rules and the 1h turn-1 cache breakpoint survive repeated compactions.
        #[serde(default, skip_serializing_if = "is_zero")]
        kept_head_count: usize,
        /// Replaces kept-tail `Read` results whose file was later edited or re-read with a stub.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fold_superseded_reads: bool,
    },
    /// Zero-LLM-cost cold-cache pruning (applied ONLY when the rolling provider cache has already
    /// expired): replaces oversized stale `ToolResult` text blocks outside `keep_tail_count` with
    /// compact pointers while preserving every `.carnot/h/` handle and the full JSONL audit trail.
    ColdPrune {
        id: String,
        keep_tail_count: usize,
        min_bytes: usize,
        timestamp_unix_ms: u64,
        /// Folds superseded `Read` results (see [`SessionEntry::Compaction`]) before pruning.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fold_superseded_reads: bool,
    },
    /// Host/embedder custom metadata entry persisted append-only in the session JSONL.
    Custom {
        id: String,
        kind: String,
        data: serde_json::Value,
        timestamp_unix_ms: u64,
    },
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde `skip_serializing_if` passes the field by reference"
)]
fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Active view projected for the next provider request (`Arc<Message>` — zero image cloning).
#[derive(Debug, Clone)]
pub struct ProjectedContext {
    pub static_system_prompt: String,
    pub tools: Vec<ToolSpec>,
    pub prefix_hash: String,
    pub cache_key_id: String,
    pub messages: Vec<Arc<Message>>,
    pub checkpoint_index: Option<usize>,
}

fn estimate_static_prefix_tokens(static_system_prompt: &str, tools: &[ToolSpec]) -> u64 {
    let sys_tok = carnot_core::estimate_text_tokens(static_system_prompt);
    let tool_tok: u64 = tools
        .iter()
        .filter(|t| !t.defer_loading)
        .map(|t| {
            carnot_core::estimate_text_tokens(&t.name)
                + carnot_core::estimate_text_tokens(&t.description)
                + carnot_core::estimate_text_tokens(&t.input_schema.to_string())
        })
        .sum();
    sys_tok + tool_tok
}

impl ProjectedContext {
    pub fn estimated_tokens(&self) -> u64 {
        let msg_tok: u64 = self.messages.iter().map(|m| m.estimated_tokens()).sum();
        estimate_static_prefix_tokens(&self.static_system_prompt, &self.tools) + msg_tok
    }
}

/// Computes the deterministic BLAKE3 digest of the static prefix (`system_prompt` + canonicalized `tools`).
/// Sorts tools by name and recursively sorts JSON schema keys so `preserve_order` NEVER busts the cache!
pub fn compute_static_prefix_hash(
    static_system_prompt: &str,
    tools: &[ToolSpec],
) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(static_system_prompt.as_bytes());
    hasher.update(&[0u8]);
    let mut canonical_tools: Vec<ToolSpec> = tools
        .iter()
        .map(|t| ToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            input_schema: carnot_core::canonicalize_json(&t.input_schema),
            defer_loading: t.defer_loading,
        })
        .collect();
    canonical_tools.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let tools_json = serde_json::to_vec(&canonical_tools)?;
    hasher.update(&tools_json);
    Ok(hasher.finalize().to_hex().to_string())
}

/// Computes the deterministic BLAKE3 hash of the full wire static prefix
/// (`static_system_prompt`, `tools`, `native_web`) used for runtime and resume drift detection.
pub fn compute_wire_prefix_hash(
    static_system_prompt: &str,
    wire_tools: &[ToolSpec],
    native_web: &carnot_core::NativeWebConfig,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(static_system_prompt.as_bytes());
    h.update(&[0u8]);
    if let Ok(tb) = serde_json::to_vec(wire_tools) {
        h.update(&tb);
    }
    h.update(&[0u8]);
    if let Ok(nb) = serde_json::to_vec(native_web) {
        h.update(&nb);
    }
    h.finalize().to_hex().to_string()
}

/// A fresh session entry id: a `UUIDv7`, so ids sort by the millisecond they were made.
pub fn new_entry_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Lightweight metadata read from line 1 of a persisted session JSONL (used by ACP `session/list`).
#[derive(Debug, Clone)]
pub struct SessionHeaderSummary {
    pub session_id: String,
    pub model: String,
    pub workspace_root: Option<PathBuf>,
    pub created_unix_ms: u64,
}

/// Reads only the first line (`Header`) of a session JSONL file without loading the full trace.
pub fn read_session_header(path: &Path) -> Option<SessionHeaderSummary> {
    use std::io::{BufRead, BufReader};
    let f = File::open(path).ok()?;
    let mut reader = BufReader::new(f);
    let mut first_line = String::new();
    let n = reader.read_line(&mut first_line).ok()?;
    if n == 0 {
        return None;
    }
    match serde_json::from_str::<SessionEntry>(first_line.trim()).ok()? {
        SessionEntry::Header {
            session_id,
            model,
            workspace_root,
            created_unix_ms,
            ..
        } => Some(SessionHeaderSummary {
            session_id,
            model,
            workspace_root,
            created_unix_ms,
        }),
        _ => None,
    }
}

/// Live session backed by a persistent buffered JSONL writer.
///
/// Only exposes append, cold-cache pruning, and safe compaction (`apply_compaction`) —
/// making mid-history mutation impossible by type construction.
#[derive(Debug)]
pub struct SessionStore {
    pub session_id: String,
    /// Stable cache-routing identifier (equals `session_id` on root sessions; inherited from
    /// parent on forked sessions so provider cache keys remain warm).
    pub cache_key_id: String,
    pub path: Option<PathBuf>,
    writer: Option<File>,
    pub model: String,
    pub workspace_root: Option<PathBuf>,
    pub static_system_prompt: String,
    pub tools: Vec<ToolSpec>,
    pub prefix_hash: String,
    pub wire_prefix_hash: Option<String>,
    entries: Vec<SessionEntry>,
    active_messages: Vec<Arc<Message>>,
    checkpoint_index: Option<usize>,
    last_message_id: Option<String>,
    /// Raw message estimate and provider-billed tokens at the last usage measurement.
    /// Invalidated automatically by any compaction, cold prune, or model/provider switch.
    last_usage_anchor: Option<(u64, u64)>,
    /// Cached static prefix token estimate (computed once at create/load for O(1) calibration).
    static_prefix_est_tokens: u64,
    /// Running sum of `active_messages[i].estimated_tokens()` (keeps session load strictly O(N)).
    active_messages_est_tokens: u64,
    /// Previous `(raw_context_est, provider_billed_tokens)` sample for delta-based calibration
    /// immune to fixed per-request provider overhead.
    prev_calib_sample: Option<(u64, u64)>,
    /// EMA scale factor (`actual_provider_tokens / estimated_tokens`, clamped to `[0.6, 2.0]`)
    /// learned from observed provider usage so trailing and post-compaction estimates converge.
    token_calibration: f64,
    token_calibration_samples: u32,
    /// Unix timestamp (ms) of the most recent recorded session activity (used to detect cold provider caches).
    last_activity_unix_ms: Option<u64>,
    /// Recorded provider turns since the most recent `Compaction` entry (replayed from JSONL
    /// so compaction cooldown holds across separate `prompt()` runs and process restarts).
    turns_since_last_compaction: Option<u64>,
    /// Inter-process exclusive lease held while this session file is open for writing.
    _lease: Option<SessionLease>,
}

impl SessionStore {
    pub fn create(
        session_dir: Option<&Path>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
    ) -> Result<Self> {
        Self::create_with_workspace(session_dir, None, model, static_system_prompt, tools)
    }

    pub fn create_with_workspace(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
    ) -> Result<Self> {
        Self::create_with_workspace_and_cache_key(
            session_dir,
            workspace_root,
            model,
            static_system_prompt,
            tools,
            None,
            None,
        )
    }

    pub fn create_with_wire_prefix(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        wire_prefix_hash: String,
    ) -> Result<Self> {
        Self::create_with_workspace_and_cache_key(
            session_dir,
            workspace_root,
            model,
            static_system_prompt,
            tools,
            None,
            Some(wire_prefix_hash),
        )
    }

    fn create_with_workspace_and_cache_key(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        inherited_cache_key_id: Option<String>,
        wire_prefix_hash: Option<String>,
    ) -> Result<Self> {
        let session_id = uuid::Uuid::now_v7().to_string();
        let cache_key_id = inherited_cache_key_id.unwrap_or_else(|| session_id.clone());
        let prefix_hash = compute_static_prefix_hash(&static_system_prompt, &tools)?;

        let (path, writer, lease) = if let Some(dir) = session_dir {
            fs::create_dir_all(dir)?;
            let p = dir.join(format!("{session_id}.jsonl"));
            let lease = SessionLease::acquire(&p)?;
            let f = OpenOptions::new().create(true).append(true).open(&p)?;
            (Some(p), Some(f), Some(lease))
        } else {
            (None, None, None)
        };

        let static_prefix_est_tokens = estimate_static_prefix_tokens(&static_system_prompt, &tools);
        let mut store = Self {
            session_id: session_id.clone(),
            cache_key_id: cache_key_id.clone(),
            path,
            writer,
            model: model.clone(),
            workspace_root: workspace_root.clone(),
            static_system_prompt: static_system_prompt.clone(),
            tools: tools.clone(),
            prefix_hash: prefix_hash.clone(),
            wire_prefix_hash: wire_prefix_hash.clone(),
            entries: Vec::new(),
            active_messages: Vec::new(),
            checkpoint_index: None,
            last_message_id: None,
            last_usage_anchor: None,
            static_prefix_est_tokens,
            active_messages_est_tokens: 0,
            prev_calib_sample: None,
            token_calibration: 1.0,
            token_calibration_samples: 0,
            last_activity_unix_ms: None,
            turns_since_last_compaction: None,
            _lease: lease,
        };

        let header_cache_key = (cache_key_id != session_id).then_some(cache_key_id);
        store.append_entry(
            SessionEntry::Header {
                version: 2,
                session_id,
                cache_key_id: header_cache_key,
                created_unix_ms: now_unix_ms(),
                model,
                workspace_root,
                static_system_prompt,
                tools,
                prefix_hash,
                wire_prefix_hash,
            },
            true,
        )?;
        Ok(store)
    }

    /// Replays a JSONL session from disk, truncating any crash-truncated final line before
    /// reopening for append.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_internal(path, false)
    }

    /// Replays a JSONL session from disk in read-only mode (used by `--fork`): ignores any
    /// crash-truncated trailing line in memory without modifying or opening the file for writing.
    pub fn load_readonly(path: &Path) -> Result<Self> {
        Self::load_internal(path, true)
    }

    fn load_internal(path: &Path, readonly: bool) -> Result<Self> {
        let lease = if readonly {
            None
        } else {
            // Verify the session file exists before creating `.leases/` sidecars.
            let _ = fs::metadata(path)?;
            Some(SessionLease::acquire(path)?)
        };
        let raw = fs::read(path)?;
        let mut entries = Vec::new();
        let mut offset: usize = 0;
        let mut valid_end: usize = 0;
        let mut truncated_tail = false;

        while offset < raw.len() {
            let line_end = raw[offset..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(raw.len(), |rel| offset + rel + 1);
            let is_last = line_end == raw.len();
            let slice = &raw[offset..line_end];
            let trimmed = std::str::from_utf8(slice).map(str::trim);

            match trimmed {
                Ok("") => {
                    valid_end = line_end;
                }
                Ok(line_str) => match serde_json::from_str::<SessionEntry>(line_str) {
                    Ok(mut entry) => {
                        // Sessions written before images were capped still hold oversized ones.
                        if let SessionEntry::Message { message, .. } = &mut entry {
                            image::fit_message_images(message);
                        }
                        entries.push(entry);
                        valid_end = line_end;
                    }
                    Err(_) if is_last => {
                        truncated_tail = true;
                        break;
                    }
                    Err(e) => return Err(CarnotError::Json(e)),
                },
                Err(_) if is_last => {
                    truncated_tail = true;
                    break;
                }
                Err(e) => {
                    return Err(CarnotError::Session(format!(
                        "invalid UTF-8 in session {}: {e}",
                        path.display()
                    )));
                }
            }
            offset = line_end;
        }

        if truncated_tail && !readonly {
            let f = OpenOptions::new().write(true).open(path)?;
            f.set_len(valid_end as u64)?;
            carnot_core::fast_fsync(&f)?;
        }

        let Some(SessionEntry::Header {
            session_id,
            cache_key_id,
            model,
            workspace_root,
            static_system_prompt,
            tools,
            prefix_hash,
            wire_prefix_hash,
            ..
        }) = entries.first().cloned()
        else {
            return Err(CarnotError::Session(format!(
                "missing header in session {}",
                path.display()
            )));
        };

        let (stored_path, writer) = if readonly {
            (None, None)
        } else {
            let append_file = OpenOptions::new().create(true).append(true).open(path)?;
            (Some(path.to_path_buf()), Some(append_file))
        };
        let resolved_cache_key = cache_key_id.unwrap_or_else(|| session_id.clone());
        let static_prefix_est_tokens = estimate_static_prefix_tokens(&static_system_prompt, &tools);
        let mut store = Self {
            session_id,
            cache_key_id: resolved_cache_key,
            path: stored_path,
            writer,
            model,
            workspace_root,
            static_system_prompt,
            tools,
            prefix_hash,
            wire_prefix_hash,
            entries: Vec::new(),
            active_messages: Vec::new(),
            checkpoint_index: None,
            last_message_id: None,
            last_usage_anchor: None,
            static_prefix_est_tokens,
            active_messages_est_tokens: 0,
            prev_calib_sample: None,
            token_calibration: 1.0,
            token_calibration_samples: 0,
            last_activity_unix_ms: None,
            turns_since_last_compaction: None,
            _lease: lease,
        };

        for entry in entries {
            store.apply_in_memory(&entry);
            store.entries.push(entry);
        }
        Ok(store)
    }

    /// Strips any trailing incomplete assistant `ToolUse` message(s) so a forked session or
    /// forked subagent never starts with an orphan `tool_use` block (which providers reject with
    /// HTTP 400). Preserves zero-copy `Arc<Message>` sharing for every earlier turn.
    pub fn sanitize_fork_messages(messages: &[Arc<Message>]) -> Vec<Arc<Message>> {
        let mut end = messages.len();
        while end > 0
            && messages[end - 1].role == Role::Assistant
            && messages[end - 1].has_tool_use()
        {
            end -= 1;
        }
        messages[..end].to_vec()
    }

    /// Forks this live session into a brand-new `SessionStore` (fresh UUID v7 `session_id`)
    /// with identical static prefix (`static_system_prompt`, `tools`, `prefix_hash`) and a
    /// sanitized zero-copy clone of `active_messages`.
    ///
    /// The original session file on disk is NEVER modified.
    pub fn fork(&self, session_dir: Option<&Path>) -> Result<Self> {
        Self::from_forked_snapshot_with_wire_prefix(
            session_dir,
            self.workspace_root.clone(),
            self.model.clone(),
            self.static_system_prompt.clone(),
            self.tools.clone(),
            &self.active_messages,
            self.checkpoint_index,
            Some(self.cache_key_id.clone()),
            self.wire_prefix_hash.clone(),
        )
    }

    /// Builds a new `SessionStore` seeded from a parent conversation snapshot (used by
    /// `SessionStore::fork` and prompt-cache-warm `Subagent` forks).
    pub fn from_forked_snapshot(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        snapshot_messages: &[Arc<Message>],
        checkpoint_index: Option<usize>,
    ) -> Result<Self> {
        Self::from_forked_snapshot_with_wire_prefix(
            session_dir,
            workspace_root,
            model,
            static_system_prompt,
            tools,
            snapshot_messages,
            checkpoint_index,
            None,
            None,
        )
    }

    /// Builds a new `SessionStore` seeded from a parent conversation snapshot while optionally
    /// inheriting the parent's `cache_key_id` so provider prompt-cache shards (e.g. `OpenAI`
    /// `prompt_cache_key`) stay hot on the forked branch.
    #[expect(
        clippy::too_many_arguments,
        reason = "forked session constructor forwards all explicit snapshot fields without bundling a throwaway struct"
    )]
    pub fn from_forked_snapshot_with_cache_key(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        snapshot_messages: &[Arc<Message>],
        checkpoint_index: Option<usize>,
        inherited_cache_key_id: Option<String>,
    ) -> Result<Self> {
        Self::from_forked_snapshot_with_wire_prefix(
            session_dir,
            workspace_root,
            model,
            static_system_prompt,
            tools,
            snapshot_messages,
            checkpoint_index,
            inherited_cache_key_id,
            None,
        )
    }

    /// Builds a forked `SessionStore` preserving both `cache_key_id` and `wire_prefix_hash`.
    #[expect(
        clippy::too_many_arguments,
        reason = "forked session constructor forwards explicit snapshot fields aligned with from_forked_snapshot_with_cache_key"
    )]
    pub fn from_forked_snapshot_with_wire_prefix(
        session_dir: Option<&Path>,
        workspace_root: Option<PathBuf>,
        model: String,
        static_system_prompt: String,
        tools: Vec<ToolSpec>,
        snapshot_messages: &[Arc<Message>],
        checkpoint_index: Option<usize>,
        inherited_cache_key_id: Option<String>,
        wire_prefix_hash: Option<String>,
    ) -> Result<Self> {
        let mut store = Self::create_with_workspace_and_cache_key(
            session_dir,
            workspace_root,
            model,
            static_system_prompt,
            tools,
            inherited_cache_key_id,
            wire_prefix_hash,
        )?;
        let sanitized = Self::sanitize_fork_messages(snapshot_messages);
        let persist = store.writer.is_some();
        if persist {
            for msg in sanitized {
                let entry = SessionEntry::Message {
                    id: new_entry_id(),
                    parent_id: store.last_message_id.clone(),
                    timestamp_unix_ms: now_unix_ms(),
                    message: (*msg).clone(),
                };
                store.append_entry(entry, false)?;
            }
        } else {
            store.active_messages = sanitized;
            store.recompute_active_messages_est_tokens();
        }
        if let Some(cp) = checkpoint_index
            && cp < store.active_messages.len()
            && !store.active_messages[cp].has_tool_use()
        {
            store.checkpoint_index = Some(cp);
            if persist {
                let entry = SessionEntry::Checkpoint {
                    id: uuid::Uuid::now_v7().to_string(),
                    message_index: cp,
                    reason: "forked-parent-checkpoint".into(),
                    timestamp_unix_ms: now_unix_ms(),
                };
                store.append_entry(entry, false)?;
            }
        }
        if let Some(ref mut w) = store.writer {
            w.flush()?;
        }
        Ok(store)
    }

    pub fn push_message(&mut self, message: Message) -> Result<usize> {
        self.push_message_with_id(message, new_entry_id())
    }

    /// Persists *message* under *id*, an id from [`new_entry_id`] reserved before the message
    /// existed (an assistant reply announced while it streams).
    ///
    /// The id must be unique in the session: readers find an entry, and a host the reply it
    /// streamed, by it. An id is journaled at most once; one announced for a request that
    /// never completed is simply never written.
    pub fn push_message_with_id(&mut self, mut message: Message, id: String) -> Result<usize> {
        if id.is_empty() {
            return Err(CarnotError::Session(
                "a message entry needs a non-empty id".into(),
            ));
        }
        image::fit_message_images(&mut message);
        let entry = SessionEntry::Message {
            id: id.clone(),
            parent_id: self.last_message_id.clone(),
            timestamp_unix_ms: now_unix_ms(),
            message,
        };
        self.append_entry(entry, true)?;
        self.last_message_id = Some(id);
        Ok(self.active_messages.len().saturating_sub(1))
    }

    pub fn mark_checkpoint(&mut self, reason: impl Into<String>) -> Result<Option<usize>> {
        let Some(last_idx) = self.active_messages.len().checked_sub(1) else {
            return Ok(None);
        };
        if self.active_messages[last_idx].has_tool_use() {
            return Ok(self.checkpoint_index);
        }
        let entry = SessionEntry::Checkpoint {
            id: uuid::Uuid::now_v7().to_string(),
            message_index: last_idx,
            reason: reason.into(),
            timestamp_unix_ms: now_unix_ms(),
        };
        self.append_entry(entry, false)?;
        Ok(Some(last_idx))
    }

    /// Preserved-Thinking-safe trailing truncation back to `checkpoint_index`.
    /// Refuses to cross any user message carrying text (even mixed with `tool_result`, S-5).
    pub fn apply_rewind(
        &mut self,
        checkpoint_index: usize,
        shed_tokens: u64,
        expected_net_usd: f64,
        receipt_text: String,
    ) -> Result<()> {
        if checkpoint_index >= self.active_messages.len() {
            return Err(CarnotError::Session(format!(
                "rewind checkpoint {checkpoint_index} out of bounds ({})",
                self.active_messages.len()
            )));
        }
        if self.active_messages[checkpoint_index].has_tool_use() {
            return Err(CarnotError::Session(
                "cannot rewind to an open assistant tool_use message".into(),
            ));
        }
        for msg in &self.active_messages[(checkpoint_index + 1)..] {
            if msg.role == Role::User && msg.has_text() {
                return Err(CarnotError::Session(
                    "refusing to rewind across a user text message".into(),
                ));
            }
        }

        let receipt_message = Message::system_note(receipt_text);
        let entry = SessionEntry::Rewind {
            id: uuid::Uuid::now_v7().to_string(),
            checkpoint_message_index: checkpoint_index,
            shed_tokens,
            expected_net_usd,
            receipt_message,
            timestamp_unix_ms: now_unix_ms(),
        };
        self.append_entry(entry, true)
    }

    pub fn record_usage(&mut self, turn: u64, usage: Usage) -> Result<()> {
        self.append_entry(
            SessionEntry::Usage {
                turn,
                usage,
                timestamp_unix_ms: now_unix_ms(),
            },
            false,
        )
    }

    /// Appends a durable custom metadata entry to the session JSONL (does not alter active messages).
    pub fn append_custom(
        &mut self,
        kind: impl Into<String>,
        data: serde_json::Value,
    ) -> Result<String> {
        let id = uuid::Uuid::now_v7().to_string();
        self.append_entry(
            SessionEntry::Custom {
                id: id.clone(),
                kind: kind.into(),
                data,
                timestamp_unix_ms: now_unix_ms(),
            },
            true,
        )?;
        Ok(id)
    }

    /// Repairs a crash/SIGTERM-interrupted session whose trailing active message is an
    /// `Assistant` turn containing unpaired `ToolUse` blocks by persisting paired error
    /// `ToolResult` blocks so subsequent provider calls never fail with HTTP 400.
    pub fn repair_dangling_tool_uses(&mut self) -> Result<usize> {
        let Some(last) = self.active_messages.last() else {
            return Ok(0);
        };
        if last.role != Role::Assistant {
            return Ok(0);
        }
        let recovery: Vec<carnot_core::ContentBlock> = last
            .content
            .iter()
            .filter_map(|b| match b {
                carnot_core::ContentBlock::ToolUse { id, name, .. } => {
                    Some(carnot_core::ContentBlock::ToolResult {
                        tool_use_id: id.clone(),
                        content: vec![carnot_core::ToolResultBlock::text(format!(
                            "Tool `{name}` was interrupted before completion; verify any side effects before retrying."
                        ))],
                        is_error: true,
                    })
                }
                _ => None,
            })
            .collect();
        let count = recovery.len();
        if count > 0 {
            self.push_message(Message {
                role: Role::User,
                provenance: carnot_core::PromptProvenance::Directive,
                content: recovery,
            })?;
        }
        Ok(count)
    }

    /// Safe compaction: adjusts `tail_start` backward so no orphan `tool_result` is kept (S-1)
    /// and strips `Thinking` / `redacted_thinking` from the kept tail so Preserved Thinking stays valid (S-2).
    pub fn apply_compaction(&mut self, summary: String, requested_keep_tail: usize) -> Result<()> {
        self.apply_compaction_with_head(summary, 0, requested_keep_tail, false)
    }

    fn apply_compaction_with_head(
        &mut self,
        summary: String,
        keep_head: usize,
        requested_keep_tail: usize,
        fold_superseded_reads: bool,
    ) -> Result<()> {
        let n = self.active_messages.len();
        let keep_head = keep_head.min(n);
        let mut tail_floor = keep_head;
        while tail_floor < n && is_compaction_summary_msg(&self.active_messages[tail_floor]) {
            tail_floor += 1;
        }
        let mut tail_start = n.saturating_sub(requested_keep_tail).max(tail_floor);
        // S-1: Never start kept tail on a `tool_result` without its preceding `assistant(tool_use)`!
        let mut backed_up = tail_start;
        while backed_up > tail_floor
            && backed_up < n
            && self.active_messages[backed_up].has_tool_result()
        {
            backed_up -= 1;
        }
        // If backing up would keep 100% of foldable messages when caller asked to fold at least one,
        // advance past the leading `tool_result` instead so compaction still reduces context.
        if tail_floor == keep_head
            && requested_keep_tail < n.saturating_sub(tail_floor)
            && backed_up == tail_floor
            && tail_start > tail_floor
        {
            while tail_start < n && self.active_messages[tail_start].has_tool_result() {
                tail_start += 1;
            }
        } else {
            tail_start = backed_up;
            while tail_start < n && self.active_messages[tail_start].has_tool_result() {
                tail_start += 1;
            }
        }
        let effective_keep_tail = n.saturating_sub(tail_start);
        // Emit as Role::User so `summary -> kept_assistant_tail` obeys strict role alternation
        // across ALL providers (Anthropic, OpenAI, DeepSeek, Grok, Gemini).
        let entry = SessionEntry::Compaction {
            id: uuid::Uuid::now_v7().to_string(),
            summary_message: Message::user_text(summary),
            kept_tail_count: effective_keep_tail,
            strip_thinking_from_tail: true,
            timestamp_unix_ms: now_unix_ms(),
            kept_head_count: keep_head,
            fold_superseded_reads,
        };
        self.append_entry(entry, true)
    }

    /// Token-budgeted compaction: preserves as many recent verbatim messages as fit within
    /// `tail_token_budget` (clamped to `min_tail_messages..=max_tail_messages`), strictly aligned
    /// on `tool_use`/`tool_result` boundaries (S-1), returning `(tokens_before, tokens_after)`.
    ///
    /// The first `keep_head` messages stay verbatim ahead of the summary, and superseded `Read`
    /// results in the tail are folded to one-line stubs before the tail is budgeted.
    pub fn apply_compaction_budgeted(
        &mut self,
        summary: String,
        keep_head: usize,
        tail_token_budget: u64,
        min_tail_messages: usize,
        max_tail_messages: usize,
    ) -> Result<(u64, u64)> {
        let tokens_before = self.effective_context_tokens();
        let n = self.active_messages.len();
        let keep_head = keep_head.min(n.saturating_sub(1));
        let mut tail_floor = keep_head;
        while tail_floor < n && is_compaction_summary_msg(&self.active_messages[tail_floor]) {
            tail_floor += 1;
        }
        let tail_candidates = n - tail_floor;
        let min_keep = min_tail_messages.min(tail_candidates);
        let max_keep = max_tail_messages.max(min_keep).min(tail_candidates);
        let superseded = superseded_read_results(&self.active_messages);

        let mut acc_tokens = 0u64;
        let mut keep = 0usize;
        for msg in self.active_messages[tail_floor..].iter().rev() {
            let mt = fold_superseded_reads(msg, &superseded)
                .map_or_else(|| msg.without_thinking(), |m| m.without_thinking())
                .estimated_tokens();
            if keep >= max_keep {
                break;
            }
            if keep >= min_keep && acc_tokens.saturating_add(mt) > tail_token_budget {
                break;
            }
            acc_tokens = acc_tokens.saturating_add(mt);
            keep += 1;
        }

        // Never compact to keep 100% of active messages when no prior summary was folded.
        let capped_keep = if tail_floor == keep_head && tail_candidates >= 1 {
            keep.min(tail_candidates - 1)
        } else {
            keep
        };
        self.apply_compaction_with_head(summary, keep_head, capped_keep, true)?;
        let tokens_after = self.effective_context_tokens();
        Ok((tokens_before, tokens_after))
    }

    /// Estimates the token size of `active_messages[start_index..]` after applying the same
    /// thinking-strip and superseded-`Read` folding that [`Self::apply_compaction_budgeted`] uses.
    pub fn estimate_tail_tokens(&self, start_index: usize) -> u64 {
        let start = start_index.min(self.active_messages.len());
        if start >= self.active_messages.len() {
            return 0;
        }
        let superseded = superseded_read_results(&self.active_messages);
        self.active_messages[start..]
            .iter()
            .map(|msg| {
                fold_superseded_reads(msg, &superseded)
                    .map_or_else(|| msg.without_thinking(), |m| m.without_thinking())
                    .estimated_tokens()
            })
            .fold(0u64, u64::saturating_add)
    }

    pub fn checkpoint_index(&self) -> Option<usize> {
        self.checkpoint_index
    }

    pub fn active_messages(&self) -> &[Arc<Message>] {
        &self.active_messages
    }

    pub fn entries(&self) -> &[SessionEntry] {
        &self.entries
    }

    pub fn last_activity_unix_ms(&self) -> Option<u64> {
        self.last_activity_unix_ms
    }

    pub fn turns_since_last_compaction(&self) -> Option<u64> {
        self.turns_since_last_compaction
    }

    /// Opportunistically prunes oversized stale `ToolResult` text blocks outside the last
    /// `keep_tail_count` messages when the caller has confirmed the provider's rolling prompt cache
    /// is already cold. Zero LLM calls, zero cache breaks, lossless JSONL durability.
    /// `Read` results superseded by a later edit or re-read of the same file are folded first.
    /// Returns the total byte reduction (`0` if reclaimable bytes `< min_reclaimable_bytes`).
    pub fn prune_cold_tool_results(
        &mut self,
        keep_tail_count: usize,
        min_bytes: usize,
        min_reclaimable_bytes: usize,
    ) -> Result<usize> {
        let cutoff = self.active_messages.len().saturating_sub(keep_tail_count);
        if cutoff == 0 {
            return Ok(0);
        }
        let superseded = superseded_read_results(&self.active_messages);
        let mut reclaimable = 0usize;
        for orig in &self.active_messages[..cutoff] {
            if let Some(pruned) = cold_prune_message(orig, &superseded, min_bytes) {
                reclaimable += tool_result_bytes(orig).saturating_sub(tool_result_bytes(&pruned));
            }
        }
        if reclaimable < min_reclaimable_bytes {
            return Ok(0);
        }

        let entry = SessionEntry::ColdPrune {
            id: uuid::Uuid::now_v7().to_string(),
            keep_tail_count,
            min_bytes,
            timestamp_unix_ms: now_unix_ms(),
            fold_superseded_reads: true,
        };
        self.append_entry(entry, true)?;
        Ok(reclaimable)
    }

    /// Current provider-calibrated scale factor (`1.0` before any provider usage observation).
    pub fn token_calibration_factor(&self) -> f64 {
        self.token_calibration
    }

    /// Persists a static-prefix transition into the JSONL log and strips thinking blocks from all
    /// prior active assistant messages in place (leaving message indices and raw JSONL entries
    /// intact). Replaying the log later restores the updated prefix hashes and stripped state even
    /// if the caller switches back to an earlier tool/web configuration.
    pub fn record_prefix_drift(
        &mut self,
        new_prefix_hash: &str,
        new_wire_prefix_hash: &str,
    ) -> Result<()> {
        let entry = SessionEntry::Custom {
            id: new_entry_id(),
            kind: PREFIX_DRIFT_CUSTOM_KIND.into(),
            data: serde_json::json!({
                "prefix_hash": new_prefix_hash,
                "wire_prefix_hash": new_wire_prefix_hash,
            }),
            timestamp_unix_ms: now_unix_ms(),
        };
        self.append_entry(entry, true)
    }

    /// Strips thinking blocks from the in-memory active history in place (never shifting message
    /// indices; wire adapters omit empty assistant messages).
    pub fn strip_active_thinking(&mut self) {
        if self.strip_thinking_from(0) {
            self.recompute_active_messages_est_tokens();
        }
    }

    fn strip_thinking_from(&mut self, start: usize) -> bool {
        let mut changed = false;
        for slot in self.active_messages.iter_mut().skip(start) {
            if slot.role == Role::Assistant && slot.has_signed_thinking() {
                changed = true;
                *slot = Arc::new(slot.without_thinking());
            }
        }
        changed
    }

    /// Resets provider-specific usage anchor and token-calibration EMA (called on model/provider
    /// switch so a previous provider's tokenizer scale never biases the new provider).
    pub fn reset_token_calibration(&mut self) {
        self.last_usage_anchor = None;
        self.prev_calib_sample = None;
        self.token_calibration = 1.0;
        self.token_calibration_samples = 0;
    }

    fn scale_estimate(&self, raw_tokens: u64) -> u64 {
        if raw_tokens == 0 || self.token_calibration_samples == 0 {
            return raw_tokens;
        }
        ((raw_tokens as f64) * self.token_calibration)
            .round()
            .max(1.0) as u64
    }

    fn raw_context_tokens_fast(&self) -> u64 {
        self.static_prefix_est_tokens
            .saturating_add(self.active_messages_est_tokens)
    }

    fn recompute_active_messages_est_tokens(&mut self) {
        // Rewriting the history invalidates both measurements tied to its previous prefix.
        self.last_usage_anchor = None;
        self.prev_calib_sample = None;
        self.active_messages_est_tokens = self
            .active_messages
            .iter()
            .map(|m| m.estimated_tokens())
            .sum();
    }

    fn observe_provider_calibration(&mut self, billed_tokens: u64) {
        let raw_est = self.raw_context_tokens_fast();
        let prev = self.prev_calib_sample;
        self.prev_calib_sample = Some((raw_est, billed_tokens));

        // Prefer turn-over-turn delta calibration (eliminates fixed per-request provider overhead!).
        // Fall back to absolute ratio only once context is substantial (`>= 2,000` estimated tokens).
        let sample_ratio = if let Some((prev_raw, prev_billed)) = prev
            && raw_est > prev_raw.saturating_add(300)
            && billed_tokens > prev_billed.saturating_add(150)
        {
            let d_raw = raw_est - prev_raw;
            let d_billed = billed_tokens - prev_billed;
            Some((d_billed as f64 / d_raw as f64).clamp(0.6, 2.0))
        } else if raw_est >= 2_000 && billed_tokens >= 500 {
            Some((billed_tokens as f64 / raw_est as f64).clamp(0.6, 2.0))
        } else {
            None
        };

        if let Some(ratio) = sample_ratio {
            if self.token_calibration_samples == 0 {
                // Blend conservatively from 1.0 on the first observation so one outlier never spikes.
                self.token_calibration = (0.5 + 0.5 * ratio).clamp(0.6, 2.0);
            } else {
                self.token_calibration =
                    (0.75 * self.token_calibration + 0.25 * ratio).clamp(0.6, 2.0);
            }
            self.token_calibration_samples = self.token_calibration_samples.saturating_add(1);
        }
    }

    pub fn tokens_since_checkpoint(&self) -> u64 {
        let start = self.checkpoint_index.map_or(0, |i| i + 1);
        let raw: u64 = self
            .active_messages
            .get(start..)
            .unwrap_or(&[])
            .iter()
            .map(|m| m.estimated_tokens())
            .sum();
        self.scale_estimate(raw)
    }

    /// True when the session holds a provider-reported input token measurement for the current
    /// message sequence (reset to `false` on compaction, rewind, or cold prune until the next turn).
    pub fn has_provider_usage_anchor(&self) -> bool {
        self.last_usage_anchor.is_some()
    }

    /// Provider-grounded context size estimate: uses the exact last provider-billed input token
    /// count plus calibrated estimates for any trailing messages added since that call.
    /// Automatically falls back to calibrated `project_context().estimated_tokens()` after
    /// compaction or rewind.
    pub fn effective_context_tokens(&self) -> u64 {
        if let Some((anchor, input_tokens)) = self.last_usage_anchor {
            let trailing = self.active_messages_est_tokens.saturating_sub(anchor);
            return input_tokens.saturating_add(self.scale_estimate(trailing));
        }
        self.scale_estimate(self.raw_context_tokens_fast())
    }

    pub fn project_context(&self) -> ProjectedContext {
        self.project_context_with_tools(self.tools.clone())
    }

    /// Projects a request with the active provider's tools instead of copying the header schemas.
    pub fn project_context_with_tools(&self, tools: Vec<ToolSpec>) -> ProjectedContext {
        ProjectedContext {
            static_system_prompt: self.static_system_prompt.clone(),
            tools,
            prefix_hash: self.prefix_hash.clone(),
            cache_key_id: self.cache_key_id.clone(),
            messages: self.active_messages.clone(),
            checkpoint_index: self.checkpoint_index,
        }
    }

    /// Disk-first unbuffered append: write complete line (+ optional `sync_data`) BEFORE mutating
    /// memory so no stale bytes are retained in a buffer after a failed flush.
    fn append_entry(&mut self, entry: SessionEntry, sync: bool) -> Result<()> {
        if let Some(ref mut f) = self.writer {
            let mut buf = serde_json::to_vec(&entry)?;
            buf.push(b'\n');
            f.write_all(&buf)?;
            if sync {
                carnot_core::fast_fsync(f)?;
            }
        }
        self.apply_in_memory(&entry);
        self.entries.push(entry);
        Ok(())
    }

    /// Infallible in-memory state transition (replayed identically during `load()`).
    fn apply_in_memory(&mut self, entry: &SessionEntry) {
        match entry {
            SessionEntry::Header {
                created_unix_ms, ..
            } => {
                self.last_activity_unix_ms = Some(*created_unix_ms);
            }
            SessionEntry::Usage {
                usage,
                timestamp_unix_ms,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                if let Some(n) = &mut self.turns_since_last_compaction {
                    *n = n.saturating_add(1);
                }
                let billed = usage.total_context_tokens();
                if billed > 0 {
                    self.observe_provider_calibration(billed);
                    self.last_usage_anchor = Some((self.active_messages_est_tokens, billed));
                }
            }
            SessionEntry::Message {
                id,
                message,
                timestamp_unix_ms,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                self.active_messages_est_tokens = self
                    .active_messages_est_tokens
                    .saturating_add(message.estimated_tokens());
                self.active_messages.push(Arc::new(message.clone()));
                self.last_message_id = Some(id.clone());
            }
            SessionEntry::Checkpoint {
                message_index,
                timestamp_unix_ms,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                if *message_index < self.active_messages.len() {
                    self.checkpoint_index = Some(*message_index);
                }
            }
            SessionEntry::Rewind {
                checkpoint_message_index,
                receipt_message,
                timestamp_unix_ms,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                let keep_len = (*checkpoint_message_index + 1).min(self.active_messages.len());
                self.active_messages.truncate(keep_len);
                self.active_messages.push(Arc::new(receipt_message.clone()));
                self.checkpoint_index = Some(self.active_messages.len() - 1);
                self.recompute_active_messages_est_tokens();
            }
            SessionEntry::Compaction {
                summary_message,
                kept_tail_count,
                strip_thinking_from_tail,
                timestamp_unix_ms,
                kept_head_count,
                fold_superseded_reads: fold_reads,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                let n = self.active_messages.len();
                let head_len = (*kept_head_count).min(n);
                let tail_start = n.saturating_sub(*kept_tail_count).max(head_len);
                let superseded = if *fold_reads {
                    superseded_read_results(&self.active_messages)
                } else {
                    HashMap::new()
                };
                let head: Vec<Arc<Message>> = self.active_messages[..head_len].to_vec();
                let tail: Vec<Arc<Message>> = self.active_messages[tail_start..]
                    .iter()
                    .filter(|m| !is_compaction_summary_msg(m))
                    .filter_map(|m| {
                        let folded = fold_superseded_reads(m, &superseded);
                        let m = folded.as_ref().unwrap_or(m);
                        let base = if *strip_thinking_from_tail {
                            m.without_thinking()
                        } else {
                            m.clone()
                        };
                        if base.content.is_empty() {
                            return None;
                        }
                        Some(Arc::new(trim_oversized_tail_blocks(base)))
                    })
                    .collect();
                self.active_messages = head;
                self.active_messages.push(Arc::new(summary_message.clone()));
                self.active_messages.extend(tail);
                self.checkpoint_index = Some(head_len);
                self.turns_since_last_compaction = Some(0);
                self.recompute_active_messages_est_tokens();
            }
            SessionEntry::ColdPrune {
                keep_tail_count,
                min_bytes,
                timestamp_unix_ms,
                fold_superseded_reads: fold_reads,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                let cutoff = self.active_messages.len().saturating_sub(*keep_tail_count);
                let superseded = if *fold_reads {
                    superseded_read_results(&self.active_messages)
                } else {
                    HashMap::new()
                };
                let mut first_mutated: Option<usize> = None;
                for (idx, slot) in self.active_messages[..cutoff].iter_mut().enumerate() {
                    if let Some(pruned) = cold_prune_message(slot, &superseded, *min_bytes) {
                        *slot = Arc::new(pruned);
                        if first_mutated.is_none() {
                            first_mutated = Some(idx);
                        }
                    }
                }
                // Signed thinking blocks downstream of any rewritten message are bound to the
                // pre-prune prefix; strip them (including in the kept tail) so replay never 400s.
                if let Some(start) = first_mutated {
                    self.strip_thinking_from(start);
                }
                self.recompute_active_messages_est_tokens();
            }
            SessionEntry::Custom {
                kind,
                data,
                timestamp_unix_ms,
                ..
            } => {
                self.last_activity_unix_ms = Some(*timestamp_unix_ms);
                if kind == PREFIX_DRIFT_CUSTOM_KIND {
                    if let Some(ph) = data.get("prefix_hash").and_then(serde_json::Value::as_str) {
                        self.prefix_hash = ph.to_string();
                    }
                    if let Some(wph) = data
                        .get("wire_prefix_hash")
                        .and_then(serde_json::Value::as_str)
                    {
                        self.wire_prefix_hash = Some(wph.to_string());
                    }
                    if self.strip_thinking_from(0) {
                        self.recompute_active_messages_est_tokens();
                    }
                }
            }
        }
    }
}

const FOLDED_READ_PREFIX: &str = "[folded superseded Read ";
const PRUNED_PREFIX: &str = "[pruned cold tool_result:";
const PREFIX_DRIFT_CUSTOM_KIND: &str = "carnot:prefix_drift";

/// True when a `Read` tool result contains self-contained file text rather than an unchanged
/// stub, a relative unified diff, a structural outline, a folded/pruned placeholder, or a
/// truncated partial window.
fn is_self_contained_read_result(text: &str) -> bool {
    let trimmed = text.trim_start();
    !trimmed.starts_with("[unchanged:")
        && !trimmed.starts_with("[changed since previous read")
        && !trimmed.starts_with("[outline:")
        && !trimmed.starts_with(FOLDED_READ_PREFIX)
        && !trimmed.starts_with(PRUNED_PREFIX)
        && !text.contains("\n[truncated: showing lines ")
        && !text.contains("[... directory outline truncated ...]")
        && !text.contains(" [... line truncated;")
}

fn is_compaction_summary_msg(msg: &Message) -> bool {
    msg.role == Role::User
        && matches!(
            msg.content.as_slice(),
            [carnot_core::ContentBlock::Text { text }]
                if text.trim_start().starts_with("[carnot:compaction ")
        )
}

fn tool_file_path(input: &serde_json::Value) -> Option<&str> {
    input
        .get("file_path")
        .or_else(|| input.get("path"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|p| !p.is_empty())
}

/// Maps the `tool_use_id` of every `Read` whose content a later succeeded call makes stale to its
/// path: a later succeeded `Edit`/`Write` of the file, a later succeeded self-contained full read,
/// or a later succeeded self-contained read of the same range/symbol/outline.
fn superseded_read_results(messages: &[Arc<Message>]) -> HashMap<String, String> {
    let mut succeeded_results: HashMap<&str, String> = HashMap::new();
    for msg in messages {
        if msg.role != Role::User {
            continue;
        }
        for block in &msg.content {
            if let carnot_core::ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error: false,
            } = block
            {
                let mut text = String::new();
                for tb in content {
                    if let carnot_core::ToolResultBlock::Text { text: t } = tb {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(t);
                    }
                }
                succeeded_results.insert(tool_use_id.as_str(), text);
            }
        }
    }

    let mut written_later: HashSet<&str> = HashSet::new();
    let mut fully_read_later: HashSet<&str> = HashSet::new();
    let mut ranges_read_later: HashSet<(&str, String)> = HashSet::new();
    let mut superseded = HashMap::new();
    for msg in messages.iter().rev() {
        if msg.role != Role::Assistant {
            continue;
        }
        for block in msg.content.iter().rev() {
            let carnot_core::ContentBlock::ToolUse {
                id, name, input, ..
            } = block
            else {
                continue;
            };
            let Some(result_text) = succeeded_results.get(id.as_str()) else {
                continue;
            };
            let Some(path) = tool_file_path(input) else {
                continue;
            };
            match name.as_str() {
                "Edit" | "Write" | "edit" | "write" => {
                    written_later.insert(path);
                }
                "Read" | "read" => {
                    let is_outline = input
                        .get("outline")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    let has_symbol = input
                        .get("symbol")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    let is_full_read = input.get("offset").is_none()
                        && input.get("limit").is_none()
                        && !is_outline
                        && !has_symbol;
                    let range = format!(
                        "{}:{}:{}:{}",
                        input.get("offset").unwrap_or(&serde_json::Value::Null),
                        input.get("limit").unwrap_or(&serde_json::Value::Null),
                        input.get("symbol").unwrap_or(&serde_json::Value::Null),
                        is_outline,
                    );
                    if written_later.contains(path)
                        || fully_read_later.contains(path)
                        || ranges_read_later.contains(&(path, range.clone()))
                    {
                        superseded.insert(id.clone(), path.to_string());
                    }
                    // Unchanged stubs, relative diffs, outlines, and truncated reads do not
                    // replace the file text of an earlier Read.
                    if is_self_contained_read_result(result_text) {
                        if is_full_read {
                            fully_read_later.insert(path);
                        }
                        ranges_read_later.insert((path, range));
                    }
                }
                _ => {}
            }
        }
    }
    superseded
}

/// Returns a copy of `msg` whose superseded `Read` results are one-line stubs, or `None`.
fn fold_superseded_reads(msg: &Message, superseded: &HashMap<String, String>) -> Option<Message> {
    if superseded.is_empty() || msg.role != Role::User {
        return None;
    }
    let mut out: Option<Message> = None;
    for (idx, block) in msg.content.iter().enumerate() {
        let carnot_core::ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error: false,
        } = block
        else {
            continue;
        };
        let Some(path) = superseded.get(tool_use_id) else {
            continue;
        };
        let already = matches!(
            content.as_slice(),
            [carnot_core::ToolResultBlock::Text { text }] if text.starts_with(FOLDED_READ_PREFIX)
        );
        if already {
            continue;
        }
        let m = out.get_or_insert_with(|| msg.clone());
        if let carnot_core::ContentBlock::ToolResult { content, .. } = &mut m.content[idx] {
            *content = vec![carnot_core::ToolResultBlock::text(format!(
                "{FOLDED_READ_PREFIX}{path}]"
            ))];
        }
    }
    out
}

/// Folds superseded reads, then stubs oversized tool results; `None` when nothing changes.
fn cold_prune_message(
    msg: &Message,
    superseded: &HashMap<String, String>,
    min_bytes: usize,
) -> Option<Message> {
    let folded = fold_superseded_reads(msg, superseded);
    let base = folded.as_ref().unwrap_or(msg);
    let needs_prune = base.content.iter().any(|block| {
        matches!(
            block,
            carnot_core::ContentBlock::ToolResult { content, .. }
                if content.iter().any(|tb| match tb {
                    carnot_core::ToolResultBlock::Text { text } => {
                        text.len() >= min_bytes && !text.starts_with(PRUNED_PREFIX)
                    }
                    carnot_core::ToolResultBlock::Image { data_base64, .. } => {
                        data_base64.len() >= min_bytes
                    }
                })
        )
    });
    if !needs_prune {
        return folded;
    }
    let mut pruned = base.clone();
    for block in &mut pruned.content {
        if let carnot_core::ContentBlock::ToolResult { content, .. } = block {
            for tb in content.iter_mut() {
                match tb {
                    carnot_core::ToolResultBlock::Text { text }
                        if text.len() >= min_bytes && !text.starts_with(PRUNED_PREFIX) =>
                    {
                        *text = build_cold_prune_stub(text);
                    }
                    carnot_core::ToolResultBlock::Image {
                        media_type,
                        data_base64,
                    } if data_base64.len() >= min_bytes => {
                        *tb = carnot_core::ToolResultBlock::text(format!(
                            "{PRUNED_PREFIX} {} B image ({media_type}; preserved in session JSONL; re-read if needed)]",
                            data_base64.len()
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Some(pruned)
}

fn tool_result_bytes(msg: &Message) -> usize {
    msg.content
        .iter()
        .map(|block| match block {
            carnot_core::ContentBlock::ToolResult { content, .. } => content
                .iter()
                .map(|tb| match tb {
                    carnot_core::ToolResultBlock::Text { text } => text.len(),
                    carnot_core::ToolResultBlock::Image { data_base64, .. } => data_base64.len(),
                })
                .sum(),
            _ => 0,
        })
        .sum()
}

fn extract_cas_handle(text: &str) -> Option<&str> {
    let idx = text.find(".carnot/h/")?;
    let rest = &text[idx..];
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_')))
        .unwrap_or(rest.len());
    let candidate = &rest[..end];
    if candidate.len() > ".carnot/h/".len() {
        Some(candidate)
    } else {
        None
    }
}

fn build_cold_prune_stub(text: &str) -> String {
    if let Some(handle) = extract_cas_handle(text) {
        format!(
            "[pruned cold tool_result: {} B — inspect archived handle {handle} or re-read if needed]",
            text.len()
        )
    } else {
        format!(
            "[pruned cold tool_result: {} B (full output preserved in session JSONL; re-run or re-read if needed)]",
            text.len()
        )
    }
}

/// Deterministic safety cap for gigantic individual `ToolResult` blocks preserved in a compacted
/// tail (>32 KiB -> 12 KiB head + 12 KiB tail) so emergency compaction can never re-overflow.
fn trim_oversized_tail_blocks(mut msg: Message) -> Message {
    const MAX_TAIL_RESULT_BYTES: usize = 32_768;
    const KEEP_EDGE_BYTES: usize = 12_288;
    for block in &mut msg.content {
        if let carnot_core::ContentBlock::ToolResult { content, .. } = block {
            for tb in content.iter_mut() {
                if let carnot_core::ToolResultBlock::Text { text } = tb
                    && text.len() > MAX_TAIL_RESULT_BYTES
                {
                    let head = carnot_core::clip_utf8(text, KEEP_EDGE_BYTES);
                    let tail = carnot_core::clip_utf8_tail(text, KEEP_EDGE_BYTES);
                    let omitted = text.len() - head.len() - tail.len();
                    *text = format!(
                        "{head}\n[... {omitted} bytes trimmed during compaction; full trace preserved in session JSONL ...]\n{tail}"
                    );
                }
            }
        }
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_core::{ContentBlock, ToolResultBlock};

    fn test_session(path: Option<&Path>, model: &str) -> SessionStore {
        SessionStore::create(path, model.into(), "STATIC".into(), vec![]).expect("create")
    }

    fn push_tool_turn(
        session: &mut SessionStore,
        id: &str,
        name: &str,
        input: serde_json::Value,
        text: String,
    ) {
        session
            .push_message(tool_call(id, name, input))
            .expect("tool call");
        session
            .push_message(tool_reply(id, text))
            .expect("tool reply");
    }

    #[test]
    fn compaction_never_leaves_orphan_tool_result_and_strips_thinking() {
        let mut s = test_session(None, "claude-opus-5-5");
        s.push_message(Message::user_text("task")).expect("u0");
        s.push_message(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "secret".into(),
                    signature: Some("sig123".into()),
                    origin: None,
                },
                ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "Read".into(),
                    input: serde_json::json!({"file_path": "a.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
            ],
        })
        .expect("a1");
        s.push_message(tool_reply("t1", "ok")).expect("u1");

        // Request keeping only 1 tail message (would strand tool_result!); S-1 pulls in assistant(tool_use) too!
        s.apply_compaction("summary".into(), 1).expect("compact");
        let msgs = s.active_messages();
        assert_eq!(msgs.len(), 3);
        assert!(msgs[1].has_tool_use());
        assert!(
            !msgs[1].has_signed_thinking(),
            "S-2: thinking must be stripped on compaction"
        );
        assert!(msgs[2].has_tool_result());
    }

    #[test]
    fn a_message_needs_an_id_to_be_journaled_under() {
        let mut s = test_session(None, "claude-opus-5-5");
        assert!(
            s.push_message_with_id(Message::user_text("task"), String::new())
                .is_err()
        );
        assert_eq!(s.active_messages().len(), 0);
        s.push_message_with_id(Message::user_text("task"), new_entry_id())
            .expect("an id");
        assert_eq!(s.active_messages().len(), 1);
    }

    #[test]
    fn load_recovers_from_crash_truncated_last_line() {
        let dir = std::env::temp_dir().join(format!("carnot-crash-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "claude-opus-5-5");
        s.push_message(Message::user_text("hello")).expect("u0");
        let path = s.path.clone().expect("path");
        drop(s);

        // Simulate a mid-write crash appending partial JSON
        let mut f = OpenOptions::new().append(true).open(&path).expect("open");
        write!(f, "{{\"entry_type\":\"message\",\"broken").expect("corrupt");

        let mut recovered = SessionStore::load(&path).expect("recover");
        assert_eq!(recovered.active_messages().len(), 1);
        assert_eq!(recovered.active_messages()[0].text_concat(), "hello");

        // Appending after crash recovery and reloading a second time must succeed.
        recovered
            .push_message(Message::assistant_text("after-crash"))
            .expect("append post-crash");
        let reloaded = SessionStore::load(&path).expect("reload after post-crash append");
        assert_eq!(reloaded.active_messages().len(), 2);
        assert_eq!(reloaded.active_messages()[1].text_concat(), "after-crash");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rewind_refuses_to_drop_steering_text_mixed_with_tool_result() {
        let mut s = test_session(None, "claude-opus-5-5");
        s.push_message(Message::user_text("start")).expect("u0");
        s.mark_checkpoint("cp0").expect("cp");
        s.push_message(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "c1".into(),
                    content: vec![ToolResultBlock::text("ok")],
                    is_error: false,
                },
                ContentBlock::Text {
                    text: "also change X".into(),
                },
            ],
        })
        .expect("steer");
        assert!(s.apply_rewind(0, 20_000, 0.2, "receipt".into()).is_err());
    }

    #[test]
    fn budgeted_compaction_caps_oversized_tail_and_preserves_pairs() {
        let mut s = test_session(None, "claude-opus-5-5");
        s.push_message(Message::user_text("initial")).expect("u0");
        for i in 0..5 {
            let big = if i == 4 {
                "X".repeat(60_000)
            } else {
                format!("small-{i}")
            };
            push_tool_turn(
                &mut s,
                &format!("c{i}"),
                "Bash",
                serde_json::json!({"command": "echo ok"}),
                big,
            );
        }

        let (before, after) = s
            .apply_compaction_budgeted("HANDOFF".into(), 0, 2_000, 2, 6)
            .expect("budgeted");
        assert!(after < before, "expected token drop: {before} -> {after}");
        let msgs = s.active_messages();
        assert_eq!(msgs[0].text_concat(), "HANDOFF");
        assert!(
            msgs[1].has_tool_use(),
            "must never start tail on tool_result"
        );
        // Verify oversized 60 KiB tail block was trimmed safely
        let last_json = serde_json::to_string(msgs.last().expect("last").as_ref()).expect("ser");
        assert!(last_json.contains("bytes trimmed during compaction"));
        assert!(last_json.len() < 32_000);
    }

    #[test]
    fn compaction_with_zero_tail_never_panics() {
        let mut s = test_session(None, "claude-sonnet-5-5");
        s.push_message(Message::user_text("initial")).expect("u0");
        s.push_message(Message::assistant_text("reply"))
            .expect("a0");
        s.push_message(tool_reply("c1", "X".repeat(50_000)))
            .expect("tr");

        let (before, after) = s
            .apply_compaction_budgeted("DENSE HANDOFF".into(), 0, 4_000, 0, 6)
            .expect("zero-tail compaction must not panic");
        assert!(after < before, "expected drop: {before} -> {after}");
        assert_eq!(s.active_messages().len(), 1);
        assert_eq!(s.active_messages()[0].text_concat(), "DENSE HANDOFF");
    }

    #[test]
    fn effective_context_tokens_uses_provider_usage_and_resets_on_compaction() {
        let mut s = test_session(None, "claude-sonnet-5-5");
        s.push_message(Message::user_text("short prompt"))
            .expect("u0");
        // Provider reports 50_000 actual billed input tokens (e.g. dense JSON/CJK/PDF)
        s.record_usage(
            1,
            Usage {
                input_tokens: 100,
                cache_read_tokens: 49_900,
                ..Default::default()
            },
        )
        .expect("usage");
        assert_eq!(s.effective_context_tokens(), 50_000);

        // Appending a trailing assistant reply adds its estimate on top of 50_000
        let reply = Message::assistant_text("A".repeat(400));
        let reply_est = reply.estimated_tokens();
        s.push_message(reply).expect("a0");
        assert_eq!(s.effective_context_tokens(), 50_000 + reply_est);

        // Compaction invalidates the stale pre-compaction Usage anchor immediately
        let (before, after) = s
            .apply_compaction_budgeted("COMPACT".into(), 0, 4_000, 0, 4)
            .expect("compact");
        assert_eq!(before, 50_000 + reply_est);
        assert!(
            after < 500,
            "post-compaction must not reuse stale 50k usage: {after}"
        );
    }

    #[test]
    fn cold_prune_shrinks_stale_tool_results_preserves_handles_and_replays_from_jsonl() {
        let dir = std::env::temp_dir().join(format!("carnot-coldprune-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "claude-sonnet-5-5");
        let path = s.path.clone().expect("path");

        s.push_message(Message::user_text("goal")).expect("u0");
        // Old bulky tool result WITH a CAS handle pointer
        s.push_message(tool_reply(
            "old1",
            format!(
                "{}\n[spilled to .carnot/h/abcdef123456.txt]",
                "L".repeat(30_000)
            ),
        ))
        .expect("old tr");
        // Recent tail (4 messages) that must remain verbatim
        for i in 0..4 {
            s.push_message(tool_reply(&format!("recent{i}"), "R".repeat(5_000)))
                .expect("recent");
        }

        let reclaimed = s.prune_cold_tool_results(4, 2_000, 10_000).expect("prune");
        assert!(reclaimed > 25_000, "reclaimed={reclaimed}");

        // Second call immediately after must be a no-op (already pruned!)
        let second = s.prune_cold_tool_results(4, 2_000, 1_000).expect("prune2");
        assert_eq!(second, 0);

        // Verify persisted JSONL replays identically on reload
        let reloaded = SessionStore::load(&path).expect("reload");
        let old_json = serde_json::to_string(reloaded.active_messages()[1].as_ref()).expect("ser");
        assert!(old_json.contains("[pruned cold tool_result:"));
        assert!(old_json.contains(".carnot/h/abcdef123456.txt"));
        let recent_json =
            serde_json::to_string(reloaded.active_messages()[5].as_ref()).expect("ser");
        assert!(recent_json.len() > 5_000, "recent tail must remain intact");

        let _ = fs::remove_dir_all(&dir);
    }

    fn tool_call(id: &str, name: &str, input: serde_json::Value) -> Message {
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolUse {
                id: id.into(),
                name: name.into(),
                input,
                invalid_json: None,
                provider_meta: None,
                origin: None,
            }],
        }
    }

    fn tool_reply(id: &str, text: impl Into<String>) -> Message {
        Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: id.into(),
                content: vec![ToolResultBlock::text(text)],
                is_error: false,
            }],
        }
    }

    fn result_text(msg: &Message) -> String {
        match msg.content.first() {
            Some(ContentBlock::ToolResult { content, .. }) => match content.first() {
                Some(ToolResultBlock::Text { text }) => text.clone(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    }

    #[test]
    fn compaction_keeps_turn1_head_and_folds_superseded_reads_across_replay() {
        let dir = std::env::temp_dir().join(format!("carnot-head-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "m");
        let path = s.path.clone().expect("path");
        s.push_message(Message::user_text(
            "[workspace-facts]\nAGENTS.md rules\n\ngoal",
        ))
        .expect("turn1");
        for i in 0..4 {
            s.push_message(Message::assistant_text(format!("old {i}")))
                .expect("a");
            s.push_message(Message::user_text(format!("old user {i}")))
                .expect("u");
        }
        s.push_message(tool_call(
            "r1",
            "Read",
            serde_json::json!({"file_path": "src/a.rs"}),
        ))
        .expect("read");
        s.push_message(tool_reply("r1", "A".repeat(4_000)))
            .expect("read result");
        s.push_message(tool_call(
            "e1",
            "Edit",
            serde_json::json!({"file_path": "src/a.rs", "old_string": "x", "new_string": "y"}),
        ))
        .expect("edit");
        s.push_message(tool_reply("e1", "edited"))
            .expect("edit result");

        s.apply_compaction_budgeted("[carnot:compaction mode=soft]".into(), 1, 50_000, 2, 4)
            .expect("compact");

        for store in [&s, &SessionStore::load(&path).expect("reload")] {
            let msgs = store.active_messages();
            assert!(
                msgs[0].text_concat().starts_with("[workspace-facts]"),
                "turn-1 context must stay first"
            );
            assert!(msgs[1].text_concat().starts_with("[carnot:compaction"));
            assert_eq!(store.checkpoint_index(), Some(1));
            assert_eq!(msgs.len(), 6, "head + summary + 4 tail messages");
            assert_eq!(result_text(&msgs[3]), "[folded superseded Read src/a.rs]");
            assert_eq!(result_text(&msgs[5]), "edited");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_prune_folds_superseded_reads_before_truncating_live_ones() {
        let mut s = test_session(None, "m");
        s.push_message(Message::user_text("goal")).expect("goal");
        s.push_message(tool_call(
            "r1",
            "Read",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("read1");
        s.push_message(tool_reply("r1", "old".repeat(100)))
            .expect("res1");
        s.push_message(tool_call(
            "r2",
            "Read",
            serde_json::json!({"file_path": "b.rs", "offset": 10, "limit": 5}),
        ))
        .expect("read2");
        s.push_message(tool_reply("r2", "partial")).expect("res2");
        s.push_message(tool_call(
            "r3",
            "Read",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("read3");
        s.push_message(tool_reply("r3", "new".repeat(100)))
            .expect("res3");
        for i in 0..4 {
            s.push_message(Message::assistant_text(format!("tail {i}")))
                .expect("tail");
        }

        let reclaimed = s.prune_cold_tool_results(4, 100_000, 1).expect("prune");
        assert!(reclaimed > 250, "reclaimed={reclaimed}");
        let msgs = s.active_messages();
        assert_eq!(result_text(&msgs[2]), "[folded superseded Read a.rs]");
        assert_eq!(
            result_text(&msgs[4]),
            "partial",
            "a ranged read is not superseded"
        );
        assert_eq!(
            result_text(&msgs[6]),
            "new".repeat(100),
            "the latest read stays"
        );
    }

    #[test]
    fn repair_dangling_tool_uses_pairs_uncompleted_calls_and_is_idempotent() {
        let dir = std::env::temp_dir().join(format!("carnot-repair-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "claude-sonnet-5-5");
        let path = s.path.clone().expect("path");

        s.push_message(Message::user_text("run tool")).expect("u0");
        s.push_message(tool_call(
            "call-crash-1",
            "Bash",
            serde_json::json!({"command": "echo hi"}),
        ))
        .expect("a0");

        let mut reloaded = SessionStore::load(&path).expect("reload");
        assert_eq!(reloaded.repair_dangling_tool_uses().expect("repair"), 1);
        assert_eq!(reloaded.repair_dangling_tool_uses().expect("idempotent"), 0);
        let last = reloaded.active_messages().last().expect("last");
        assert_eq!(last.role, Role::User);
        assert!(last.has_tool_result());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn content_aware_estimator_weights_json_code_and_cjk_higher_than_ascii_prose() {
        let prose = "the quick brown fox jumps over the lazy dog again and again ";
        let json_dense = "{\"a\":1,\"b\":[2,3,4],\"c\":{\"x\":9,\"y\":0},\"d\":[1,2,3,4,5]}";
        let cjk = "你好世界测试数据代码性能分析和上下文预算评估模型";

        let prose_per_byte = carnot_core::estimate_text_tokens(prose) as f64 / prose.len() as f64;
        let json_per_byte =
            carnot_core::estimate_text_tokens(json_dense) as f64 / json_dense.len() as f64;
        let cjk_per_byte = carnot_core::estimate_text_tokens(cjk) as f64 / cjk.len() as f64;

        assert!(
            json_per_byte > prose_per_byte * 1.3,
            "dense JSON must estimate higher tok/byte than prose: json={json_per_byte:.3} prose={prose_per_byte:.3}"
        );
        assert!(
            cjk_per_byte > json_per_byte,
            "CJK UTF-8 must estimate higher tok/byte than JSON: cjk={cjk_per_byte:.3} json={json_per_byte:.3}"
        );
    }

    #[test]
    fn provider_usage_calibrates_trailing_and_post_compaction_estimates() {
        let dir = std::env::temp_dir().join(format!("carnot-cal-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let mut s = SessionStore::create(
            Some(&dir),
            "claude-sonnet-5-5".into(),
            "STATIC SYSTEM PROMPT".into(),
            vec![],
        )
        .expect("create");
        let path = s.path.clone().expect("path");
        s.push_message(Message::user_text("a ".repeat(400)))
            .expect("u0");
        let raw_t1 = s.project_context().estimated_tokens();
        assert!(raw_t1 >= 150, "expected >=150 raw est, got {raw_t1}");

        // Turn 1: tiny context with large fixed provider overhead (+500 tok) must NOT bias calibration!
        let fixed_overhead = 500u64;
        let billed_t1 = fixed_overhead + (raw_t1 as f64 * 1.5).round() as u64;
        s.record_usage(
            1,
            Usage {
                input_tokens: billed_t1,
                ..Default::default()
            },
        )
        .expect("usage 1");
        assert!(
            (s.token_calibration_factor() - 1.0).abs() < 1e-6,
            "tiny Turn 1 with fixed provider overhead must not skew calibration, got {}",
            s.token_calibration_factor()
        );

        // Turns 2..5: delta-based calibration learns ~1.5x cleanly despite the constant +500 overhead!
        let mut prev_raw = raw_t1;
        let mut prev_billed = billed_t1;
        for turn in 2..=6u64 {
            s.push_message(Message::user_text("delta payload ".repeat(180)))
                .expect("push delta");
            let raw_now = s.project_context().estimated_tokens();
            let d_raw = raw_now - prev_raw;
            let billed_now = prev_billed + (d_raw as f64 * 1.5).round() as u64;
            s.record_usage(
                turn,
                Usage {
                    input_tokens: billed_now,
                    ..Default::default()
                },
            )
            .expect("usage delta");
            prev_raw = raw_now;
            prev_billed = billed_now;
        }
        assert!(
            (s.token_calibration_factor() - 1.5).abs() < 0.15,
            "delta calibration should converge toward ~1.5x, got {}",
            s.token_calibration_factor()
        );

        // Reloading from JSONL preserves calibration identically in O(N).
        let mut reloaded = SessionStore::load(&path).expect("reload");
        assert!(
            (reloaded.token_calibration_factor() - s.token_calibration_factor()).abs() < 1e-6,
            "reloaded calibration must match"
        );

        // Switching model/provider resets calibration cleanly back to 1.0.
        reloaded.reset_token_calibration();
        assert!(
            (reloaded.token_calibration_factor() - 1.0).abs() < 1e-6,
            "reset must restore 1.0 calibration"
        );
        assert!(
            !reloaded.has_provider_usage_anchor(),
            "reset must clear provider usage anchor"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_prune_strips_downstream_thinking_blocks_including_after_reload() {
        let dir = std::env::temp_dir().join(format!("carnot-cold-think-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "m");
        let path = s.path.clone().expect("path");
        s.push_message(Message::user_text("goal")).expect("goal");
        s.push_message(tool_call(
            "r1",
            "Read",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("r1");
        s.push_message(tool_reply("r1", "A".repeat(4_000)))
            .expect("res1");
        s.push_message(tool_call(
            "e1",
            "Edit",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("e1");
        s.push_message(tool_reply("e1", "edited")).expect("res2");
        // Kept-tail assistant turn carrying signed thinking + redacted_thinking downstream of r1.
        s.push_message(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "deep thought".into(),
                    signature: Some("sig-1".into()),
                    origin: None,
                },
                ContentBlock::Opaque {
                    raw: serde_json::json!({"type": "redacted_thinking", "data": "xyz"}),
                    origin: None,
                },
                ContentBlock::Text {
                    text: "final answer".into(),
                },
            ],
        })
        .expect("tail assistant");

        let reclaimed = s.prune_cold_tool_results(2, 100_000, 1).expect("prune");
        assert!(reclaimed > 3_000);
        for store in [&s, &SessionStore::load(&path).expect("reload")] {
            assert!(
                store
                    .active_messages()
                    .iter()
                    .all(|m| !m.has_signed_thinking()),
                "all downstream thinking/redacted_thinking blocks must be stripped after ColdPrune"
            );
            assert_eq!(
                store.active_messages().last().map(|m| m.text_concat()),
                Some("final answer".into())
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn superseded_read_ignores_failed_edits_and_partial_symbol_or_outline_reads() {
        let mut s = test_session(None, "m");
        s.push_message(Message::user_text("goal")).expect("goal");
        s.push_message(tool_call(
            "r1",
            "Read",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("r1");
        s.push_message(tool_reply("r1", "full content A".repeat(40)))
            .expect("res1");
        // A failed Edit must NOT supersede r1.
        s.push_message(tool_call(
            "e_fail",
            "Edit",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("e_fail");
        s.push_message(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "e_fail".into(),
                content: vec![ToolResultBlock::text("old_string not found")],
                is_error: true,
            }],
        })
        .expect("e_fail_res");
        // An outline Read and a symbol Read must NOT supersede the earlier full Read.
        s.push_message(tool_call(
            "r_outline",
            "Read",
            serde_json::json!({"file_path": "a.rs", "outline": true}),
        ))
        .expect("r_outline");
        s.push_message(tool_reply("r_outline", "fn foo()"))
            .expect("r_outline_res");
        s.push_message(tool_call(
            "r_sym",
            "Read",
            serde_json::json!({"file_path": "a.rs", "symbol": "foo"}),
        ))
        .expect("r_sym");
        s.push_message(tool_reply("r_sym", "fn foo() {}"))
            .expect("r_sym_res");
        s.push_message(Message::assistant_text("tail 1"))
            .expect("t1");
        s.push_message(Message::assistant_text("tail 2"))
            .expect("t2");

        let reclaimed = s.prune_cold_tool_results(2, 100_000, 1).expect("prune");
        assert_eq!(reclaimed, 0, "no read was validly superseded");
        assert_eq!(
            result_text(&s.active_messages()[2]),
            "full content A".repeat(40)
        );
    }

    #[test]
    fn short_compaction_folds_single_reply_and_never_stacks_prior_summaries() {
        let dir = std::env::temp_dir().join(format!("carnot-short-cmp-{}", uuid::Uuid::new_v4()));
        let mut s = test_session(Some(&dir), "m");
        let path = s.path.clone().expect("path");
        s.push_message(Message::user_text("[workspace-facts]\n\ngoal"))
            .expect("head");
        s.push_message(Message::assistant_text("single reply"))
            .expect("reply1");

        // Case 1: `[head, reply]` with keep_head=1 folds `reply` instead of keeping 100%.
        s.apply_compaction_budgeted(
            "[carnot:compaction mode=manual] first".into(),
            1,
            50_000,
            2,
            6,
        )
        .expect("compact 1");
        assert_eq!(s.active_messages().len(), 2);
        assert!(
            s.active_messages()[0]
                .text_concat()
                .starts_with("[workspace-facts]")
        );
        assert!(s.active_messages()[1].text_concat().contains("first"));

        // Case 2: `[head, prev_summary, reply]` replaces `prev_summary` without stacking it.
        s.push_message(Message::assistant_text("reply after first compaction"))
            .expect("reply2");
        s.apply_compaction_budgeted(
            "[carnot:compaction mode=manual] second".into(),
            1,
            50_000,
            2,
            6,
        )
        .expect("compact 2");
        for store in [&s, &SessionStore::load(&path).expect("reload")] {
            let msgs = store.active_messages();
            let summaries: Vec<_> = msgs
                .iter()
                .filter(|m| m.text_concat().starts_with("[carnot:compaction "))
                .collect();
            assert_eq!(
                summaries.len(),
                1,
                "prior summary must never stack: {msgs:?}"
            );
            assert!(summaries[0].text_concat().contains("second"));
            assert!(msgs[0].text_concat().starts_with("[workspace-facts]"));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn superseded_read_never_folds_when_later_read_is_unchanged_diff_or_truncated() {
        let mut s = test_session(None, "m");
        s.push_message(Message::user_text("goal")).expect("goal");
        // Original full reads for three distinct files.
        for (id, file) in [("r_a", "a.rs"), ("r_b", "b.rs"), ("r_c", "c.rs")] {
            s.push_message(tool_call(
                id,
                "Read",
                serde_json::json!({"file_path": file}),
            ))
            .expect("call");
            s.push_message(tool_reply(
                id,
                format!("full contents of {file}\n").repeat(30),
            ))
            .expect("res");
        }
        // Later non-self-contained reads: unchanged stub, unified diff, and truncated slice.
        s.push_message(tool_call(
            "r_a2",
            "Read",
            serde_json::json!({"file_path": "a.rs"}),
        ))
        .expect("call");
        s.push_message(tool_reply(
            "r_a2",
            "[unchanged: a.rs lines 1-30 identical to previous read]",
        ))
        .expect("res");
        s.push_message(tool_call(
            "r_b2",
            "Read",
            serde_json::json!({"file_path": "b.rs"}),
        ))
        .expect("call");
        s.push_message(tool_reply(
            "r_b2",
            "[changed since previous read — unified diff for b.rs lines 1-30]\n@@ -1 +1 @@",
        ))
        .expect("res");
        s.push_message(tool_call(
            "r_c2",
            "Read",
            serde_json::json!({"file_path": "c.rs"}),
        ))
        .expect("call");
        s.push_message(tool_reply(
            "r_c2",
            "1\thead\n[truncated: showing lines 1-1 of 500; pass offset=2 to read further]",
        ))
        .expect("res");
        s.push_message(Message::assistant_text("tail 1"))
            .expect("t1");
        s.push_message(Message::assistant_text("tail 2"))
            .expect("t2");

        let reclaimed = s.prune_cold_tool_results(2, 100_000, 1).expect("prune");
        assert_eq!(
            reclaimed, 0,
            "stub/diff/truncated reads must never fold the original full read"
        );
        assert!(result_text(&s.active_messages()[2]).starts_with("full contents of a.rs"));
        assert!(result_text(&s.active_messages()[4]).starts_with("full contents of b.rs"));
        assert!(result_text(&s.active_messages()[6]).starts_with("full contents of c.rs"));
    }

    #[test]
    fn prefix_drift_persists_thinking_strip_without_shifting_checkpoint_indices() {
        let dir = std::env::temp_dir().join(format!("carnot-drift-idx-{}", uuid::Uuid::new_v4()));
        let mut s = SessionStore::create_with_wire_prefix(
            Some(&dir),
            None,
            "m".into(),
            "STATIC".into(),
            vec![],
            "wire-h1".into(),
        )
        .expect("create");
        let path = s.path.clone().expect("path");
        s.push_message(Message::user_text("u0")).expect("u0");
        // Thinking-only assistant message (becomes empty after strip).
        s.push_message(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Thinking {
                thinking: "only thinking".into(),
                signature: Some("sig-h1".into()),
                origin: None,
            }],
        })
        .expect("a0");
        s.push_message(Message::user_text("u1")).expect("u1");
        let cp = s.mark_checkpoint("after-u1").expect("cp");
        assert_eq!(cp, Some(2));

        // Transition H1 -> H2: thinking is stripped in place without shifting index 2.
        s.record_prefix_drift("tools-h2", "wire-h2")
            .expect("drift h2");
        assert_eq!(s.active_messages().len(), 3);
        assert_eq!(s.checkpoint_index(), Some(2));
        assert!(s.active_messages().iter().all(|m| !m.has_signed_thinking()));

        // New message under H2 carries a signature bound to H2, followed by a checkpoint at index 3.
        s.push_message(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "h2 thought".into(),
                    signature: Some("sig-h2".into()),
                    origin: None,
                },
                ContentBlock::Text {
                    text: "reply h2".into(),
                },
            ],
        })
        .expect("a1");
        assert_eq!(s.mark_checkpoint("after-h2").expect("cp2"), Some(3));

        // Reload from JSONL: H1 signature stays stripped, H2 signature is active, checkpoint is 3.
        let mut reloaded = SessionStore::load(&path).expect("reload");
        assert_eq!(reloaded.wire_prefix_hash.as_deref(), Some("wire-h2"));
        assert_eq!(reloaded.active_messages().len(), 4);
        assert_eq!(reloaded.checkpoint_index(), Some(3));
        assert!(!reloaded.active_messages()[1].has_signed_thinking());
        assert!(reloaded.active_messages()[3].has_signed_thinking());

        // Switching back H2 -> H1 records drift and strips the intermediate H2 signature too.
        reloaded
            .record_prefix_drift("tools-h1", "wire-h1")
            .expect("drift back");
        let final_reload = SessionStore::load(&path).expect("reload2");
        assert_eq!(final_reload.wire_prefix_hash.as_deref(), Some("wire-h1"));
        assert_eq!(final_reload.active_messages().len(), 4);
        assert_eq!(final_reload.checkpoint_index(), Some(3));
        assert!(
            final_reload
                .active_messages()
                .iter()
                .all(|m| !m.has_signed_thinking())
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_prune_shrinks_stale_images_and_replays_from_jsonl() {
        let dir = std::env::temp_dir().join(format!("carnot-cold-img-{}", uuid::Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("mkdir");
        let mut s = test_session(Some(&dir), "claude-opus-5-6");
        let path = s.path.as_ref().expect("session path").clone();

        let big_img = "A".repeat(40_000);
        let tail_img = "B".repeat(40_000);

        s.push_message(Message::user_text("inspect screenshots"))
            .expect("u0");
        s.push_message(tool_call(
            "t1",
            "Read",
            serde_json::json!({"file_path": "old.png"}),
        ))
        .expect("a1");
        s.push_message(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                content: vec![
                    ToolResultBlock::text("[image: old.png (image/png, 30000 bytes)]"),
                    ToolResultBlock::Image {
                        media_type: "image/png".into(),
                        data_base64: big_img,
                    },
                ],
                is_error: false,
            }],
        })
        .expect("tr1");
        s.push_message(Message::assistant_text("looks old"))
            .expect("a2");
        s.push_message(tool_call(
            "t2",
            "Read",
            serde_json::json!({"file_path": "recent.png"}),
        ))
        .expect("a3");
        s.push_message(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "t2".into(),
                content: vec![
                    ToolResultBlock::text("[image: recent.png (image/png, 30000 bytes)]"),
                    ToolResultBlock::Image {
                        media_type: "image/png".into(),
                        data_base64: tail_img.clone(),
                    },
                ],
                is_error: false,
            }],
        })
        .expect("tr2");

        let reclaimed = s.prune_cold_tool_results(2, 2_000, 10_000).expect("prune");
        assert!(
            reclaimed > 35_000,
            "expected image bytes reclaimed, got {reclaimed}"
        );
        assert_eq!(
            s.prune_cold_tool_results(2, 2_000, 1_000).expect("prune2"),
            0
        );

        let check = |msgs: &[Arc<Message>]| {
            // Cold image outside tail was replaced by a pruned text stub.
            let ContentBlock::ToolResult { content, .. } = &msgs[2].content[0] else {
                panic!("expected old tool result");
            };
            assert!(
                content
                    .iter()
                    .all(|b| matches!(b, ToolResultBlock::Text { .. })),
                "cold image block should be replaced with text stub"
            );
            assert!(
                content.iter().any(|b| matches!(b, ToolResultBlock::Text { text } if text.starts_with(PRUNED_PREFIX) && text.contains("image/png"))),
                "expected pruned image stub, got {content:?}"
            );
            // Recent image inside keep_tail_count remains intact.
            let ContentBlock::ToolResult {
                content: recent, ..
            } = &msgs[5].content[0]
            else {
                panic!("expected recent tool result");
            };
            assert!(
                recent.iter().any(|b| matches!(b, ToolResultBlock::Image { data_base64, .. } if data_base64 == &tail_img)),
                "recent tail image should stay intact"
            );
        };
        check(s.active_messages());
        let reloaded = SessionStore::load(&path).expect("reload");
        check(reloaded.active_messages());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn turns_since_last_compaction_tracks_usage_resets_and_persists_across_load() {
        let dir =
            std::env::temp_dir().join(format!("carnot-session-cooldown-{}", uuid::Uuid::new_v4()));
        let mut s =
            SessionStore::create(Some(&dir), "m".into(), "sys".into(), vec![]).expect("create");
        let path = s.path.clone().expect("path");

        assert_eq!(s.turns_since_last_compaction(), None);
        s.push_message(Message::user_text("hi")).expect("u1");
        s.push_message(Message::assistant_text("hello"))
            .expect("a1");
        s.record_usage(1, Usage::default())
            .expect("usage before compact");
        assert_eq!(
            s.turns_since_last_compaction(),
            None,
            "usage before any compaction must keep turns_since_last_compaction as None"
        );

        s.apply_compaction("[carnot:compaction mode=soft]\nsummary".into(), 0)
            .expect("compact 1");
        assert_eq!(s.turns_since_last_compaction(), Some(0));

        for turn in 2..=4 {
            s.record_usage(turn, Usage::default()).expect("usage");
        }
        assert_eq!(s.turns_since_last_compaction(), Some(3));

        drop(s);
        let mut reloaded = SessionStore::load(&path).expect("reload");
        assert_eq!(
            reloaded.turns_since_last_compaction(),
            Some(3),
            "cooldown turn counter must survive JSONL reload"
        );

        reloaded
            .apply_compaction("[carnot:compaction mode=soft]\nsummary 2".into(), 0)
            .expect("compact 2");
        assert_eq!(reloaded.turns_since_last_compaction(), Some(0));
        reloaded.record_usage(5, Usage::default()).expect("u5");
        assert_eq!(reloaded.turns_since_last_compaction(), Some(1));

        drop(reloaded);
        let reloaded2 = SessionStore::load(&path).expect("reload 2");
        assert_eq!(reloaded2.turns_since_last_compaction(), Some(1));
        let _ = fs::remove_dir_all(&dir);
    }
}
