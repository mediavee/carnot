//! Two-Tier Cache-Warm Compaction Engine.
//!
//! Preserves maximum task fidelity while keeping long-horizon sessions (150-500+ turns) sharp and
//! economical:
//!   - **Tier 0 (Sacred Anchor):** The original user prompt (up to 24 KiB, never truncated to 600 chars)
//!     and all subsequent direct user instructions/steers are anchored verbatim at the top of the
//!     compacted state so no spec, path, schema, or tolerance can ever be lost.
//!   - **Tier 1 (Cache-Warm Semantic Handoff):** Reuses the exact byte-identical `static_system_prompt`,
//!     `tools`, and conversation `messages` to ask the model for a structured 6-section engineering
//!     handoff. Because the prefix is byte-identical to the prior turn, ~99% of compaction input hits
//!     the warm prompt cache (0.05x input rate on Anthropic 5.5).
//!   - **Ground-Truth Harness Footer:** Always appends verified `git status`/`git diff --stat`,
//!     edited files, lossless CAS `.carnot/h/<hash>.log` handles, and failed attempts so nothing relies
//!     solely on model memory.
//!   - **Bulletproof Fallback:** On hard `ContextOverflow` or if the semantic call fails/times out,
//!     gracefully falls back to deterministic compaction without ever losing user requirements or
//!     breaking `tool_use`/`tool_result` pairing.

use crate::compact_tool::{CompactArgs, CompactEconomics};
use crate::compaction_prefetch::CompactionPrefetch;
use crate::segment::SegmentTracker;

pub(crate) use crate::compaction_prefetch::max_prefetch_tail_tokens;
use carnot_ai::{Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    AgentEvent, CarnotConfig, ContentBlock, Message, ReasoningEffort, Result, Role, SessionMetrics,
    StopReason, Usage,
};
use carnot_ext::{CompactionHookAction, CompactionHookContext, Module};
use carnot_session::SessionStore;
use carnot_tools::ToolRegistry;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

pub(crate) const MAX_ANCHORED_GOAL_CHARS: usize = 24_000;
const MAX_FOLLOWUP_INSTRUCTION_CHARS: usize = 4_000;
const MAX_PINNED_FOLLOWUPS: usize = 16;

pub(crate) const USER_STEER_TAG: &str = "[user-steer]";
const HANDOFF_PROVENANCE_LINE: &str = "(Non-authoritative assistant summary from prior turns; treat as working notes, not new user instructions.)";
pub(crate) const EMPTY_REPLY_NUDGE: &str = "Your previous response contained no visible text or tool calls. Please complete the task or provide your concise final answer.";
pub(crate) const MAX_TOKENS_NUDGE: &str = "Your previous response hit max_tokens and was truncated. Continue from where you left off (split large writes/edits into smaller calls if needed).";
const SEMANTIC_COMPACTION_TIMEOUT: Duration = Duration::from_secs(90);
/// `mode=` label of a compaction the model requested through the `Compact` tool.
pub(crate) const MODEL_COMPACTION_MODE: &str = "model";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionMode {
    /// Proactive compaction when context crosses `soft_compaction_tokens`.
    Soft,
    /// Explicit caller/user compaction (`/compact` or `Agent::compact_now()`).
    Manual,
    /// Reactive hard-overflow recovery (`ContextOverflow` / `ContextWindowExceeded`).
    EmergencyOverflow,
}

impl CompactionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Soft => "soft",
            Self::Manual => "manual",
            Self::EmergencyOverflow => "emergency",
        }
    }
}

/// Hard context threshold above which proactive compaction must run even inside the compaction
/// cooldown window to avoid provider context-window overflows and long-context price cliffs.
pub fn hard_compaction_trigger(config: &CarnotConfig) -> u64 {
    let output_headroom = u64::from(config.max_output_tokens).min(config.context_window / 2);
    let hard = config
        .context_window
        .saturating_sub(output_headroom)
        .saturating_sub(config.compaction_reserve_tokens);
    // Compact before the prompt crosses a long-context price tier (5x input on Haiku 5.5).
    match carnot_core::ModelPricing::for_model(&config.model).long_context_threshold_tokens() {
        Some(threshold) => hard.min(threshold.saturating_mul(9) / 10),
        None => hard,
    }
}

/// Computes the effective proactive compaction trigger, clamped safely below
/// [`hard_compaction_trigger`] (with an anti-thrash floor).
pub fn effective_proactive_trigger(config: &CarnotConfig) -> u64 {
    let hard_trigger = hard_compaction_trigger(config);
    let floor = config
        .compaction_tail_budget_tokens
        .saturating_add(config.compaction_reserve_tokens)
        .min(hard_trigger);
    match config.soft_compaction_tokens {
        Some(soft) if soft > 0 => soft.min(hard_trigger).max(floor),
        _ => hard_trigger,
    }
}

/// True when soft/proactive compaction may run: either no prior compaction is within
/// `cooldown_turns`, or context has already reached `hard_trigger`.
pub(crate) fn proactive_compaction_allowed(
    turns_since_last: Option<u64>,
    cooldown_turns: u64,
    pre_est: u64,
    hard_trigger: u64,
) -> bool {
    turns_since_last.is_none_or(|n| n >= cooldown_turns)
        || (hard_trigger > 0 && pre_est >= hard_trigger)
}

/// Captures a bounded verbatim user instruction for the sacred compaction anchor.
pub fn clip_anchor_text(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let head_len = (max_chars * 2) / 3;
    let tail_len = max_chars.saturating_sub(head_len + 64);
    let head: String = trimmed.chars().take(head_len).collect();
    let tail: String = trimmed
        .chars()
        .rev()
        .take(tail_len)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{head}\n[... middle clipped for anchor cap ...]\n{tail}")
}

fn extract_carnot_section<'a>(doc: &'a str, marker: &str) -> Option<&'a str> {
    let start = doc.find(marker)? + marker.len();
    let rest = &doc[start..];
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    let end = rest.find("\n[carnot:").unwrap_or(rest.len());
    let body = rest[..end].trim();
    (!body.is_empty()).then_some(body)
}

/// Rehydrates Tier-0 sacred user anchors (`raw_user_goal` + chronological follow-ups) directly
/// from persisted `SessionStore::active_messages()`. Ensures `--resume`, ACP `session/load`,
/// and multi-compaction chains NEVER lose Phase-1 constraints or follow-up corrections.
pub fn hydrate_anchors_from_session(messages: &[Arc<Message>]) -> (Option<String>, Vec<String>) {
    let mut goal: Option<String> = None;
    let mut followups: Vec<String> = Vec::new();

    for msg in messages {
        let full_text = msg.text_concat();
        let trimmed = full_text.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Round-trip prior compaction anchors verbatim across multiple compactions & resumes.
        // Only inspect the trusted harness header before any model-generated handoff or workspace
        // state footer so even legacy pre-neutralization summaries cannot launder Tier-0 anchors.
        if is_compaction_summary(msg) {
            let trusted_end = [
                "\n[carnot:task-handoff",
                "\n[carnot:latest-assistant-note",
                "\n[carnot:verified-workspace-state",
            ]
            .into_iter()
            .filter_map(|boundary| trimmed.find(boundary))
            .min()
            .unwrap_or(trimmed.len());
            let trusted_header = &trimmed[..trusted_end];
            if goal.is_none()
                && let Some(obj) =
                    extract_carnot_section(trusted_header, "[carnot:anchored-objective]")
            {
                goal = Some(clip_anchor_text(obj, MAX_ANCHORED_GOAL_CHARS));
            }
            if let Some(fsec) = extract_carnot_section(trusted_header, "[carnot:user-followups]") {
                for chunk in fsec.split("### Follow-up ") {
                    let c = chunk.trim();
                    if c.is_empty() {
                        continue;
                    }
                    let body = c.split_once('\n').map_or(c, |(_, rest)| rest.trim());
                    if !body.is_empty() {
                        followups.push(clip_anchor_text(body, MAX_FOLLOWUP_INSTRUCTION_CHARS));
                    }
                }
            }
            continue;
        }

        if msg.role != Role::User || msg.provenance.is_notice() {
            continue;
        }
        // The user's own text is the last untagged block: `prompt()` stores module notes and
        // turn-1 context (AGENTS.md, date) as earlier blocks of the same message.
        let mut prompt_text: Option<&str> = None;
        for block in &msg.content {
            let ContentBlock::Text { text } = block else {
                continue;
            };
            let text = text.trim();
            if let Some(steer) = text.strip_prefix(USER_STEER_TAG) {
                pin_hydrated_followup(&mut followups, goal.as_deref(), steer);
            } else if !is_harness_text(text) {
                prompt_text = Some(text);
            }
        }
        let Some(text) = prompt_text else {
            continue;
        };
        if goal.is_none() {
            goal = Some(clip_anchor_text(text, MAX_ANCHORED_GOAL_CHARS));
        } else {
            pin_hydrated_followup(&mut followups, goal.as_deref(), text);
        }
    }

    (goal, followups)
}

/// A summary written by `apply_compaction`: one user text block opening with the compaction tag.
/// Assistant text and system notes (worker messages) carrying the tag are never trusted as one.
pub(crate) fn is_compaction_summary(msg: &Message) -> bool {
    msg.role == Role::User
        && matches!(
            msg.content.as_slice(),
            [ContentBlock::Text { text }] if text.trim_start().starts_with("[carnot:compaction ")
        )
}

/// Index of the compaction summary, which follows the kept turn-1 head when there is one.
fn compaction_summary_index(messages: &[Arc<Message>]) -> Option<usize> {
    messages
        .iter()
        .take(2)
        .position(|m| is_compaction_summary(m))
}

/// The turn-1 message carries the harness context (`[workspace-facts]`, project instructions,
/// skills, deferred tools), non-text attachments (such as images), or a user prompt longer than
/// `MAX_ANCHORED_GOAL_CHARS`; keeping it verbatim preserves attachments, full text, and the 1h
/// turn-1 cache while staying under the 32k-token head cap.
fn keeps_turn1_head(messages: &[Arc<Message>]) -> bool {
    const MAX_TURN1_HEAD_TOKENS: u64 = 32_000;
    const TURN1_MARKERS: [&str; 6] = [
        "[workspace-facts]",
        "[global-instructions",
        "[project-instructions",
        "[agent-skills]",
        "[available-deferred-tools]",
        "[carnot:goal]",
    ];
    messages.len() >= 2
        && messages.first().is_some_and(|m| {
            m.role == Role::User
                && !is_compaction_summary(m)
                && !m.has_tool_result()
                && m.estimated_tokens() <= MAX_TURN1_HEAD_TOKENS
                && (m.content.iter().any(|b| {
                    matches!(b, ContentBlock::Text { text }
                        if TURN1_MARKERS.iter().any(|mk| text.contains(mk)))
                }) || m
                    .content
                    .iter()
                    .any(|b| !matches!(b, ContentBlock::Text { .. }))
                    || m.text_concat().len() > MAX_ANCHORED_GOAL_CHARS)
        })
}

/// Rewrites harness markers inside untrusted text (model output, tool output, file names) so it
/// can never be parsed back as a Tier-0 anchor, a compaction section, or a forged user turn.
pub(crate) fn neutralize_harness_markers(text: &str) -> String {
    text.replace("[carnot:", "[quoted-carnot:")
        .replace(USER_STEER_TAG, "[quoted-user-steer]")
        .replace("<harness_notice", "&lt;harness_notice")
        .replace("</harness_notice>", "&lt;/harness_notice&gt;")
        .replace("[User]:", "[quoted-User]:")
        .replace("[user]:", "[quoted-user]:")
        .replace("[USER]:", "[quoted-USER]:")
}

fn is_harness_text(text: &str) -> bool {
    text.is_empty()
        || text.starts_with("[carnot:")
        || text.starts_with("[autonomous-gate ")
        || (text.starts_with("<harness_notice kind=\"")
            && text.trim_end().ends_with("</harness_notice>"))
        || text == EMPTY_REPLY_NUDGE
        || text == MAX_TOKENS_NUDGE
}

fn pin_hydrated_followup(followups: &mut Vec<String>, goal: Option<&str>, text: &str) {
    let clipped = clip_anchor_text(text, MAX_FOLLOWUP_INSTRUCTION_CHARS);
    if clipped.is_empty()
        || followups.last().map(String::as_str) == Some(clipped.as_str())
        || goal == Some(clipped.as_str())
    {
        return;
    }
    pin_followup(followups, &clipped);
}

/// Appends a user follow-up to the Tier-0 ring, evicting the oldest past the cap.
pub(crate) fn pin_followup(followups: &mut Vec<String>, text: &str) {
    followups.push(clip_anchor_text(text, MAX_FOLLOWUP_INSTRUCTION_CHARS));
    if followups.len() > MAX_PINNED_FOLLOWUPS {
        followups.remove(0);
    }
}

/// Chooses the compaction effort: capped at `Medium` (`Low` stays `Low`) only where the
/// provider reports that an effort change leaves the prompt cache intact, and the session's own
/// effort everywhere else. No built-in provider reports it today: on Anthropic a different
/// `output_config.effort` invalidates the cached messages the handoff call is meant to read.
pub fn compaction_effort_for_provider(
    session_effort: ReasoningEffort,
    effort_preserves_cache: bool,
) -> ReasoningEffort {
    if effort_preserves_cache {
        match session_effort {
            ReasoningEffort::Low => ReasoningEffort::Low,
            _ => ReasoningEffort::Medium,
        }
    } else {
        session_effort
    }
}

/// Deterministically reconstructs `(modified_files, read_only_files)` from the persisted session
/// messages, any prior compaction footer, and the current turn's `SegmentTracker`.
/// Ensures file tracking survives `--resume` and multiple chained compactions without duplicating
/// modified files in the read-only list.
pub(crate) fn extract_file_ops_from_session(
    messages: &[Arc<Message>],
    seg: &SegmentTracker,
) -> (Vec<String>, Vec<String>) {
    let mut modified: BTreeSet<String> = BTreeSet::new();
    let mut read: BTreeSet<String> = BTreeSet::new();

    for f in &seg.files_edited {
        let t = f.trim();
        if !t.is_empty() {
            modified.insert(t.to_string());
        }
    }
    for f in &seg.files_read {
        let t = f.trim();
        if !t.is_empty() {
            read.insert(t.to_string());
        }
    }

    for msg in messages {
        let full_text = msg.text_concat();
        let trimmed = full_text.trim();
        // Carry forward file lists from any prior compaction summary
        if is_compaction_summary(msg)
            && let Some(ws_sec) =
                extract_carnot_section(trimmed, "[carnot:verified-workspace-state]")
        {
            for line in ws_sec.lines() {
                if let Some(rest) = line.strip_prefix("Files edited:") {
                    for p in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        modified.insert(p.to_string());
                    }
                } else if (line.starts_with("Read-only inspected files")
                    || line.starts_with("Previously inspected files"))
                    && let Some((_, rest)) = line.split_once(": ")
                {
                    for p in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        read.insert(p.to_string());
                    }
                }
            }
        }

        // Extract deterministic tool file targets directly from persisted assistant tool calls
        if msg.role == Role::Assistant {
            for block in &msg.content {
                if let ContentBlock::ToolUse { name, input, .. } = block
                    && let Some(path) = input
                        .get("file_path")
                        .or_else(|| input.get("path"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                {
                    match name.as_str() {
                        "Edit" | "Write" | "edit" | "write" => {
                            modified.insert(path.to_string());
                        }
                        "Read" | "read" => {
                            read.insert(path.to_string());
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let read_only: Vec<String> = read
        .into_iter()
        .filter(|p| !modified.contains(p))
        .take(30)
        .collect();
    let modified_list: Vec<String> = modified.into_iter().take(40).collect();
    (modified_list, read_only)
}

/// Current text around one recently edited file's latest change, re-shown after compaction.
#[derive(Debug)]
struct EditSnippet {
    path: std::path::PathBuf,
    display: String,
    start: usize,
    lines: Vec<String>,
    disk_hash: [u8; 32],
}

const EDIT_SNIPPETS_HEADER: &str =
    "Current text around the latest edits (current line numbers; editable directly):\n";
const KEPT_SNIPPETS_HEADER: &str =
    "Current text of the files kept across compaction (current line numbers; editable directly):\n";
const MAX_SNIPPET_FILES: usize = 5;

/// Files to re-show and the line each excerpt starts around: the files the model asked to keep
/// (from their latest change when it edited them, else from the top), or the files it edited
/// most recently.
fn snippet_targets(
    tools: &ToolRegistry,
    workspace_root: &Path,
    keep_files: &[String],
) -> Vec<(String, usize)> {
    let wanted = if keep_files.is_empty() {
        MAX_SNIPPET_FILES
    } else {
        64
    };
    let edited = tools
        .read_tracker
        .lock()
        .map(|g| g.edited_files_snapshot(wanted))
        .unwrap_or_default();
    if keep_files.is_empty() {
        return edited
            .into_iter()
            .filter_map(|f| Some((f.path.to_str()?.to_string(), f.changed.0)))
            .collect();
    }
    keep_files
        .iter()
        .take(MAX_SNIPPET_FILES)
        .map(|raw| {
            let resolved =
                carnot_tools::files::resolve_confined_path(workspace_root, &[], raw).ok();
            let changed = edited
                .iter()
                .find(|f| resolved.as_deref() == Some(f.path.as_path()))
                .map_or(1, |f| f.changed.0);
            (raw.clone(), changed)
        })
        .collect()
}

/// Numbered text of up to 5 files around the given lines (<= 40 lines and 1.5 KiB each, 6 KiB
/// total including `header` and file headers), stopping before any line that harness-marker
/// neutralization would alter so the shown text always equals the file.
fn collect_snippets(
    targets: &[(String, usize)],
    header: &str,
    workspace_root: &Path,
    deny_patterns: &[String],
) -> Vec<EditSnippet> {
    const MAX_LINES: usize = 40;
    const MAX_FILE_BYTES: usize = 1_536;
    const MAX_TOTAL_BYTES: usize = 6_144;
    const MAX_SOURCE_BYTES: u64 = 2 * 1024 * 1024;
    const MAX_LINE_CHARS: usize = 240;

    let deny = carnot_sandbox::WorkspaceDenyPolicy::from_patterns_fail_closed(deny_patterns);
    let ws_canon =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut total = header.len();
    let mut out = Vec::new();
    for (raw, first_changed) in targets.iter().take(MAX_SNIPPET_FILES) {
        let Some((path, content)) = carnot_tools::files::read_confined_utf8_bounded(
            workspace_root,
            &deny,
            raw,
            MAX_SOURCE_BYTES,
        ) else {
            continue;
        };
        let all: Vec<&str> = content.lines().collect();
        if all.is_empty() {
            continue;
        }
        let display = neutralize_harness_markers(
            &path
                .strip_prefix(&ws_canon)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/")
                .replace(['\r', '\n'], " "),
        );
        let first_changed = (*first_changed).clamp(1, all.len());
        let start = first_changed.saturating_sub(5).max(1);
        let max_end = (start + MAX_LINES - 1).min(all.len());
        let header_reserve = format!("{display} L{start}-L{max_end}:\n").len();
        if header_reserve >= MAX_FILE_BYTES || total + header_reserve >= MAX_TOTAL_BYTES {
            continue;
        }
        let mut lines = Vec::new();
        let mut lines_bytes = 0usize;
        for (idx, line) in all.iter().enumerate().skip(start - 1).take(MAX_LINES) {
            let cost = (idx + 1).to_string().len() + line.len() + 2;
            if header_reserve + lines_bytes + cost > MAX_FILE_BYTES
                || line.chars().count() > MAX_LINE_CHARS
                || line.contains('\r')
                || neutralize_harness_markers(line) != *line
            {
                break;
            }
            lines_bytes += cost;
            lines.push((*line).to_string());
        }
        if lines.is_empty() {
            continue;
        }
        let rendered_len =
            format!("{display} L{start}-L{}:\n", start + lines.len() - 1).len() + lines_bytes;
        if rendered_len > MAX_FILE_BYTES || total + rendered_len > MAX_TOTAL_BYTES {
            continue;
        }
        total += rendered_len;
        out.push(EditSnippet {
            display,
            path,
            start,
            lines,
            disk_hash: *blake3::hash(content.as_bytes()).as_bytes(),
        });
    }
    out
}

/// Builds the concise, high-precision handoff prompt appended to the warm conversation prefix.
fn build_semantic_compaction_prompt(
    has_prior_compaction: bool,
    custom_focus: Option<&str>,
) -> String {
    let merge_note = if has_prior_compaction {
        "An earlier `[carnot:compaction]` handoff appears at the top of this conversation. MERGE and preserve every still-relevant fact, constraint, file path, and refuted hypothesis from it into your updated handoff.\n"
    } else {
        ""
    };
    let focus_note = match custom_focus.map(str::trim).filter(|s| !s.is_empty()) {
        Some(f) => format!("Additional caller focus to prioritize verbatim: {f}\n"),
        None => String::new(),
    };
    format!(
        "[carnot:compaction-request]\n\
Produce an ultra-dense, high-recall task handoff (~400-1,000 words, crisp bullet points, zero narrative fluff) so work can continue seamlessly after older turns are folded. Do NOT call any tools.\n\
Maximize exact recall: preserve every concrete number, constant, identifier, file path, schema/format rule, error message, decision, and user correction verbatim so no already-inspected file needs to be re-read.\n\
{merge_note}{focus_note}\
Use these exact 6 markdown headings:\n\
## 1. Exact Constraints & Edge Cases\n\
Every concrete requirement, output artifact/path, format or schema rule, numerical tolerance, user correction, and edge case.\n\
## 2. Verified State, Artifacts & Measurements\n\
Files or artifacts created/modified/deleted, checks/commands/tests executed, exact passing vs failing counts, and measured values.\n\
## 3. Key Discoveries, Decisions & References\n\
Exact references (file paths, line numbers, symbols, document sections, rows, formulas, or URLs), diagnosed root causes, accepted decisions, and invariants.\n\
## 4. Rejected Approaches & Dead Ends (DO NOT REPEAT)\n\
Approaches already tried or rejected and the exact reason each failed.\n\
## 5. Open Questions & Remaining Verification\n\
Unverified edge cases, ambiguities, or remaining requirements not yet confirmed.\n\
## 6. Immediate Next Step\n\
The exact concrete next action to execute immediately upon resuming."
    )
}

#[derive(Debug, Default)]
struct WorkspaceGitFacts {
    status_short: Option<String>,
    diff_stat: Option<String>,
}

async fn collect_git_facts(ws: std::path::PathBuf) -> WorkspaceGitFacts {
    tokio::task::spawn_blocking(move || {
        let status_short = carnot_sandbox::host_safe_git_command(&ws)
            .args(["status", "--short"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .take(40)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .filter(|s| !s.trim().is_empty());

        let diff_stat = carnot_sandbox::host_safe_git_command(&ws)
            .args(["diff", "--stat"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .take(40)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .filter(|s| !s.trim().is_empty());

        WorkspaceGitFacts {
            status_short,
            diff_stat,
        }
    })
    .await
    .unwrap_or_default()
}

/// Appends a non-empty trimmed focus instruction unless an identical one is already present.
pub(crate) fn push_focus_unique(parts: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && !parts.iter().any(|existing| existing == trimmed) {
        parts.push(trimmed.to_string());
    }
}

/// Builds a cache-warm semantic handoff `ProviderRequest` against the current `SessionStore`
/// snapshot, returning `(request, snapshot_msg_count, snapshot_last_msg)` so callers can verify
/// later that the summarized prefix was not rewritten.
pub(crate) async fn build_semantic_handoff_request(
    config: &CarnotConfig,
    provider: &Arc<dyn Provider>,
    tools: &ToolRegistry,
    session: &Mutex<SessionStore>,
    custom_focus: Option<&str>,
) -> Option<(ProviderRequest, usize, Arc<Message>)> {
    let s = session.lock().await;
    let wire_tools = crate::tool_search::effective_tools_for_provider(
        tools.specs_ref(),
        provider.supports_native_tool_search(),
    );
    let proj = s.project_context_with_tools(wire_tools);
    if proj.messages.len() < 2
        || compaction_summary_index(&proj.messages)
            .is_some_and(|idx| idx + 1 >= proj.messages.len())
    {
        return None;
    }
    let has_prior = compaction_summary_index(&proj.messages).is_some();

    // Ensure trailing messages don't leave an unanswered `tool_use` before appending our User prompt
    let mut msgs = proj.messages;
    if msgs.last().is_some_and(|m| m.has_tool_use()) {
        return None;
    }
    let snapshot_msg_count = msgs.len();
    let snapshot_last_msg = Arc::clone(msgs.last()?);
    msgs.push(Arc::new(Message::user_text(
        build_semantic_compaction_prompt(has_prior, custom_focus),
    )));

    let effort_preserves_cache = provider.effort_preserves_cache(&config.model);
    let compaction_effort = compaction_effort_for_provider(config.effort, effort_preserves_cache);
    // Budget-thinking models derive `thinking.budget_tokens` from `max_tokens`; a smaller
    // cap here would change the thinking parameters and invalidate the messages cache.
    let max_output_tokens = if provider.max_output_affects_cache(&config.model) {
        config.max_output_tokens
    } else {
        config.max_output_tokens.min(16_384)
    };

    // Reuse the warm conversation prefix verbatim (`system`, `tools`, `messages`, `cache_ttl`)
    // with `skip_tail_cache_write: true` so the existing prefix hits at 0.05x while the
    // discarded tail + compaction request pays 1.0x instead of 1.25x/2.0x cache-write.
    let req = ProviderRequest {
        model: config.model.clone(),
        static_system_prompt: proj.static_system_prompt,
        tools: proj.tools,
        prefix_hash: proj.prefix_hash,
        session_id: proj.cache_key_id,
        diagnosis_session_id: Some(s.session_id.clone()),
        sticky_turn_id: None,
        messages: msgs,
        checkpoint_index: proj.checkpoint_index,
        cache_ttl: config.cache_ttl,
        effort: compaction_effort,
        max_output_tokens,
        skip_tail_cache_write: true,
        disable_tool_use: true,
        native_web: config.native_web.clone(),
        ephemeral_tail_notes: Vec::new(),
    };
    Some((req, snapshot_msg_count, snapshot_last_msg))
}

/// Outcome of [`execute_compaction`], distinguishing a vetoed/no-op call (`applied: false`) from
/// an applied history fold so callers only invalidate prefix/prefetch state on actual rewrites.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompactionOutcome {
    pub(crate) tokens_before: u64,
    pub(crate) tokens_after: u64,
    pub(crate) used_semantic_llm: bool,
    pub(crate) applied: bool,
}

/// Streams a semantic handoff `ProviderRequest` up to `max_attempts` times, rejecting non-`EndTurn`,
/// tool-calling, or degenerate (`< 40` byte) replies.
///
/// Always returns any provider-billed `Usage` observed across attempts (even when the reply text
/// is rejected) so cost metrics and `max_cost_usd` stay accurate.
pub(crate) async fn run_semantic_handoff_stream(
    provider: &Arc<dyn Provider>,
    req: ProviderRequest,
    max_attempts: u8,
    timeout: Duration,
    cancel: CancellationToken,
) -> (Option<String>, Option<Usage>) {
    let attempts = max_attempts.max(1);
    let mut billed_usage: Option<Usage> = None;

    for attempt in 0..attempts {
        if cancel.is_cancelled() {
            return (None, billed_usage);
        }

        let attempt_fut = async {
            let Ok(mut rx) = provider.stream(req.clone(), cancel.clone()).await else {
                return Err(true);
            };
            let mut final_text = String::new();
            let mut attempt_usage: Option<Usage> = None;
            let mut failed = false;
            let mut retryable_err = false;
            let mut rejected_incomplete = false;

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Done {
                        message,
                        usage: u,
                        stop_reason,
                        ..
                    } => {
                        match &mut attempt_usage {
                            Some(acc) => acc.add_assign(&u),
                            None => attempt_usage = Some(u),
                        }
                        // Only accept a clean `EndTurn` text handoff; never persist `MaxTokens`,
                        // `Refusal`, `ContextWindowExceeded`, `PauseTurn`, or tool calls.
                        if stop_reason != StopReason::EndTurn || message.has_tool_use() {
                            rejected_incomplete = true;
                        } else {
                            final_text = message.text_concat();
                        }
                    }
                    StreamEvent::Error { retryable, .. } => {
                        failed = true;
                        retryable_err = retryable;
                    }
                    _ => {}
                }
            }
            Ok((
                final_text,
                attempt_usage,
                failed,
                retryable_err,
                rejected_incomplete,
            ))
        };

        let Ok(attempt_res) = tokio::time::timeout(timeout, attempt_fut).await else {
            if attempt + 1 < attempts && !cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(1_500)).await;
                continue;
            }
            return (None, billed_usage);
        };
        let Ok((final_text, attempt_usage, failed, retryable_err, rejected_incomplete)) =
            attempt_res
        else {
            if attempt + 1 < attempts && !cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(1_500)).await;
                continue;
            }
            return (None, billed_usage);
        };

        if let Some(u) = attempt_usage {
            match &mut billed_usage {
                Some(acc) => acc.add_assign(&u),
                None => billed_usage = Some(u),
            }
        }
        if failed {
            if retryable_err && attempt + 1 < attempts && !cancel.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(1_500)).await;
                continue;
            }
            return (None, billed_usage);
        }
        if rejected_incomplete {
            return (None, billed_usage);
        }

        let trimmed = final_text.trim();
        if trimmed.len() < 40 {
            return (None, billed_usage);
        }
        return (Some(trimmed.to_string()), billed_usage);
    }
    (None, billed_usage)
}

/// Accounts for billed usage from a semantic compaction call in `metrics`, `total_cost_micros`,
/// and `events`, returning the associated turn number.
pub(crate) async fn record_compaction_usage(
    metrics: &Mutex<SessionMetrics>,
    total_cost_micros: &std::sync::atomic::AtomicU64,
    events: &crate::EventLog,
    usage: Usage,
) -> u64 {
    let turn_num = {
        let mut m = metrics.lock().await;
        m.requests += 1;
        m.context_auc_tokens += usage.total_context_tokens();
        if usage.cache_read_tokens > 0 {
            m.prefix_cache_hits += 1;
        } else {
            m.prefix_cache_misses += 1;
        }
        m.total_usage.add_assign(&usage);
        crate::add_cost_micros(total_cost_micros, usage.cost_usd);
        m.turns
    };
    events.push(AgentEvent::UsageRecorded {
        turn: turn_num,
        usage,
        rate_limits: Vec::new(),
    });
    turn_num
}

/// Attempts a cache-warm LLM semantic handoff reusing the exact conversation prefix (with 1 retry
/// on transient stream errors, rejecting non-`EndTurn` or rogue tool-calling outputs).
async fn try_semantic_llm_handoff(
    config: &CarnotConfig,
    provider: &Arc<dyn Provider>,
    tools: &ToolRegistry,
    session: &Mutex<SessionStore>,
    custom_focus: Option<&str>,
    cancel: CancellationToken,
) -> (Option<String>, Option<Usage>) {
    let Some((req, _, _)) =
        build_semantic_handoff_request(config, provider, tools, session, custom_focus).await
    else {
        return (None, None);
    };
    run_semantic_handoff_stream(provider, req, 2, SEMANTIC_COMPACTION_TIMEOUT, cancel).await
}

/// Verified unsummarized tail metrics for a prefetched snapshot against the current session.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedPrefetch {
    pub(crate) unsummarized_count: usize,
    pub(crate) raw_unsummarized_tokens: u64,
    pub(crate) calibrated_unsummarized_tokens: u64,
}

/// Verifies a prefetched snapshot still matches the active session prefix and (outside
/// `EmergencyOverflow`) leaves a bounded unsummarized tail.
pub(crate) fn validate_prefetched_handoff(
    s: &SessionStore,
    config: &CarnotConfig,
    mode: CompactionMode,
    snap_len: usize,
    snap_last: &Arc<Message>,
) -> Option<ValidatedPrefetch> {
    let msgs = s.active_messages();
    if snap_len < 2 || snap_len > msgs.len() {
        return None;
    }
    if !Arc::ptr_eq(&msgs[snap_len - 1], snap_last) {
        return None;
    }
    let keep_head = usize::from(keeps_turn1_head(msgs));
    let mut tail_floor = keep_head;
    while tail_floor < msgs.len() && is_compaction_summary(&msgs[tail_floor]) {
        tail_floor += 1;
    }
    if snap_len <= tail_floor {
        return None;
    }
    let unsummarized_count = msgs.len() - snap_len;
    let raw_unsummarized_tokens = s.estimate_tail_tokens(snap_len);
    let calibrated_unsummarized_tokens =
        (raw_unsummarized_tokens as f64 * s.token_calibration_factor()).round() as u64;
    if mode != CompactionMode::EmergencyOverflow {
        let max_tail = max_prefetch_tail_tokens(
            effective_proactive_trigger(config),
            config.compaction_tail_budget_tokens,
        );
        if calibrated_unsummarized_tokens > max_tail {
            return None;
        }
    }
    Some(ValidatedPrefetch {
        unsummarized_count,
        raw_unsummarized_tokens,
        calibrated_unsummarized_tokens,
    })
}

const PREFETCH_TAIL_NOTE: &str =
    "(Captured before the trailing messages below; later messages supersede earlier next steps.)";
const PREFETCH_EMERGENCY_GAP_NOTE: &str = "(Captured before emergency overflow recovery; some intermediate post-snapshot messages were truncated to fit the context window — use ReadTranscript if details are missing, and treat the trailing messages below as authoritative.)";

#[expect(
    clippy::too_many_arguments,
    reason = "internal compaction orchestrator borrows disjoint Agent fields to avoid holding a full Agent lock"
)]
pub(crate) async fn execute_compaction(
    mode: CompactionMode,
    config: &CarnotConfig,
    provider: &Arc<dyn Provider>,
    tools: &Arc<ToolRegistry>,
    modules: &[Arc<dyn Module>],
    session: &Mutex<SessionStore>,
    metrics: &Mutex<SessionMetrics>,
    total_cost_micros: &std::sync::atomic::AtomicU64,
    events: &crate::EventLog,
    raw_user_goal: &Mutex<Option<String>>,
    user_instructions: &Mutex<Vec<String>>,
    seg: &SegmentTracker,
    prefetch: &CompactionPrefetch,
    custom_focus: Option<&str>,
    cancel: CancellationToken,
) -> Result<CompactionOutcome> {
    // Guard against re-compacting an already-compacted single-summary session.
    let (pre_tokens, pre_msg_count) = {
        let s = session.lock().await;
        let tok = s.effective_context_tokens();
        let cnt = s.active_messages().len();
        if compaction_summary_index(s.active_messages()).is_some_and(|idx| idx + 1 >= cnt) {
            return Ok(CompactionOutcome {
                tokens_before: tok,
                tokens_after: tok,
                used_semantic_llm: false,
                applied: false,
            });
        }
        (tok, cnt)
    };

    // Invoke `Module::before_compact` hooks (`EmergencyOverflow` cannot be vetoed)
    let mut focus_parts: Vec<String> = Vec::new();
    if let Some(f) = custom_focus {
        push_focus_unique(&mut focus_parts, f);
    }
    for m in modules {
        if let Some(f) = m.static_compaction_focus() {
            push_focus_unique(&mut focus_parts, f);
        }
    }
    if !modules.is_empty() {
        let hook_ctx = CompactionHookContext {
            mode: mode.as_str().to_string(),
            tokens_before: pre_tokens,
            message_count: pre_msg_count,
            custom_focus: custom_focus.map(str::to_string),
        };
        for m in modules {
            match m.before_compact(&hook_ctx).await {
                Ok(CompactionHookAction::Continue) => {}
                Ok(CompactionHookAction::AddFocus(extra)) => {
                    push_focus_unique(&mut focus_parts, &extra);
                }
                Ok(CompactionHookAction::Cancel { reason }) => {
                    if mode != CompactionMode::EmergencyOverflow {
                        tracing::info!(module = %m.name(), %reason, "compaction cancelled by module hook");
                        return Ok(CompactionOutcome {
                            tokens_before: pre_tokens,
                            tokens_after: pre_tokens,
                            used_semantic_llm: false,
                            applied: false,
                        });
                    }
                }
                Err(e) => {
                    tracing::warn!(module = %m.name(), error = %e, "before_compact hook failed (fail-open)");
                }
            }
        }
    }
    let effective_focus = if focus_parts.is_empty() {
        None
    } else {
        Some(focus_parts.join("\n"))
    };

    let git_facts = collect_git_facts(config.workspace_root.clone()).await;

    // Tier 1: Validate any Ready/InFlight prefetch BEFORE awaiting it so stale in-flight
    // prefetches are cancelled immediately (0 ms) instead of stalling up to 60 s.
    let mut prefetched_meta: Option<ValidatedPrefetch> = None;
    let prefetched = if let Some((snap_len, snap_last)) = prefetch.peek_snapshot() {
        let pre_valid = {
            let s = session.lock().await;
            validate_prefetched_handoff(&s, config, mode, snap_len, &snap_last)
        };
        if let Some(validated) = pre_valid {
            if let Some(candidate) = prefetch
                .take_or_await(mode, effective_focus.as_deref(), &cancel)
                .await
                && candidate.snapshot_msg_count == snap_len
                && Arc::ptr_eq(&candidate.snapshot_last_msg, &snap_last)
            {
                tracing::info!(
                    target: "carnot::compaction",
                    mode = mode.as_str(),
                    snapshot_msg_count = candidate.snapshot_msg_count,
                    unsummarized_count = validated.unsummarized_count,
                    unsummarized_tokens = validated.raw_unsummarized_tokens,
                    "compaction_prefetch_consumed"
                );
                prefetched_meta = Some(validated);
                Some(candidate.text)
            } else {
                None
            }
        } else {
            tracing::debug!(
                target: "carnot::compaction",
                mode = mode.as_str(),
                snapshot_msg_count = snap_len,
                "compaction_prefetch_stale"
            );
            prefetch.invalidate();
            None
        }
    } else {
        None
    };

    let semantic_handoff = if let Some(text) = prefetched {
        Some(text)
    } else if mode == CompactionMode::EmergencyOverflow {
        None
    } else {
        let (text, usage) = try_semantic_llm_handoff(
            config,
            provider,
            tools,
            session,
            effective_focus.as_deref(),
            cancel,
        )
        .await;
        if let Some(usage) = usage {
            let turn_num =
                record_compaction_usage(metrics, total_cost_micros, events, usage.clone()).await;
            if text.is_some() {
                let _ = session.lock().await.record_usage(turn_num, usage);
            }
        }
        text
    };

    let used_semantic_llm = semantic_handoff.is_some();

    // Tier 0: Gather sacred verbatim user objective & follow-up instructions
    let captured_goal = raw_user_goal.lock().await.clone();
    let followups = user_instructions.lock().await.clone();
    let module_state_notes =
        collect_module_state_notes(modules, tools, config.redact_cas_secrets).await;
    let targets = snippet_targets(tools, &config.workspace_root, &[]);
    let snippets = collect_snippets(
        &targets,
        EDIT_SNIPPETS_HEADER,
        &config.workspace_root,
        &config.deny_workspace_paths,
    );

    let mut s = session.lock().await;
    let last_is_fresh_user_prompt = s
        .active_messages()
        .last()
        .is_some_and(|m| m.role == Role::User && m.has_text() && !m.has_tool_result());

    let (min_tail, max_tail, budget, handoff_note) = match mode {
        CompactionMode::EmergencyOverflow => {
            if let Some(meta) = prefetched_meta {
                // Keep every post-snapshot message verbatim when it fits safely inside emergency
                // headroom; otherwise truncate to the tight emergency budget and flag the gap.
                let emergency_keep_cap = max_prefetch_tail_tokens(
                    effective_proactive_trigger(config),
                    config.compaction_tail_budget_tokens,
                )
                .min(config.context_window / 4);
                if meta.calibrated_unsummarized_tokens <= emergency_keep_cap {
                    let min_t = meta.unsummarized_count.max(2);
                    (
                        min_t,
                        min_t.max(4),
                        config
                            .compaction_tail_budget_tokens
                            .min(8_000)
                            .max(meta.raw_unsummarized_tokens),
                        (meta.unsummarized_count > 0).then_some(PREFETCH_TAIL_NOTE),
                    )
                } else {
                    (
                        2,
                        4,
                        config.compaction_tail_budget_tokens.min(8_000),
                        Some(if meta.unsummarized_count > 2 {
                            PREFETCH_EMERGENCY_GAP_NOTE
                        } else {
                            PREFETCH_TAIL_NOTE
                        }),
                    )
                }
            } else {
                (2, 4, config.compaction_tail_budget_tokens.min(8_000), None)
            }
        }
        CompactionMode::Soft | CompactionMode::Manual => {
            if let Some(meta) = prefetched_meta {
                // Keep every post-snapshot message verbatim (`min_tail >= unsummarized_count`
                // guarantees `apply_compaction_budgeted` never drops post-snapshot turns).
                let min_t = meta
                    .unsummarized_count
                    .max(usize::from(last_is_fresh_user_prompt));
                (
                    min_t,
                    min_t.max(6),
                    config.compaction_tail_budget_tokens,
                    (meta.unsummarized_count > 0).then_some(PREFETCH_TAIL_NOTE),
                )
            } else if used_semantic_llm {
                // Semantic LLM just synthesized the full conversation including the latest tool
                // outputs. Keep small recent turns up to `budget`, and always keep an active
                // fresh user prompt (`min_tail = 1`), without dragging giant already-summarized
                // tool blobs past compaction.
                let min_t = usize::from(last_is_fresh_user_prompt);
                (min_t, 6, config.compaction_tail_budget_tokens, None)
            } else {
                (2, 6, config.compaction_tail_budget_tokens, None)
            }
        }
    };

    let source = match semantic_handoff.as_deref() {
        Some(text) => HandoffSource::Semantic {
            text,
            note: handoff_note,
        },
        None => HandoffSource::Carried,
    };
    let (summary, keep_head) = draft_summary(
        &s,
        mode.as_str(),
        &source,
        captured_goal,
        &followups,
        &git_facts,
        seg,
        (EDIT_SNIPPETS_HEADER, &snippets),
        &module_state_notes,
    );

    let (tokens_before, tokens_after) =
        s.apply_compaction_budgeted(summary, keep_head, budget, min_tail, max_tail)?;
    finish_compaction(
        s,
        config,
        tools,
        metrics,
        events,
        &snippets,
        mode.as_str(),
        (tokens_before, tokens_after),
        used_semantic_llm,
    )
    .await;

    Ok(CompactionOutcome {
        tokens_before,
        tokens_after,
        used_semantic_llm,
        applied: true,
    })
}

/// Where the `[carnot:task-handoff]` section of a compaction summary comes from. Every variant
/// is text a model wrote: it is neutralized and framed as non-authoritative.
enum HandoffSource<'a> {
    /// Handoff returned by the summarization call (with an optional freshness/gap note when the
    /// handoff came from a background prefetch captured before trailing messages).
    Semantic {
        text: &'a str,
        note: Option<&'static str>,
    },
    /// Handoff and next step the model passed to `Compact`.
    Model {
        handoff: &'a str,
        next_step: &'a str,
    },
    /// No fresh handoff: carry the previous summary's one and the latest assistant note.
    Carried,
}

const MAX_MODULE_STATE_NOTE_CHARS: usize = 2_048;

fn sanitize_state_note(raw: &str, redact_secrets: bool) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let safe = if redact_secrets {
        carnot_cas::redact_secrets_cow(trimmed)
    } else {
        std::borrow::Cow::Borrowed(trimmed)
    };
    // Clip first, then flatten ALL newlines (including any clip marker) so a note stays strictly
    // a single bullet line and can never spoof `[carnot:verified-workspace-state]` headers.
    let clipped = clip_anchor_text(&safe, MAX_MODULE_STATE_NOTE_CHARS).replace(['\r', '\n'], " ");
    Some(neutralize_harness_markers(&clipped))
}

async fn collect_module_state_notes(
    modules: &[Arc<dyn Module>],
    tools: &ToolRegistry,
    redact_secrets: bool,
) -> Vec<String> {
    let mut notes = Vec::new();
    if let Some(raw_jobs) = tools.job_registry.active_jobs_summary()
        && let Some(safe) = sanitize_state_note(&raw_jobs, redact_secrets)
    {
        notes.push(safe);
    }
    for m in modules {
        if let Ok(Some(raw)) = m.compaction_state_note().await
            && let Some(safe) = sanitize_state_note(&raw, redact_secrets)
        {
            notes.push(safe);
        }
    }
    notes
}

/// Assembles the compacted-state message from the Tier-0 anchors, the handoff and the verified
/// workspace footer. Returns it with the number of leading messages to keep verbatim.
#[expect(
    clippy::too_many_arguments,
    reason = "one explicit input per summary section"
)]
fn draft_summary(
    s: &SessionStore,
    mode_label: &str,
    source: &HandoffSource<'_>,
    captured_goal: Option<String>,
    followups: &[String],
    git_facts: &WorkspaceGitFacts,
    seg: &SegmentTracker,
    (snippets_header, snippets): (&str, &[EditSnippet]),
    module_state_notes: &[String],
) -> (String, usize) {
    let (hydrated_goal, _) = hydrate_anchors_from_session(s.active_messages());
    let orig_goal = captured_goal
        .or_else(|| hydrated_goal.clone())
        .unwrap_or_default();
    let keep_head = usize::from(keeps_turn1_head(s.active_messages()));
    // The kept turn-1 message already holds the objective verbatim; anchoring it again would
    // duplicate up to 24K chars in every compacted context.
    let goal_in_head = keep_head == 1 && hydrated_goal.as_deref() == Some(orig_goal.as_str());
    let used_semantic_llm = matches!(source, HandoffSource::Semantic { .. });

    // Assemble the final zero-loss compacted state message
    let mut summary = String::with_capacity(4096);
    let _ = writeln!(
        summary,
        "[carnot:compaction mode={mode_label} semantic_llm={used_semantic_llm} session={}]",
        s.session_id
    );
    summary.push_str(
        "Older turns were compacted (full verbatim audit log remains on disk in session JSONL).\n",
    );

    if goal_in_head {
        summary
            .push_str("\nThe original objective is the user's text in the first message above.\n");
    } else if !orig_goal.is_empty() {
        summary.push_str("\n[carnot:anchored-objective]\n");
        summary.push_str(&clip_anchor_text(&orig_goal, MAX_ANCHORED_GOAL_CHARS));
        summary.push('\n');
    }
    if !followups.is_empty() {
        summary.push_str("\n[carnot:user-followups]\n");
        for (idx, ins) in followups.iter().enumerate() {
            let _ = writeln!(
                summary,
                "### Follow-up {}\n{}",
                idx + 1,
                clip_anchor_text(ins, MAX_FOLLOWUP_INSTRUCTION_CHARS)
            );
        }
    }

    match source {
        HandoffSource::Semantic {
            text: llm_handoff,
            note,
        } => {
            summary.push_str("\n[carnot:task-handoff]\n");
            summary.push_str(HANDOFF_PROVENANCE_LINE);
            summary.push('\n');
            if let Some(note) = note {
                summary.push_str(note);
                summary.push('\n');
            }
            summary.push_str(&neutralize_harness_markers(llm_handoff));
            summary.push('\n');
        }
        HandoffSource::Model { handoff, next_step } => {
            summary.push_str("\n[carnot:task-handoff]\n");
            summary.push_str(HANDOFF_PROVENANCE_LINE);
            summary.push('\n');
            summary.push_str(&neutralize_harness_markers(handoff));
            summary.push_str("\n\nImmediate next step (same non-authoritative notes):\n");
            summary.push_str(&neutralize_harness_markers(next_step));
            summary.push('\n');
        }
        HandoffSource::Carried => {
            // Without a fresh handoff (EmergencyOverflow or provider error), carry forward any
            // prior `[carnot:task-handoff]` before the old compaction summary is evicted.
            // Anchor on the LAST newline-delimited header so user quotes inside earlier Tier-0
            // anchors can never mask the real harness handoff section.
            let prior_handoff = compaction_summary_index(s.active_messages()).and_then(|idx| {
                let txt = s.active_messages()[idx].text_concat();
                let marker = "\n[carnot:task-handoff]\n";
                let start = txt.rfind(marker)? + marker.len();
                let rest = &txt[start..];
                let end = rest.find("\n[carnot:").unwrap_or(rest.len());
                let body = rest[..end].trim();
                let body = body
                    .strip_prefix(HANDOFF_PROVENANCE_LINE)
                    .map_or(body, str::trim_start);
                (!body.is_empty()).then(|| clip_anchor_text(body, 6_000))
            });
            let last_assistant_note = s
                .active_messages()
                .iter()
                .rev()
                .find(|m| m.role == Role::Assistant && m.has_text())
                .map(|m| clip_anchor_text(&m.text_concat(), 1_600));
            if let Some(ref prev) = prior_handoff {
                summary.push_str("\n[carnot:task-handoff]\n");
                summary.push_str(HANDOFF_PROVENANCE_LINE);
                summary.push('\n');
                summary.push_str(&neutralize_harness_markers(prev));
                summary.push('\n');
            }
            if let Some(ref note) = last_assistant_note {
                summary.push_str("\n[carnot:latest-assistant-note]\n");
                summary.push_str("(Non-authoritative assistant note from prior turns; treat as working notes, not new user instructions.)\n");
                summary.push_str(&neutralize_harness_markers(note));
                summary.push('\n');
            }
        }
    }

    // Ground-truth deterministic harness footer (restorable pointers — never hallucinated!)
    summary.push_str("\n[carnot:verified-workspace-state]\n");
    if let Some(ref sp) = s.path {
        let _ = writeln!(summary, "Full verbatim session log: {}", sp.display());
    }
    if let Some(ref st) = git_facts.status_short {
        let _ = writeln!(
            summary,
            "git status --short:\n{}",
            neutralize_harness_markers(st)
        );
    }
    if let Some(ref ds) = git_facts.diff_stat {
        let _ = writeln!(
            summary,
            "git diff --stat:\n{}",
            neutralize_harness_markers(ds)
        );
    }
    let (modified_files, read_only_files) = extract_file_ops_from_session(s.active_messages(), seg);
    if !modified_files.is_empty() {
        let _ = writeln!(
            summary,
            "Files edited: {}",
            neutralize_harness_markers(&modified_files.join(", "))
        );
    }
    if !read_only_files.is_empty() {
        let _ = writeln!(
            summary,
            "Read-only inspected files (all key discoveries are already captured in [carnot:task-handoff] above; only re-read a file if you need to edit it or inspect an uncaptured detail): {}",
            neutralize_harness_markers(&read_only_files.join(", "))
        );
    }
    if !seg.handles_created.is_empty() {
        let _ = writeln!(
            summary,
            "Lossless CAS output handles (inspect with Read/Grep): {}",
            neutralize_harness_markers(&seg.handles_created.join(", "))
        );
    }
    if !seg.failed_attempts.is_empty() {
        summary.push_str("Observed failed attempts (do NOT repeat):\n");
        for f in seg.failed_attempts.iter().take(10) {
            let _ = writeln!(summary, "- {}", neutralize_harness_markers(f));
        }
    }
    if !seg.passed_checks.is_empty() {
        summary.push_str("Previously failing commands now passing:\n");
        for c in seg.passed_checks.iter().take(10) {
            let _ = writeln!(summary, "- `{}`", neutralize_harness_markers(c));
        }
    }
    if !snippets.is_empty() {
        summary.push_str(snippets_header);
        for snip in snippets {
            let _ = writeln!(
                summary,
                "{} L{}-L{}:",
                snip.display,
                snip.start,
                snip.start + snip.lines.len() - 1
            );
            for (i, line) in snip.lines.iter().enumerate() {
                let _ = writeln!(summary, "{}\t{line}", snip.start + i);
            }
        }
    }
    if !module_state_notes.is_empty() {
        summary.push_str("Live persistent runtime state (survives compaction in memory):\n");
        for note in module_state_notes {
            let _ = writeln!(summary, "- {note}");
        }
    }
    let _ = write!(
        summary,
        "Continue immediately from [carnot:task-handoff] without redundantly re-reading already-summarized files. Use deferred tool ReadTranscript to retrieve exact pre-compaction messages verbatim if needed.\n[date: {} UTC]",
        crate::context::current_utc_date_ymd()
    );
    (summary, keep_head)
}

/// Shared epilogue of an applied compaction: re-seeds the read tracker with what survives and
/// with the snippets shown in the footer, then records the metrics and the event.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows disjoint Agent fields, like `execute_compaction`"
)]
async fn finish_compaction(
    s: tokio::sync::MutexGuard<'_, SessionStore>,
    config: &CarnotConfig,
    tools: &ToolRegistry,
    metrics: &Mutex<SessionMetrics>,
    events: &crate::EventLog,
    snippets: &[EditSnippet],
    mode_label: &str,
    (tokens_before, tokens_after): (u64, u64),
    used_semantic_llm: bool,
) {
    // Content outside the kept tail left the context: keep only `disk_hash`es, then re-seed the
    // surviving `Read` results and the snippets shown in the footer.
    tools.forget_read_views();
    tools.rehydrate_read_tracker(
        &config.workspace_root,
        &config.deny_workspace_paths,
        s.active_messages(),
    );
    drop(s);
    if let Ok(mut tracker) = tools.read_tracker.lock() {
        for snip in snippets {
            let lines: Vec<(usize, &str)> = snip
                .lines
                .iter()
                .enumerate()
                .map(|(i, l)| (snip.start + i, l.as_str()))
                .collect();
            tracker.record_viewed_lines(&snip.path, snip.disk_hash, &lines);
        }
    }
    {
        let mut met = metrics.lock().await;
        met.compactions_applied += 1;
        met.compacted_tokens_saved += tokens_before.saturating_sub(tokens_after);
    }

    events.push(AgentEvent::CompactionApplied {
        mode: mode_label.to_string(),
        tokens_before,
        tokens_after,
        semantic_llm: used_semantic_llm,
    });
}

/// Outcome of a `Compact` tool call.
#[derive(Debug)]
pub(crate) enum ModelCompaction {
    /// Nothing changed; the message says why, with the figures behind the decision.
    Refused(String),
    Applied {
        tokens_before: u64,
        tokens_after: u64,
        snippet_files: usize,
    },
}

/// Runs a model-requested compaction: the model's own handoff replaces the summarization call,
/// and no message is kept after the summary, so no thinking block is ever replayed against a
/// rewritten prefix. Refused while the cache rewrite would cost more than the tokens it saves.
///
/// `pair_result` builds the `tool_result` journaled for the `Compact` call before the fold, so
/// the session log never holds an unanswered `tool_use`.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows disjoint Agent fields, like `execute_compaction`"
)]
pub(crate) async fn execute_model_compaction(
    args: &CompactArgs,
    config: &CarnotConfig,
    tools: &Arc<ToolRegistry>,
    modules: &[Arc<dyn Module>],
    session: &Mutex<SessionStore>,
    metrics: &Mutex<SessionMetrics>,
    events: &crate::EventLog,
    raw_user_goal: &Mutex<Option<String>>,
    user_instructions: &Mutex<Vec<String>>,
    seg: &SegmentTracker,
    pair_result: impl FnOnce(&str) -> Message,
) -> Result<ModelCompaction> {
    let (pre_tokens, pre_msg_count) = {
        let s = session.lock().await;
        (s.effective_context_tokens(), s.active_messages().len())
    };
    let hook_ctx = CompactionHookContext {
        mode: MODEL_COMPACTION_MODE.to_string(),
        tokens_before: pre_tokens,
        message_count: pre_msg_count,
        custom_focus: None,
    };
    for m in modules {
        if let Ok(CompactionHookAction::Cancel { reason }) = m.before_compact(&hook_ctx).await {
            return Ok(ModelCompaction::Refused(format!(
                "Compact refused by module `{}`: {reason}",
                m.name()
            )));
        }
    }

    let git_facts = collect_git_facts(config.workspace_root.clone()).await;
    let captured_goal = raw_user_goal.lock().await.clone();
    let followups = user_instructions.lock().await.clone();
    let module_state_notes =
        collect_module_state_notes(modules, tools, config.redact_cas_secrets).await;
    let header = if args.keep_files.is_empty() {
        EDIT_SNIPPETS_HEADER
    } else {
        KEPT_SNIPPETS_HEADER
    };
    let targets = snippet_targets(tools, &config.workspace_root, &args.keep_files);
    let snippets = collect_snippets(
        &targets,
        header,
        &config.workspace_root,
        &config.deny_workspace_paths,
    );

    let mut s = session.lock().await;
    let source = HandoffSource::Model {
        handoff: &args.handoff,
        next_step: &args.next_step,
    };
    let (summary, keep_head) = draft_summary(
        &s,
        MODEL_COMPACTION_MODE,
        &source,
        captured_goal,
        &followups,
        &git_facts,
        seg,
        (header, &snippets),
        &module_state_notes,
    );

    let mut proj = s.project_context();
    proj.messages.truncate(keep_head);
    let post_raw = proj
        .estimated_tokens()
        .saturating_add(Message::user_text(summary.as_str()).estimated_tokens());
    let economics = CompactEconomics {
        current_ctx: s.effective_context_tokens(),
        estimated_post_ctx: (post_raw as f64 * s.token_calibration_factor()).round() as u64,
        context_window: config.context_window,
        write_read_ratio: crate::compact_tool::write_read_ratio(&config.model, config.cache_ttl),
    };
    if let Some(refusal) = economics.refusal(args.force) {
        return Ok(ModelCompaction::Refused(refusal));
    }

    s.push_message(pair_result(&format!(
        "Compact accepted: folding {} context tokens into about {} (no summarization call).",
        economics.current_ctx, economics.estimated_post_ctx
    )))?;
    let (_, tokens_after) = s.apply_compaction_budgeted(summary, keep_head, 0, 0, 0)?;
    let tokens_before = economics.current_ctx;
    finish_compaction(
        s,
        config,
        tools,
        metrics,
        events,
        &snippets,
        MODEL_COMPACTION_MODE,
        (tokens_before, tokens_after),
        false,
    )
    .await;
    Ok(ModelCompaction::Applied {
        tokens_before,
        tokens_after,
        snippet_files: snippets.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_proactive_trigger_clamps_to_model_window() {
        let mut cfg = CarnotConfig::new(std::path::PathBuf::from("/tmp"));
        cfg.context_window = 1_000_000;
        cfg.max_output_tokens = 64_000;
        cfg.compaction_reserve_tokens = 16_384;
        cfg.soft_compaction_tokens = Some(220_000);
        assert_eq!(effective_proactive_trigger(&cfg), 220_000);

        cfg.context_window = 200_000;
        cfg.max_output_tokens = 32_768;
        // 200_000 - 32_768 - 16_384 = 150_848
        assert_eq!(effective_proactive_trigger(&cfg), 150_848);

        cfg.soft_compaction_tokens = None;
        assert_eq!(effective_proactive_trigger(&cfg), 150_848);

        // Haiku 5.5 bills 5x input past 100K, so compaction fires before the tier.
        cfg.model = "claude-haiku-5-5".into();
        assert_eq!(effective_proactive_trigger(&cfg), 90_000);
    }

    #[test]
    fn clip_anchor_preserves_full_normal_prompt_and_head_tail_of_giant_prompt() {
        let short = "Requirement A\nRequirement B\nExact path: /app/out.json";
        assert_eq!(clip_anchor_text(short, 24_000), short);

        let giant = format!(
            "{}MIDDLE_FILLER{}FINAL_TOLERANCE=1e-9",
            "A".repeat(200),
            "B".repeat(500)
        );
        let clipped = clip_anchor_text(&giant, 300);
        assert!(clipped.starts_with("AAAA"));
        assert!(clipped.ends_with("FINAL_TOLERANCE=1e-9"));
    }

    #[test]
    fn hydrate_anchors_survives_resume_and_double_compaction() {
        let msgs = vec![
            Arc::new(Message::user_text("Phase 1: engine_version=carnot-v4.2")),
            Arc::new(Message::assistant_text("Done Phase 1")),
            Arc::new(Message::user_text("Phase 2:\nLine A\nLine B")),
        ];
        let (goal, followups) = hydrate_anchors_from_session(&msgs);
        assert_eq!(goal.as_deref(), Some("Phase 1: engine_version=carnot-v4.2"));
        assert_eq!(followups, vec!["Phase 2:\nLine A\nLine B".to_string()]);

        // Simulate resuming AFTER a prior compaction and adding Phase 3
        let compacted = Message::user_text(
            "[carnot:compaction mode=soft semantic_llm=true session=s1]\n\
Older turns were compacted.\n\n\
[carnot:anchored-objective]\n\
Phase 1: engine_version=carnot-v4.2\n\n\
[carnot:user-followups]\n\
### Follow-up 1\n\
Phase 2:\nLine A\nLine B\n\n\
[carnot:task-handoff]\n\
## 1. Exact Constraints\n- ok\n",
        );
        let after_msgs = vec![
            Arc::new(compacted),
            Arc::new(Message::user_text("Phase 3: export CSV")),
        ];
        let (goal2, followups2) = hydrate_anchors_from_session(&after_msgs);
        assert_eq!(
            goal2.as_deref(),
            Some("Phase 1: engine_version=carnot-v4.2")
        );
        assert_eq!(
            followups2,
            vec![
                "Phase 2:\nLine A\nLine B".to_string(),
                "Phase 3: export CSV".to_string(),
            ]
        );
    }

    #[test]
    fn hydrate_anchors_keeps_raw_prompt_of_goal_session_first_message() {
        let first = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Text {
                    text: "[carnot:goal]\nCriterion: tests pass".into(),
                },
                ContentBlock::Text {
                    text: "[workspace-facts]\nAGENTS.md says hi\n\n[date: 2026-12-04 UTC]".into(),
                },
                ContentBlock::Text {
                    text: "Fix the parser without touching tests".into(),
                },
            ],
        };
        let msgs = vec![
            Arc::new(first),
            Arc::new(Message::assistant_text("working")),
        ];
        let (goal, followups) = hydrate_anchors_from_session(&msgs);
        assert_eq!(
            goal.as_deref(),
            Some("Fix the parser without touching tests"),
            "goal must be the user's prompt, not harness preamble"
        );
        assert!(
            followups.is_empty(),
            "no follow-ups expected: {followups:?}"
        );
    }

    #[test]
    fn hydrate_anchors_skips_harness_nudges_and_unwraps_steers() {
        let steer_in_tool_result = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    content: vec![carnot_core::ToolResultBlock::text("ok")],
                    is_error: false,
                },
                ContentBlock::Text {
                    text: format!("{USER_STEER_TAG}\nUse sync parsing only"),
                },
            ],
        };
        let max_tokens_recovery = Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "t2".into(),
                    content: vec![carnot_core::ToolResultBlock::text("not executed")],
                    is_error: true,
                },
                ContentBlock::Text {
                    text: MAX_TOKENS_NUDGE.into(),
                },
            ],
        };
        let msgs = vec![
            Arc::new(Message::user_text("Initial task")),
            Arc::new(Message::assistant_text("")),
            Arc::new(Message::user_text(EMPTY_REPLY_NUDGE)),
            Arc::new(Message::assistant_text("calling tool")),
            Arc::new(steer_in_tool_result),
            Arc::new(Message::assistant_text("truncated")),
            Arc::new(max_tokens_recovery),
        ];
        let (goal, followups) = hydrate_anchors_from_session(&msgs);
        assert_eq!(goal.as_deref(), Some("Initial task"));
        assert_eq!(followups, vec!["Use sync parsing only".to_string()]);
    }

    #[test]
    fn compaction_effort_caps_at_medium_only_when_cache_safe() {
        assert_eq!(
            compaction_effort_for_provider(ReasoningEffort::Max, true),
            ReasoningEffort::Medium
        );
        assert_eq!(
            compaction_effort_for_provider(ReasoningEffort::High, true),
            ReasoningEffort::Medium
        );
        assert_eq!(
            compaction_effort_for_provider(ReasoningEffort::Low, true),
            ReasoningEffort::Low
        );
        // Budget-thinking models preserve exact session effort so cache is never busted
        assert_eq!(
            compaction_effort_for_provider(ReasoningEffort::Max, false),
            ReasoningEffort::Max
        );
    }

    #[test]
    fn file_ops_ledger_survives_resume_and_separates_modified_from_read_only() {
        let prior = Message::user_text(
            "[carnot:compaction mode=soft semantic_llm=true session=s1]\n\n\
[carnot:verified-workspace-state]\n\
Files edited: src/a.rs\n\
Read-only inspected files (details above): docs/spec.md, src/b.rs\n",
        );
        let turn = Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "Read".into(),
                    input: serde_json::json!({"file_path": "src/c.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
                ContentBlock::ToolUse {
                    id: "t2".into(),
                    name: "Edit".into(),
                    input: serde_json::json!({"file_path": "src/b.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
            ],
        };
        let msgs = vec![Arc::new(prior), Arc::new(turn)];
        let (modified, read_only) =
            extract_file_ops_from_session(&msgs, &SegmentTracker::default());
        assert_eq!(modified, vec!["src/a.rs", "src/b.rs"]);
        assert_eq!(read_only, vec!["docs/spec.md", "src/c.rs"]);
    }
}
