//! Anthropic Messages wire request body construction and content-block encoding.

use super::{API_ID, AnthropicProvider, AnthropicWireHook};
use crate::ProviderRequest;
use crate::compat::{can_replay_origin, normalize_tool_call_id};
use carnot_core::{CacheTtl, ContentBlock, ReasoningEffort, Role, ToolResultBlock};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

impl AnthropicProvider {
    /// Builds the Anthropic JSON body with:
    ///   - 4-breakpoint cache planning (Hybrid 1h static / 5m rolling tail) placed strictly on
    ///     the last non-thinking block
    ///   - Native `defer_loading` + server `tool_search_tool_regex_20251119` when deferred tools exist
    ///   - `eager_input_streaming: true` on `Edit` and `Write` for lower TTFT on large edits
    ///   - Origin-aware replay: strips foreign `Thinking` signatures / foreign `Opaque` blocks
    ///   - Valid Anthropic role alternation & native `role: "system"` placement
    ///   - `output_config.effort` + declarative `body_patch`
    pub fn build_body(&self, req: &ProviderRequest) -> Value {
        let cache_ctrl = |ttl: CacheTtl| match ttl {
            CacheTtl::Short => json!({"type": "ephemeral", "ttl": "5m"}),
            CacheTtl::Long | CacheTtl::Hybrid => json!({"type": "ephemeral", "ttl": "1h"}),
        };
        let static_cc = cache_ctrl(req.cache_ttl.static_prefix_tier());
        let conv_cc = cache_ctrl(req.cache_ttl.conversation_tier());

        let has_deferred = req.tools.iter().any(|t| t.defer_loading);
        let compat = self.spec.effective_compat(&req.model);
        let want_native_search =
            req.native_web.search && compat.supports_native_web_search.unwrap_or(false);
        let want_native_fetch =
            req.native_web.fetch && compat.supports_native_web_fetch.unwrap_or(false);
        let mut tools_json: Vec<Value> = Vec::with_capacity(
            req.tools.len()
                + usize::from(has_deferred)
                + usize::from(want_native_search)
                + usize::from(want_native_fetch),
        );
        if has_deferred {
            tools_json.push(json!({
                "type": "tool_search_tool_regex_20251119",
                "name": "tool_search_tool_regex",
            }));
        }
        if want_native_search {
            let mut ws = json!({
                "type": compat
                    .native_web_search_type
                    .as_deref()
                    .unwrap_or("web_search_20250305"),
                "name": "web_search",
                "max_uses": req.native_web.max_uses.unwrap_or(5).max(1),
            });
            if let Some(m) = ws.as_object_mut() {
                if !req.native_web.allowed_domains.is_empty() {
                    m.insert(
                        "allowed_domains".into(),
                        json!(req.native_web.allowed_domains),
                    );
                } else if !req.native_web.blocked_domains.is_empty() {
                    m.insert(
                        "blocked_domains".into(),
                        json!(req.native_web.blocked_domains),
                    );
                }
            }
            tools_json.push(ws);
        }
        if want_native_fetch {
            let mut wf = json!({
                "type": compat
                    .native_web_fetch_type
                    .as_deref()
                    .unwrap_or("web_fetch_20250910"),
                "name": "web_fetch",
                "max_uses": req.native_web.max_uses.unwrap_or(5).max(1),
                "max_content_tokens": req.native_web.max_content_tokens.unwrap_or(12_000).max(512),
            });
            if let Some(m) = wf.as_object_mut() {
                if !req.native_web.allowed_domains.is_empty() {
                    m.insert(
                        "allowed_domains".into(),
                        json!(req.native_web.allowed_domains),
                    );
                } else if !req.native_web.blocked_domains.is_empty() {
                    m.insert(
                        "blocked_domains".into(),
                        json!(req.native_web.blocked_domains),
                    );
                }
            }
            tools_json.push(wf);
        }
        let wire_hook = self.wire_hook();
        let allow_eager = compat.supports_eager_input_streaming.unwrap_or(true);
        let require_sig = compat.requires_thinking_signature.unwrap_or(true);
        for t in &req.tools {
            let wire_name =
                wire_hook.map_or(t.name.as_str(), |h| h.map_outgoing_tool_name(&t.name));
            let mut obj = json!({
                "name": wire_name,
                "description": t.description,
                "input_schema": t.input_schema,
            });
            if let Some(m) = obj.as_object_mut() {
                if t.defer_loading {
                    m.insert("defer_loading".into(), json!(true));
                }
                if allow_eager && matches!(wire_name, "Edit" | "Write") {
                    m.insert("eager_input_streaming".into(), json!(true));
                }
            }
            tools_json.push(obj);
        }

        let allow_sys_role = self.supports_mid_system_role(&req.model);
        // Third field: block count of the wire message right after the checkpoint message's
        // blocks, so BP3 lands on the checkpoint's own last block even after later merges.
        let mut wire_messages: Vec<(String, Vec<Value>, Option<usize>)> =
            Vec::with_capacity(req.messages.len());
        // Block count of `wire_messages[0]` right after `req.messages[0]` is encoded, so BP2 stays
        // pinned on the Turn-1 head even when `req.messages[1]` (e.g. a post-compaction summary)
        // merges into the same leading `user` wire message.
        let mut turn1_head_end: Option<usize> = None;

        for (idx, msg) in req.messages.iter().enumerate() {
            let is_cp = req.checkpoint_index == Some(idx);
            let blocks = encode_blocks(
                &msg.content,
                &self.spec.provider_id,
                &req.model,
                require_sig,
                wire_hook,
            );
            if blocks.is_empty() {
                if is_cp && let Some((_, prev_blocks, prev_cp)) = wire_messages.last_mut() {
                    *prev_cp = Some(prev_blocks.len());
                }
                continue;
            }

            if msg.role == Role::System {
                let prev_is_user = wire_messages.last().is_some_and(|(r, _, _)| r == "user");
                let next_ok = req
                    .messages
                    .get(idx + 1)
                    .is_none_or(|m| m.role == Role::Assistant);
                let cp_end = is_cp.then_some(blocks.len());
                if allow_sys_role && prev_is_user && next_ok && !wire_messages.is_empty() {
                    wire_messages.push(("system".into(), blocks, cp_end));
                } else if let Some((r, prev_blocks, prev_cp)) = wire_messages.last_mut() {
                    if r == "user" {
                        prev_blocks.extend(blocks);
                        if is_cp {
                            *prev_cp = Some(prev_blocks.len());
                        }
                    } else {
                        wire_messages.push(("user".into(), blocks, cp_end));
                    }
                } else {
                    wire_messages.push(("user".into(), blocks, cp_end));
                }
                continue;
            }

            let role_str = match msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::System => unreachable!(),
            };

            let merging_into_first = wire_messages.len() == 1;
            if let Some((prev_role, prev_blocks, prev_cp)) = wire_messages.last_mut()
                && prev_role == role_str
            {
                if role_str == "user" {
                    let is_tool_result =
                        |b: &Value| b.get("type").and_then(Value::as_str) == Some("tool_result");
                    // Moving new tool results ahead of earlier text shifts the checkpoint's end.
                    let reorders = blocks.iter().any(is_tool_result)
                        && prev_blocks.iter().any(|b| !is_tool_result(b));
                    let mut merged = Vec::with_capacity(prev_blocks.len() + blocks.len());
                    merged.append(prev_blocks);
                    merged.extend(blocks);
                    let (trs, others): (Vec<Value>, Vec<Value>) =
                        merged.into_iter().partition(is_tool_result);
                    prev_blocks.extend(trs);
                    prev_blocks.extend(others);
                    if reorders {
                        if prev_cp.is_some() {
                            *prev_cp = Some(prev_blocks.len());
                        }
                        if merging_into_first {
                            turn1_head_end = None;
                        }
                    }
                } else {
                    prev_blocks.extend(blocks);
                }
                if is_cp {
                    *prev_cp = Some(prev_blocks.len());
                }
                continue;
            }
            let cp_end = is_cp.then_some(blocks.len());
            wire_messages.push((role_str.into(), blocks, cp_end));
            if idx == 0 && wire_messages.len() == 1 && role_str == "user" {
                turn1_head_end = Some(wire_messages[0].1.len());
            }
        }

        drop_unanswered_server_tool_uses(&mut wire_messages);
        if let Ok(unreadable) = self.unreadable_searches.lock()
            && !unreadable.is_empty()
        {
            replace_unreadable_searches(&mut wire_messages, &unreadable);
        }

        // BP1 (static prefix tier -> 1h in Hybrid): single breakpoint on static system prompt
        // caches `tools` + `static_system_prompt` together (since both are frozen in Carnot),
        // freeing a full cache_control slot for Turn-1 (AGENTS.md + workspace-facts + goal) on 1h!
        //
        // When an optional wire hook overrides `system` blocks, relocate Carnot's static system
        // prompt to index 0 of the first user message with BP1 attached so the 4-slot monotonic
        // TTL ladder stays intact.
        let mut moved_prefix_idx: Option<usize> = None;
        let system_blocks = if let Some(mut sys) =
            wire_hook.and_then(|h| h.override_system_blocks(first_user_text(&wire_messages)))
        {
            if !req.static_system_prompt.is_empty() {
                if let Some((idx, (_, blocks, _))) = wire_messages
                    .iter_mut()
                    .enumerate()
                    .find(|(_, (r, _, _))| r == "user")
                {
                    blocks.insert(
                        0,
                        json!({
                            "type": "text",
                            "text": req.static_system_prompt,
                            "cache_control": static_cc,
                        }),
                    );
                    moved_prefix_idx = Some(idx);
                    if idx == 0 {
                        turn1_head_end = turn1_head_end.map(|n| n + 1);
                        if let Some(cp_end) = wire_messages[0].2.as_mut() {
                            *cp_end += 1;
                        }
                    }
                } else {
                    sys.push(json!({
                        "type": "text",
                        "text": req.static_system_prompt,
                        "cache_control": static_cc,
                    }));
                }
            } else if let Some(obj) = sys.last_mut().and_then(Value::as_object_mut) {
                obj.insert("cache_control".into(), static_cc.clone());
            }
            sys
        } else {
            vec![json!({
                "type": "text",
                "text": req.static_system_prompt,
                "cache_control": static_cc,
            })]
        };

        let last_idx = wire_messages.len().saturating_sub(1);
        let rolling_bp_idx = if req.skip_tail_cache_write {
            // One-shot compaction call: hit the warm prefix cached on the previous turn
            // (`last_idx - 2`) without paying a 1.25x/2.0x cache-write surcharge on the
            // discarded tail + compaction prompt.
            last_idx.checked_sub(2)
        } else {
            Some(last_idx)
        };
        let msg_count = wire_messages.len();
        // 4-slot monotonic TTL ladder (1h -> 1h -> 5m -> 5m in Hybrid, max 4 blocks total):
        //   BP1: system[0] (or moved static prompt in subscription mode) (`static_cc` = 1h)
        //   BP2: end of Turn-1 head in messages[0] (`static_cc` = 1h) — covers AGENTS.md +
        //        workspace-facts + goal, staying pinned even when a compaction summary merges
        //        into messages[0]
        //   BP3: end of the checkpoint message's own blocks (`conv_cc` = 5m), including a
        //        compaction summary merged after BP2 in messages[0], falling back to the latest
        //        earlier message (>0) with an eligible non-thinking block
        //   BP4: rolling_bp_idx > 0 (`conv_cc` = 5m), falling back similarly if tail is thinking-only
        let mut bp2_end: Option<usize> = None;
        if msg_count > 0 {
            let start = usize::from(moved_prefix_idx == Some(0));
            let len = wire_messages[0].1.len();
            let end = turn1_head_end.map_or(len, |n| n.min(len));
            let skip_tail = req.skip_tail_cache_write && msg_count == 1;
            if !(skip_tail && end == len)
                && attach_bp_in_slice(&mut wire_messages[0].1, start, end, &static_cc)
            {
                bp2_end = Some(end);
            } else if !skip_tail
                && end < len
                && attach_bp_in_slice(&mut wire_messages[0].1, start, len, &static_cc)
            {
                bp2_end = Some(len);
            }
        }
        let mut bp3_target: Option<(usize, usize, usize)> = None;
        if msg_count > 0
            && let Some(end) = wire_messages[0].2
        {
            let start = bp2_end.unwrap_or_else(|| usize::from(moved_prefix_idx == Some(0)));
            let len = wire_messages[0].1.len();
            let end = end.min(len);
            let cp_ok = end > start && (last_idx > 0 || !req.skip_tail_cache_write);
            if cp_ok {
                bp3_target = Some((0, start, end));
            }
        }
        for (idx, (_, blocks, cp_end)) in wire_messages.iter().enumerate().skip(1) {
            let len = blocks.len();
            if let Some(end) = *cp_end {
                let end = end.min(len);
                let cp_ok = if idx == last_idx {
                    !req.skip_tail_cache_write && end < len
                } else if Some(idx) == rolling_bp_idx {
                    end < len
                } else {
                    true
                };
                if cp_ok {
                    let start = usize::from(moved_prefix_idx == Some(idx));
                    bp3_target = Some((idx, start, end));
                }
            }
        }
        let mut bp3_msg0_end: Option<usize> = None;
        if let Some((cp_idx, start, end)) = bp3_target {
            if attach_bp_in_slice(&mut wire_messages[cp_idx].1, start, end, &conv_cc) {
                if cp_idx == 0 {
                    bp3_msg0_end = Some(end);
                }
            } else {
                for fallback in (1..cp_idx).rev() {
                    let fb_start = usize::from(moved_prefix_idx == Some(fallback));
                    let fb_len = wire_messages[fallback].1.len();
                    if attach_bp_in_slice(
                        &mut wire_messages[fallback].1,
                        fb_start,
                        fb_len,
                        &conv_cc,
                    ) {
                        break;
                    }
                }
            }
        }
        if let Some(r_idx) = rolling_bp_idx {
            if r_idx > 0 {
                for idx in (1..=r_idx).rev() {
                    let start = usize::from(moved_prefix_idx == Some(idx));
                    let len = wire_messages[idx].1.len();
                    if attach_bp_in_slice(&mut wire_messages[idx].1, start, len, &conv_cc) {
                        break;
                    }
                }
            } else if msg_count > 0 && !req.skip_tail_cache_write {
                let start = bp3_msg0_end
                    .or(bp2_end)
                    .unwrap_or_else(|| usize::from(moved_prefix_idx == Some(0)));
                let len = wire_messages[0].1.len();
                if start < len {
                    attach_bp_in_slice(&mut wire_messages[0].1, start, len, &conv_cc);
                }
            }
        }
        let mut final_messages: Vec<Value> = wire_messages
            .into_iter()
            .map(|(role, blocks, _)| {
                Value::from_iter([("role", role.into()), ("content", Value::Array(blocks))])
            })
            .collect();

        // Append ephemeral per-turn notes AFTER all `cache_control` breakpoints are placed so
        // BP2/BP4 always sit strictly on persisted blocks and transient notes stay uncached!
        if !req.ephemeral_tail_notes.is_empty() {
            let note_blocks: Vec<Value> = req
                .ephemeral_tail_notes
                .iter()
                .filter(|n| !n.trim().is_empty())
                .map(|n| json!({"type": "text", "text": n}))
                .collect();
            if !note_blocks.is_empty() {
                // A trailing `system` turn may only end the array or precede an assistant turn,
                // so the notes join it instead of following it as a new user turn (HTTP 400).
                let append_to_last = matches!(
                    final_messages
                        .last()
                        .and_then(|m| m.get("role"))
                        .and_then(Value::as_str),
                    Some("user" | "system")
                );
                if append_to_last
                    && let Some(arr) = final_messages
                        .last_mut()
                        .and_then(|m| m.get_mut("content"))
                        .and_then(Value::as_array_mut)
                {
                    arr.extend(note_blocks);
                } else {
                    final_messages.push(Value::from_iter([
                        ("role", "user".into()),
                        ("content", Value::Array(note_blocks)),
                    ]));
                }
            }
        }

        let mut body = json!({
            "model": req.model,
            "max_tokens": req.max_output_tokens,
            "stream": true,
        });

        if let Some(m) = body.as_object_mut() {
            let disable_tools = req.disable_tool_use && !tools_json.is_empty();
            m.insert("system".into(), Value::Array(system_blocks));
            m.insert("tools".into(), Value::Array(tools_json));
            m.insert("messages".into(), Value::Array(final_messages));
            if disable_tools {
                m.insert("tool_choice".into(), json!({ "type": "none" }));
            }
            if self.supports_effort(&req.model) {
                let effort_str = match req.effort {
                    ReasoningEffort::Xhigh if !self.supports_xhigh(&req.model) => "high",
                    effort => effort.as_str(),
                };
                m.insert("output_config".into(), json!({ "effort": effort_str }));
            }
            match self.thinking_mode(&req.model) {
                Some("adaptive") => {
                    m.insert("thinking".into(), json!({ "type": "adaptive" }));
                }
                Some("budget") => {
                    let desired: u32 = match req.effort {
                        ReasoningEffort::Low => 2_048,
                        ReasoningEffort::Medium => 6_144,
                        ReasoningEffort::High => 12_288,
                        ReasoningEffort::Xhigh => 20_480,
                        ReasoningEffort::Max => 31_999,
                    };
                    let max_allowed = req.max_output_tokens.saturating_sub(1);
                    if max_allowed >= 1_024 {
                        let budget = desired.clamp(1_024, max_allowed);
                        m.insert(
                            "thinking".into(),
                            json!({ "type": "enabled", "budget_tokens": budget }),
                        );
                    }
                }
                _ => {}
            }
            let diag_key = req
                .diagnosis_session_id
                .as_deref()
                .unwrap_or(&req.session_id);
            if self.cache_diagnosis
                && let Ok(guard) = self.last_message_id.lock()
                && let Some(prev_id) = guard.get(diag_key)
            {
                m.insert(
                    "diagnostics".into(),
                    json!({ "previous_message_id": prev_id }),
                );
            }
        }
        self.spec.apply_body_patches(&req.model, &mut body);
        body
    }
}

/// Attaches `cache_control` to the last non-thinking / non-server-tool-use block in `start..end`.
/// Returns `true` if a block in the slice was marked (or already held a breakpoint).
fn attach_bp_in_slice(blocks: &mut [Value], start: usize, end: usize, cc: &Value) -> bool {
    let Some(slice) = blocks.get_mut(start..end) else {
        return false;
    };
    let Some(target) = slice.iter_mut().rev().find(|b| {
        !matches!(
            b.get("type").and_then(Value::as_str),
            Some("thinking" | "redacted_thinking" | "server_tool_use")
        )
    }) else {
        return false;
    };
    if let Some(obj) = target.as_object_mut() {
        obj.entry("cache_control").or_insert_with(|| cc.clone());
        return true;
    }
    false
}

fn first_user_text(messages: &[(String, Vec<Value>, Option<usize>)]) -> &str {
    messages
        .iter()
        .find(|(role, _, _)| role == "user")
        .and_then(|(_, blocks, _)| {
            blocks.iter().find_map(|b| {
                (b.get("type").and_then(Value::as_str) == Some("text"))
                    .then(|| b.get("text").and_then(Value::as_str))
                    .flatten()
            })
        })
        .unwrap_or("")
}

fn encode_blocks(
    blocks: &[ContentBlock],
    provider_id: &str,
    model: &str,
    require_thinking_signature: bool,
    wire_hook: Option<&dyn AnthropicWireHook>,
) -> Vec<Value> {
    blocks
        .iter()
        .filter_map(|b| match b {
            // A citation-only text block streams no text; Anthropic rejects an empty or
            // blank text block on replay, which would break every later turn of the session.
            ContentBlock::Text { text } if text.trim().is_empty() => None,
            ContentBlock::Text { text } => Some(json!({"type": "text", "text": text})),
            ContentBlock::Thinking {
                thinking,
                signature,
                origin,
            } => {
                // Prevent HTTP 400 after MaxTokens mid-thinking truncation: Claude requires a
                // cryptographic signature on every replayed thinking block, while unsigned
                // Anthropic-compatible gateways can set `requires_thinking_signature: false`.
                if require_thinking_signature && signature.is_none() {
                    return None;
                }
                let ok = can_replay_origin(
                    origin.as_ref(),
                    API_ID,
                    provider_id,
                    model,
                    signature.is_some(),
                );
                if !ok {
                    return None;
                }
                let mut o = json!({"type": "thinking", "thinking": thinking});
                if let Some(sig) = signature
                    && let Some(m) = o.as_object_mut()
                {
                    m.insert("signature".into(), json!(sig));
                }
                Some(o)
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some(json!({
                "type": "tool_use",
                "id": normalize_tool_call_id(id),
                "name": wire_hook.map_or(name.as_str(), |h| h.map_outgoing_tool_name(name)),
                "input": input,
            })),
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                let inner: Vec<Value> = content
                    .iter()
                    .map(|tb| match tb {
                        ToolResultBlock::Text { text } => json!({"type": "text", "text": text}),
                        ToolResultBlock::Image {
                            media_type,
                            data_base64,
                        } => json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": data_base64,
                            }
                        }),
                    })
                    .collect();
                Some(Value::from_iter([
                    ("type", "tool_result".into()),
                    ("tool_use_id", normalize_tool_call_id(tool_use_id).into()),
                    ("content", Value::Array(inner)),
                    ("is_error", (*is_error).into()),
                ]))
            }
            ContentBlock::Image {
                media_type,
                data_base64,
            } => Some(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": data_base64,
                }
            })),
            ContentBlock::Opaque { raw, origin } => {
                // Never replay foreign opaque blocks (e.g. OpenAI Responses encrypted reasoning)!
                let is_legacy_anthropic = origin.is_none()
                    && matches!(
                        raw.get("type").and_then(Value::as_str),
                        Some(
                            "redacted_thinking"
                                | "server_tool_use"
                                | "web_search_tool_result"
                                | "web_fetch_tool_result"
                        )
                    );
                if can_replay_origin(
                    origin.as_ref(),
                    API_ID,
                    provider_id,
                    model,
                    is_legacy_anthropic,
                ) {
                    Some(raw.clone())
                } else {
                    None
                }
            }
        })
        .collect()
}

/// Drops `server_tool_use` blocks whose result appears nowhere in the request.
///
/// A response can end right after one (seen with `tool_search_tool_regex` following a client
/// `tool_use`); replaying it unanswered is an HTTP 400 on every later request of the session.
/// The last message is kept whole: after `pause_turn` its pending call is what the API resumes,
/// and the result of an earlier call may sit in a later assistant message.
fn drop_unanswered_server_tool_uses(messages: &mut [(String, Vec<Value>, Option<usize>)]) {
    let answered: HashSet<String> = messages
        .iter()
        .flat_map(|(_, blocks, _)| blocks)
        .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect();
    let Some((_, earlier)) = messages.split_last_mut() else {
        return;
    };
    for (_, blocks, _) in earlier {
        blocks.retain(|b| {
            b.get("type").and_then(Value::as_str) != Some("server_tool_use")
                || b.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| answered.contains(id))
        });
    }
}

/// `tool_use_id` of every `web_search_tool_result` in a request body.
pub(super) fn search_result_ids(body: &Value) -> Vec<String> {
    body.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("web_search_tool_result"))
        .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
}

/// Replaces each web search listed in `unreadable` with a text block naming its query and sources.
///
/// The page text exists only in `encrypted_content`; the model's own words about it are kept.
fn replace_unreadable_searches(
    messages: &mut [(String, Vec<Value>, Option<usize>)],
    unreadable: &HashSet<String>,
) {
    let mut queries: HashMap<String, String> = HashMap::new();
    for (_, blocks, checkpoint_end) in messages {
        let old = std::mem::take(blocks);
        let old_end = checkpoint_end.take();
        for (idx, block) in old.into_iter().enumerate() {
            if old_end == Some(idx) {
                *checkpoint_end = Some(blocks.len());
            }
            let kind = block.get("type").and_then(Value::as_str);
            let id_key = if kind == Some("server_tool_use") {
                "id"
            } else {
                "tool_use_id"
            };
            let id = block
                .get(id_key)
                .and_then(Value::as_str)
                .filter(|id| unreadable.contains(*id));
            match (kind, id) {
                (Some("server_tool_use"), Some(id)) => {
                    let query = block.pointer("/input/query").and_then(Value::as_str);
                    queries.insert(id.to_owned(), query.unwrap_or_default().to_owned());
                }
                (Some("web_search_tool_result"), Some(id)) => {
                    let query = queries.get(id).map_or("", String::as_str);
                    blocks.push(search_as_text(query, &block));
                }
                _ => blocks.push(block),
            }
        }
        if old_end.is_some() && checkpoint_end.is_none() {
            *checkpoint_end = Some(blocks.len());
        }
    }
}

fn search_as_text(query: &str, result: &Value) -> Value {
    let mut text = format!("Web search results for {query:?} (page contents no longer available):");
    for source in result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let field = |key: &str| source.get(key).and_then(Value::as_str).unwrap_or_default();
        let _ = write!(text, "\n- {} {}", field("title"), field("url"));
    }
    json!({"type": "text", "text": text})
}
