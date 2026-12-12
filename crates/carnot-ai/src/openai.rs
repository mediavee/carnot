//! Declarative `OpenAI` Chat Completions wire protocol adapter (`api = "openai-completions"`).
//!
//! Zero hardcoded provider names, hostnames, or `detect_compat` URL heuristics!
//! Driven 100% by `CompatFlags`, `UsageMap`, `headers`, and `body_patch` from `providers.json`.
//!
//! Protocol fidelity:
//! - Multimodal user images (`image_url` data URLs) AND automatic `user` bridge message for
//!   images returned inside `ToolResult` (since the `tool` role only accepts text!).
//! - Streams `reasoning_content` / `reasoning` deltas -> `ThinkingDelta` + persists `Thinking`
//!   with `origin`, and replays `reasoning_content` on assistant messages when configured.
//! - Declarative `max_tokens_field` (`max_completion_tokens` vs `max_tokens`), `developer` role,
//!   `reasoning_effort` vs `reasoning: { effort }`, `prompt_cache_key`, `session_id_header`, `body_patch`.
//! - Accurate declarative `UsageMap` (handles `OpenAI`, xAI, `DeepSeek` top-level cache hit, `OpenRouter`).
//! - `Retry-After` parsing, retries on `408|429|500|502|503|504|529`, and non-retryable stream error classification.

use crate::catalog::UsageMap;
use crate::catalog::{ProviderCatalog, ResolvedAuth, ResolvedProviderSpec};
use crate::compat::{
    append_session_affinity_headers, apply_usage_map, can_replay_origin, format_tool_call_id,
    openai_effort_label, parse_tool_args, session_cache_key,
};
use crate::registry::ApiAdapter;
use crate::sse::{
    Flow, HTTP_HEADERS_TIMEOUT, SseOutcome, SseSink, SseUnit, drive_sse, http_error, send_done,
    send_error, send_provider_error,
};
use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    CacheTtl, ContentBlock, ContentOrigin, Result, Role, StopReason, ToolResultBlock, Usage,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const API_ID: &str = "openai-completions";
static SYNTHETIC_CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Debug)]
pub struct OpenAiCompletionsAdapter;

impl ApiAdapter for OpenAiCompletionsAdapter {
    fn api_id(&self) -> &'static str {
        API_ID
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        Ok(Arc::new(OpenAiProvider::from_spec(spec.clone())))
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: reqwest::Client,
    spec: ResolvedProviderSpec,
}

impl OpenAiProvider {
    pub fn new(api_key: String) -> Self {
        let base_url = ProviderCatalog::embedded_base_url("openai");
        Self::with_base_url(api_key, base_url, "openai".into())
    }

    pub fn with_base_url(api_key: String, base_url: String, provider_label: String) -> Self {
        let auth = ResolvedAuth::Bearer {
            token: api_key,
            source: "direct".into(),
        };
        Self::from_spec(ResolvedProviderSpec::from_catalog(
            provider_label,
            API_ID,
            base_url,
            auth,
        ))
    }

    pub fn from_spec(spec: ResolvedProviderSpec) -> Self {
        let client = crate::build_http_client_for_url(&spec.base_url);
        Self { client, spec }
    }

    pub fn build_body(&self, req: &ProviderRequest) -> Value {
        let compat = self.spec.effective_compat(&req.model);
        let sys_role = if compat.supports_developer_role.unwrap_or(false) {
            "developer"
        } else {
            "system"
        };

        let message = |role: &str, content: Value| {
            Value::from_iter([("role", role.into()), ("content", content)])
        };
        let mut messages = vec![message(
            sys_role,
            Value::String(req.static_system_prompt.clone()),
        )];
        // Track wire index of the last emitted wire message for each `req.messages` index,
        // so `checkpoint_index` and Turn-1 (`idx == 0`) map accurately to wire positions.
        let mut msg_end_wire_idx: Vec<Option<usize>> = Vec::with_capacity(req.messages.len());

        for msg in &req.messages {
            let before_len = messages.len();
            match msg.role {
                Role::System => {
                    let txt = msg.text_concat();
                    if !txt.is_empty() {
                        messages.push(message(sys_role, Value::String(txt)));
                    }
                }
                Role::User => {
                    let mut pushed_tool = false;
                    let mut tool_bridge_images: Vec<Value> = Vec::new();
                    for b in &msg.content {
                        if let ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } = b
                        {
                            let mut text_parts = Vec::new();
                            for tb in content {
                                match tb {
                                    ToolResultBlock::Text { text } => {
                                        text_parts.push(text.as_str());
                                    }
                                    ToolResultBlock::Image {
                                        media_type,
                                        data_base64,
                                    } => {
                                        text_parts
                                            .push("[image attached in following user message]");
                                        tool_bridge_images.push(json!({
                                            "type": "image_url",
                                            "image_url": {
                                                "url": format!("data:{media_type};base64,{data_base64}")
                                            }
                                        }));
                                    }
                                }
                            }
                            let wire_tool_call_id = format_tool_call_id(
                                tool_use_id,
                                compat.tool_call_id_format.as_deref(),
                            );
                            messages.push(Value::from_iter([
                                ("role", "tool".into()),
                                ("tool_call_id", wire_tool_call_id.into()),
                                ("content", Value::String(text_parts.join("\n"))),
                            ]));
                            pushed_tool = true;
                        }
                    }

                    // Bridge message for tool-result images (`role: "tool"` cannot carry image_url!)
                    if !tool_bridge_images.is_empty() {
                        let mut parts = vec![json!({
                            "type": "text",
                            "text": "Image(s) returned by the preceding tool call:"
                        })];
                        parts.extend(tool_bridge_images);
                        messages.push(message("user", Value::Array(parts)));
                    }

                    let has_user_image = msg
                        .content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::Image { .. }));
                    if has_user_image {
                        let mut parts: Vec<Value> = Vec::new();
                        for b in &msg.content {
                            match b {
                                ContentBlock::Text { text } if !text.is_empty() => {
                                    parts.push(json!({"type": "text", "text": text}));
                                }
                                ContentBlock::Image {
                                    media_type,
                                    data_base64,
                                } => {
                                    parts.push(json!({
                                        "type": "image_url",
                                        "image_url": {
                                            "url": format!("data:{media_type};base64,{data_base64}")
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        if !parts.is_empty() {
                            messages.push(message("user", Value::Array(parts)));
                        }
                    } else {
                        let txt = msg.text_concat();
                        if !txt.is_empty() || !pushed_tool {
                            messages.push(message("user", Value::String(txt)));
                        }
                    }
                }
                Role::Assistant => {
                    let txt = msg.text_concat();
                    let reasoning_txt: String = if compat
                        .requires_reasoning_content_on_assistant_messages
                        .unwrap_or(false)
                    {
                        msg.content
                            .iter()
                            .filter_map(|b| match b {
                                ContentBlock::Thinking {
                                    thinking, origin, ..
                                } if can_replay_origin(
                                    origin.as_ref(),
                                    API_ID,
                                    &self.spec.provider_id,
                                    &req.model,
                                    true,
                                ) =>
                                {
                                    Some(thinking.as_str())
                                }
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else {
                        String::new()
                    };

                    let tool_calls: Vec<Value> = msg
                        .content
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::ToolUse {
                                id, name, input, ..
                            } => Some(json!({
                                "id": format_tool_call_id(id, compat.tool_call_id_format.as_deref()),
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                }
                            })),
                            _ => None,
                        })
                        .collect();

                    if txt.is_empty() && reasoning_txt.is_empty() && tool_calls.is_empty() {
                        msg_end_wire_idx.push(None);
                        continue;
                    }
                    let content = if !txt.is_empty() {
                        Value::String(txt)
                    } else if compat
                        .empty_assistant_content_as_empty_string
                        .unwrap_or(false)
                    {
                        Value::String(String::new())
                    } else {
                        Value::Null
                    };
                    let mut obj = message("assistant", content);
                    if let Some(m) = obj.as_object_mut() {
                        if !reasoning_txt.is_empty() {
                            m.insert("reasoning_content".into(), Value::String(reasoning_txt));
                        }
                        if !tool_calls.is_empty() {
                            m.insert("tool_calls".into(), Value::Array(tool_calls));
                        }
                    }
                    messages.push(obj);
                }
            }
            if messages.len() > before_len {
                msg_end_wire_idx.push(Some(messages.len() - 1));
            } else {
                msg_end_wire_idx.push(None);
            }
        }

        if should_inject_cache_control(&compat, &req.model) {
            apply_openai_cache_control(
                &mut messages,
                &msg_end_wire_idx,
                req.checkpoint_index,
                req.cache_ttl,
                req.skip_tail_cache_write,
                &compat,
                &req.model,
            );
        }

        // Append ephemeral per-turn notes AFTER cache breakpoints so transient notes stay uncached!
        for note in &req.ephemeral_tail_notes {
            if !note.trim().is_empty() {
                messages.push(json!({"role": "user", "content": note}));
            }
        }

        let tools: Vec<Value> = req
            .tools
            .iter()
            .filter(|t| !t.defer_loading)
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();

        let max_tokens_key = compat
            .max_tokens_field
            .as_deref()
            .unwrap_or("max_completion_tokens");
        let mut body = json!({
            "model": req.model,
            "stream": true,
        });

        if let Some(m) = body.as_object_mut() {
            m.insert("messages".into(), Value::Array(messages));
            m.insert(max_tokens_key.into(), json!(req.max_output_tokens));
            if compat.send_stream_options.unwrap_or(true) {
                m.insert("stream_options".into(), json!({"include_usage": true}));
            }
            if compat.supports_prompt_cache_key.unwrap_or(false) {
                m.insert(
                    "prompt_cache_key".into(),
                    json!(session_cache_key(&req.prefix_hash, &req.session_id)),
                );
            }
            if compat.supports_prompt_cache_retention.unwrap_or(false)
                && matches!(req.cache_ttl, CacheTtl::Long | CacheTtl::Hybrid)
            {
                m.insert("prompt_cache_retention".into(), json!("24h"));
            }
            let allow_xhigh = compat.supports_xhigh_reasoning.unwrap_or(false);
            let allow_max = compat.supports_max_reasoning.unwrap_or(false);
            let effort_str = openai_effort_label(req.effort, allow_xhigh, allow_max);
            if compat.supports_reasoning_effort.unwrap_or(false) {
                m.insert("reasoning_effort".into(), json!(effort_str));
            } else if compat.reasoning_object_effort.unwrap_or(false) {
                m.insert("reasoning".into(), json!({ "effort": effort_str }));
            }
            if !tools.is_empty() {
                m.insert("tools".into(), Value::Array(tools));
                if req.disable_tool_use {
                    m.insert("tool_choice".into(), json!("none"));
                }
            }
        }

        self.spec.apply_body_patches(&req.model, &mut body);
        body
    }
}

impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.spec.provider_id
    }

    fn uses_explicit_cache_breakpoints(&self, model: &str) -> bool {
        should_inject_cache_control(&self.spec.effective_compat(model), model)
    }

    fn rolling_cache_ttl_ms(&self, model: &str, ttl: CacheTtl) -> u64 {
        let compat = self.spec.effective_compat(model);
        if compat.supports_prompt_cache_retention.unwrap_or(false)
            && matches!(ttl, CacheTtl::Hybrid | CacheTtl::Long)
        {
            86_410_000
        } else {
            carnot_core::default_rolling_cache_ttl_ms(ttl)
        }
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            let raw_url = format!("{}/chat/completions", self.spec.base_url);
            let body = self.build_body(&request);
            let compat = self.spec.effective_compat(&request.model);

            let mut extra_headers: Vec<(String, String)> = Vec::new();
            let cache_key = session_cache_key(&request.prefix_hash, &request.session_id);
            append_session_affinity_headers(
                &compat,
                &self.spec.headers,
                &cache_key,
                &mut extra_headers,
            );

            let resp = crate::send_authorized_json_post(
                &self.client,
                &self.spec,
                &raw_url,
                &extra_headers,
                &body,
                HTTP_HEADERS_TIMEOUT,
            )
            .await?;

            if !resp.status().is_success() {
                return Err(http_error(&self.spec.provider_id, resp).await);
            }

            let (tx, rx) = mpsc::channel(64);
            let pricing = self.spec.effective_pricing(&request.model);
            let origin = ContentOrigin::new(API_ID, &self.spec.provider_id, &request.model);
            let mut sink = ChatSink {
                usage_map: self.spec.usage_map.clone(),
                ..ChatSink::default()
            };

            tokio::spawn(async move {
                match drive_sse(resp, &cancel, &tx, SseUnit::Line, &mut sink).await {
                    SseOutcome::Finished => sink.finish(&tx, &origin, pricing).await,
                    SseOutcome::Cancelled => send_error(&tx, "cancelled", false).await,
                    SseOutcome::Aborted => {}
                }
            });

            Ok(rx)
        })
    }
}

/// Chat Completions chunks accumulated into one assistant message.
#[derive(Default)]
struct ChatSink {
    usage_map: UsageMap,
    text: String,
    reasoning: String,
    /// Tool calls by stream index: `(id, name, arguments)`.
    tool_calls: BTreeMap<usize, (String, String, String)>,
    usage: Usage,
    stop_reason: StopReason,
    saw_done_or_finish: bool,
}

impl ChatSink {
    async fn push_reasoning(&mut self, delta: &str, tx: &mpsc::Sender<StreamEvent>) {
        if !delta.is_empty() {
            self.reasoning.push_str(delta);
            let _ = tx.send(StreamEvent::ThinkingDelta(delta.to_string())).await;
        }
    }

    async fn push_text(&mut self, delta: &str, tx: &mpsc::Sender<StreamEvent>) {
        if !delta.is_empty() {
            self.text.push_str(delta);
            let _ = tx.send(StreamEvent::TextDelta(delta.to_string())).await;
        }
    }

    /// Structured content parts (`type: "thinking"` + `type: "text"`), whose thinking is either
    /// a string or a list of `{text}` items.
    async fn push_content_parts(&mut self, parts: &[Value], tx: &mpsc::Sender<StreamEvent>) {
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("thinking") => {
                    if let Some(items) = part.get("thinking").and_then(Value::as_array) {
                        for item in items {
                            if let Some(rt) = item.get("text").and_then(Value::as_str) {
                                self.push_reasoning(rt, tx).await;
                            }
                        }
                    } else if let Some(rt) = part
                        .get("thinking")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                    {
                        self.push_reasoning(rt, tx).await;
                    }
                }
                Some("text") => {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        self.push_text(t, tx).await;
                    }
                }
                _ => {}
            }
        }
    }

    fn merge_tool_calls(&mut self, deltas: &[Value]) {
        for (pos_in_chunk, tc) in deltas.iter().enumerate() {
            let last = self.tool_calls.keys().next_back().copied();
            let idx = match tc.get("index").and_then(Value::as_u64) {
                Some(i) => i as usize,
                // Servers that omit `index` start a new call whenever a chunk carries an id.
                None if tc
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()) =>
                {
                    last.map_or(0, |k| k + 1)
                }
                None => last.unwrap_or(pos_in_chunk),
            };
            let entry = self.tool_calls.entry(idx).or_default();
            if let Some(id) = tc.get("id").and_then(Value::as_str)
                && !id.is_empty()
            {
                entry.0 = id.to_string();
            }
            if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                entry.1.push_str(n);
            }
            if let Some(a) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                entry.2.push_str(a);
            }
        }
    }

    async fn finish(
        mut self,
        tx: &mpsc::Sender<StreamEvent>,
        origin: &ContentOrigin,
        pricing: carnot_core::ModelPricing,
    ) {
        if !self.saw_done_or_finish {
            send_error(tx, "stream ended without finish_reason or [DONE]", true).await;
            return;
        }
        if !self.tool_calls.is_empty() && self.stop_reason == StopReason::EndTurn {
            self.stop_reason = StopReason::ToolUse;
        }

        let mut blocks = Vec::new();
        if !self.reasoning.is_empty() {
            blocks.push(ContentBlock::Thinking {
                thinking: self.reasoning,
                signature: None,
                origin: Some(origin.clone()),
            });
        }
        if !self.text.is_empty() {
            blocks.push(ContentBlock::Text { text: self.text });
        }
        for (_, (raw_id, name, args)) in self.tool_calls {
            let id = if raw_id.is_empty() {
                format!(
                    "call_oai_{}",
                    SYNTHETIC_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                )
            } else {
                raw_id
            };
            let (input, invalid_json) = parse_tool_args(&args);
            let _ = tx
                .send(StreamEvent::ToolCallReady {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    invalid_json: invalid_json.clone(),
                })
                .await;
            blocks.push(ContentBlock::ToolUse {
                id,
                name,
                input,
                invalid_json,
                provider_meta: None,
                origin: Some(origin.clone()),
            });
        }
        send_done(
            tx,
            blocks,
            self.usage,
            pricing,
            self.stop_reason,
            Vec::new(),
        )
        .await;
    }
}

impl SseSink for ChatSink {
    async fn on_data(&mut self, data: &str, tx: &mpsc::Sender<StreamEvent>) -> Flow {
        if data == "[DONE]" {
            self.saw_done_or_finish = true;
            return Flow::Stop;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Flow::Continue;
        };
        if let Some(err) = v.get("error") {
            let err_type = err
                .get("type")
                .or_else(|| err.get("code"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let retryable = !matches!(
                err_type,
                "invalid_request_error"
                    | "authentication_error"
                    | "permission_error"
                    | "context_length_exceeded"
                    | "insufficient_quota"
            );
            send_provider_error(tx, err.to_string(), retryable).await;
            return Flow::Abort;
        }
        if let Some(u) = v.get("usage")
            && u.is_object()
        {
            apply_usage_map(u, &self.usage_map, &mut self.usage);
        }
        let Some(choice) = v.pointer("/choices/0") else {
            return Flow::Continue;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            self.saw_done_or_finish = true;
            self.stop_reason = match fr {
                "tool_calls" => StopReason::ToolUse,
                "length" => StopReason::MaxTokens,
                "content_filter" => StopReason::Refusal,
                _ => StopReason::EndTurn,
            };
        }
        let Some(delta) = choice.get("delta") else {
            return Flow::Continue;
        };
        if let Some(r) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
        {
            self.push_reasoning(r, tx).await;
        }
        match delta.get("content") {
            Some(Value::String(t)) => self.push_text(t, tx).await,
            Some(Value::Array(parts)) => self.push_content_parts(parts, tx).await,
            _ => {}
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            self.merge_tool_calls(tcs);
        }
        Flow::Continue
    }
}

fn should_inject_cache_control(compat: &crate::catalog::CompatFlags, model: &str) -> bool {
    if !compat.supports_cache_control.unwrap_or(false) {
        return false;
    }
    let Some(ref prefixes) = compat.cache_control_model_prefixes else {
        return true;
    };
    if prefixes.is_empty() {
        return true;
    }
    let lower = model.to_ascii_lowercase();
    prefixes
        .iter()
        .any(|p| lower.starts_with(&p.to_ascii_lowercase()))
}

fn cache_control_value(ttl_1h: bool) -> Value {
    if ttl_1h {
        json!({"type": "ephemeral", "ttl": "1h"})
    } else {
        json!({"type": "ephemeral"})
    }
}

/// Attaches `cache_control` to the final text/part of a Chat Completions message, converting plain
/// string `content` into multipart `[{"type":"text","text":...,"cache_control":...}]` as required
/// by `OpenRouter` / Anthropic-compatible gateways. Returns `false` if message has no cacheable text.
fn attach_cache_control_to_message(msg: &mut Value, cc: &Value) -> bool {
    let Some(obj) = msg.as_object_mut() else {
        return false;
    };
    let Some(content) = obj.get_mut("content") else {
        return false;
    };
    match content {
        Value::String(s) => {
            if s.is_empty() {
                return false;
            }
            let text = std::mem::take(s);
            *content = json!([{
                "type": "text",
                "text": text,
                "cache_control": cc,
            }]);
            true
        }
        Value::Array(parts) => {
            // Attach to the FINAL content part so images (`[text, image_url]`) stay inside the cached prefix.
            if let Some(part_obj) = parts.last_mut().and_then(Value::as_object_mut) {
                part_obj.insert("cache_control".into(), cc.clone());
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Applies up to 4 strictly monotonic `cache_control` breakpoints across `messages`:
/// - BP1: static system prompt (`messages[0]`, 1h when supported)
/// - BP2: Turn-1 initial user/context message (1h when supported)
/// - BP3: `checkpoint_index` message (rolling TTL)
/// - BP4: final cacheable tail message (rolling TTL; skipped during compaction when `skip_tail_cache_write` is true)
fn apply_openai_cache_control(
    messages: &mut [Value],
    msg_end_wire_idx: &[Option<usize>],
    checkpoint_index: Option<usize>,
    cache_ttl: CacheTtl,
    skip_tail_cache_write: bool,
    compat: &crate::catalog::CompatFlags,
    model: &str,
) {
    if messages.is_empty() {
        return;
    }
    let allow_1h = compat.supports_cache_control_1h_ttl.unwrap_or(false)
        && model.to_ascii_lowercase().starts_with("anthropic/");
    let static_cc =
        cache_control_value(allow_1h && matches!(cache_ttl, CacheTtl::Long | CacheTtl::Hybrid));
    let rolling_cc = cache_control_value(allow_1h && cache_ttl == CacheTtl::Long);

    let mut used: Vec<usize> = Vec::with_capacity(4);

    // BP1: static system prompt
    if attach_cache_control_to_message(&mut messages[0], &static_cc) {
        used.push(0);
    }

    // BP2: Turn-1 context message (AGENTS.md + workspace-facts + goal)
    if let Some(&Some(turn1_wire)) = msg_end_wire_idx.first()
        && turn1_wire < messages.len()
        && !used.contains(&turn1_wire)
        && attach_cache_control_to_message(&mut messages[turn1_wire], &static_cc)
    {
        used.push(turn1_wire);
    }

    // BP3: stable checkpoint boundary (walk backward if the checkpoint message emitted no wire
    // message or has `content: null`, e.g. tool-call-only assistant message, so BP3 is never lost)
    if let Some(cp_idx) = checkpoint_index
        && !msg_end_wire_idx.is_empty()
        && let Some(cp_wire) = msg_end_wire_idx[..=cp_idx.min(msg_end_wire_idx.len() - 1)]
            .iter()
            .rev()
            .find_map(|&w| w)
        && cp_wire < messages.len()
        && used.len() < 4
    {
        for idx in (1..=cp_wire).rev() {
            if used.contains(&idx) {
                break;
            }
            if attach_cache_control_to_message(&mut messages[idx], &rolling_cc) {
                used.push(idx);
                break;
            }
        }
    }

    // BP4: rolling tail (omitted when `skip_tail_cache_write` is active during compaction)
    if !skip_tail_cache_write && used.len() < 4 {
        for idx in (1..messages.len()).rev() {
            if used.contains(&idx) {
                break;
            }
            if attach_cache_control_to_message(&mut messages[idx], &rolling_cc) {
                used.push(idx);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_core::{Message, NativeWebConfig, ReasoningEffort};
    use std::sync::Arc;

    fn openrouter_provider() -> OpenAiProvider {
        let catalog = ProviderCatalog::embedded().expect("embedded catalog");
        let (_, entry) = catalog.find_provider("openrouter").expect("openrouter");
        let spec = ResolvedProviderSpec {
            provider_id: "openrouter".into(),
            api: API_ID.into(),
            base_url: entry.base_url.clone(),
            fallback_base_urls: Vec::new(),
            project_id: None,
            auth: ResolvedAuth::Bearer {
                token: "test".into(),
                source: "test".into(),
            },
            headers: entry.headers.clone(),
            query_params: entry.query_params.clone(),
            betas: Vec::new(),
            cache_diagnosis_beta: None,
            native_tool_search: false,
            compat: entry.compat.clone(),
            base_compat: Some(entry.compat.clone()),
            model_routes: entry.model_routes.clone(),
            usage_map: entry.usage_map.clone(),
            body_patch: entry.body_patch.clone(),
            subprocess: None,
            catalog_models: catalog.models,
        };
        OpenAiProvider::from_spec(spec)
    }

    fn make_req(
        model: &str,
        messages: Vec<Message>,
        cp: Option<usize>,
        skip_tail: bool,
    ) -> ProviderRequest {
        ProviderRequest {
            model: model.into(),
            static_system_prompt: "You are Carnot.".into(),
            tools: Vec::new(),
            prefix_hash: "abcdef0123456789".into(),
            session_id: "sess-1".into(),
            diagnosis_session_id: None,
            sticky_turn_id: None,
            messages: messages.into_iter().map(Arc::new).collect(),
            checkpoint_index: cp,
            cache_ttl: CacheTtl::Hybrid,
            effort: ReasoningEffort::High,
            max_output_tokens: 4096,
            skip_tail_cache_write: skip_tail,
            disable_tool_use: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: Vec::new(),
        }
    }

    #[test]
    fn openrouter_cache_breakpoints_by_model_and_compaction_mode() {
        let provider = openrouter_provider();
        let seed = [
            Message::user_text("Turn 1 AGENTS.md + goal"),
            Message::assistant_text("Working on it"),
            Message::user_text("Checkpoint turn"),
            Message::assistant_text("Done step"),
            Message::user_text("Latest user turn"),
        ];
        let long = json!({"type": "ephemeral", "ttl": "1h"});
        let short = json!({"type": "ephemeral"});
        for (model, count, checkpoint, compact, expected) in [
            (
                "anthropic/claude-sonnet-4.5",
                5,
                Some(2),
                false,
                vec![(0, &long), (1, &long), (3, &short), (5, &short)],
            ),
            (
                "anthropic/claude-sonnet-4.5",
                3,
                Some(1),
                true,
                vec![(0, &long), (1, &long), (2, &short)],
            ),
            (
                "google/gemini-2.5-pro",
                3,
                None,
                false,
                vec![(0, &short), (1, &short), (3, &short)],
            ),
            ("openai/gpt-5.4", 1, None, false, vec![]),
        ] {
            let body = provider.build_body(&make_req(
                model,
                seed[..count].to_vec(),
                checkpoint,
                compact,
            ));
            assert_eq!(
                body.to_string().matches("\"cache_control\"").count(),
                expected.len(),
                "{model}, compact={compact}: {body}"
            );
            for (index, cache_control) in expected {
                assert_eq!(
                    body.pointer(&format!("/messages/{index}/content/0/cache_control")),
                    Some(cache_control),
                    "{model}, compact={compact}, message {index}"
                );
            }
            if compact {
                assert!(
                    body.pointer("/messages/3/content")
                        .and_then(Value::as_str)
                        .is_some()
                );
            }
        }
    }
}
