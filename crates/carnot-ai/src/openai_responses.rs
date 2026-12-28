//! Stateless `OpenAI` Responses API adapter (`api = "openai-responses"`).
//!
//! Protocol contract:
//! - Stateless by default (`store: false`, `include: ["reasoning.encrypted_content"]`) — never uses
//!   `previous_response_id` so ZDR, failover, and session resume stay 100% deterministic.
//! - Verbatim replay of origin-matched `Opaque` reasoning items (`type: "reasoning"`).
//! - Multimodal `input_image` data URLs on user messages & tool-output bridge.
//! - Declarative `prompt_cache_key`, `reasoning.effort`, `body_patch`, and `Retry-After`.

use crate::catalog::ResolvedProviderSpec;
use crate::compat::{
    append_session_affinity_headers, can_replay_origin, openai_effort_label, parse_tool_args,
    session_cache_key,
};
use crate::registry::ApiAdapter;
use crate::sse::{
    Flow, HTTP_HEADERS_TIMEOUT, SseOutcome, SseSink, SseUnit, build_done_event, drive_sse,
    http_error, send_error, send_provider_error,
};
use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    CacheTtl, ContentBlock, ContentOrigin, ProviderWebCapabilities, Result, Role, StopReason,
    ToolResultBlock, Usage,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const API_ID: &str = "openai-responses";
const MAX_TRACKED_SESSIONS: usize = 1_024;
// OpenAI `x-codex-turn-state` Fernet tokens are ~780+ bytes; cap at 8 KiB (standard header limit).
const MAX_STICKY_HEADER_BYTES: usize = 8_192;

#[derive(Debug)]
pub struct OpenAiResponsesAdapter;

impl ApiAdapter for OpenAiResponsesAdapter {
    fn api_id(&self) -> &'static str {
        API_ID
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        Ok(Arc::new(OpenAiResponsesProvider::from_spec(spec.clone())))
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiResponsesProvider {
    client: reqwest::Client,
    spec: ResolvedProviderSpec,
    /// Per-cache-session sticky routing token captured from `compat.sticky_response_header`.
    sticky_headers: Arc<Mutex<HashMap<String, String>>>,
}

impl OpenAiResponsesProvider {
    pub fn from_spec(spec: ResolvedProviderSpec) -> Self {
        let client = crate::build_http_client_for_url(&spec.base_url);
        Self {
            client,
            spec,
            sticky_headers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn sticky_header_for(&self, cache_key: &str) -> Option<String> {
        self.sticky_headers
            .lock()
            .ok()
            .and_then(|g| g.get(cache_key).cloned())
    }
}

fn record_sticky_value(map: &Mutex<HashMap<String, String>>, key: String, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_STICKY_HEADER_BYTES
        || !trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b))
    {
        return;
    }
    if let Ok(mut g) = map.lock() {
        if g.len() >= MAX_TRACKED_SESSIONS
            && !g.contains_key(&key)
            && let Some(evict_key) = g.keys().next().cloned()
        {
            g.remove(&evict_key);
        }
        g.insert(key, trimmed.to_string());
    }
}

impl OpenAiResponsesProvider {
    pub fn build_body(&self, req: &ProviderRequest) -> Value {
        let compat = self.spec.effective_compat(&req.model);
        let sys_role = if compat.supports_developer_role.unwrap_or(true) {
            "developer"
        } else {
            "system"
        };
        let mut input_items: Vec<Value> = Vec::new();
        // Send the static system prompt as a leading `developer`/`system` input item (omitting
        // top-level `instructions`, matching Codex CLI) so Responses prompt caching indexes it.
        if !req.static_system_prompt.is_empty() {
            input_items.push(json!({
                "role": sys_role,
                "content": [{ "type": "input_text", "text": req.static_system_prompt }]
            }));
        }

        for msg in &req.messages {
            match msg.role {
                Role::System => {
                    let txt = msg.text_concat();
                    if !txt.is_empty() {
                        input_items.push(json!({
                            "role": sys_role,
                            "content": [{ "type": "input_text", "text": txt }]
                        }));
                    }
                }
                Role::User => {
                    let mut user_parts: Vec<Value> = Vec::new();
                    let mut tool_bridge_images: Vec<Value> = Vec::new();
                    for b in &msg.content {
                        match b {
                            ContentBlock::Text { text } if !text.is_empty() => {
                                user_parts.push(json!({ "type": "input_text", "text": text }));
                            }
                            ContentBlock::Image {
                                media_type,
                                data_base64,
                            } => {
                                user_parts.push(json!({
                                    "type": "input_image",
                                    "image_url": format!("data:{media_type};base64,{data_base64}")
                                }));
                            }
                            ContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                ..
                            } => {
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
                                                .push("[image attached in following user turn]");
                                            tool_bridge_images.push(json!({
                                                "type": "input_image",
                                                "image_url": format!("data:{media_type};base64,{data_base64}")
                                            }));
                                        }
                                    }
                                }
                                input_items.push(Value::from_iter([
                                    ("type", "function_call_output".into()),
                                    ("call_id", Value::String(tool_use_id.clone())),
                                    ("output", text_parts.join("\n").into()),
                                ]));
                            }
                            _ => {}
                        }
                    }
                    if !tool_bridge_images.is_empty() {
                        let mut parts = vec![json!({
                            "type": "input_text",
                            "text": "Image(s) returned by the preceding tool call:"
                        })];
                        parts.extend(tool_bridge_images);
                        input_items.push(Value::from_iter([
                            ("role", "user".into()),
                            ("content", Value::Array(parts)),
                        ]));
                    }
                    if !user_parts.is_empty() {
                        input_items.push(Value::from_iter([
                            ("role", "user".into()),
                            ("content", Value::Array(user_parts)),
                        ]));
                    }
                }
                Role::Assistant => {
                    let assistant_message = |parts| {
                        Value::from_iter([
                            ("type", "message".into()),
                            ("role", "assistant".into()),
                            ("content", Value::Array(parts)),
                        ])
                    };
                    let mut text_parts: Vec<Value> = Vec::new();
                    for b in &msg.content {
                        match b {
                            ContentBlock::Opaque { raw, origin }
                                if can_replay_origin(
                                    origin.as_ref(),
                                    API_ID,
                                    &self.spec.provider_id,
                                    &req.model,
                                    false,
                                ) =>
                            {
                                input_items.push(raw.clone());
                            }
                            ContentBlock::Text { text } if !text.is_empty() => {
                                text_parts.push(json!({
                                    "type": "output_text",
                                    "text": text,
                                    "annotations": []
                                }));
                            }
                            ContentBlock::ToolUse {
                                id, name, input, ..
                            } => {
                                if !text_parts.is_empty() {
                                    input_items
                                        .push(assistant_message(std::mem::take(&mut text_parts)));
                                }
                                input_items.push(json!({
                                    "type": "function_call",
                                    "call_id": id,
                                    "name": name,
                                    "arguments": input.to_string(),
                                }));
                            }
                            _ => {}
                        }
                    }
                    if !text_parts.is_empty() {
                        input_items.push(assistant_message(text_parts));
                    }
                }
            }
        }

        for note in &req.ephemeral_tail_notes {
            if !note.trim().is_empty() {
                input_items.push(json!({
                    "type": "message",
                    "role": sys_role,
                    "content": [{"type": "input_text", "text": note}],
                }));
            }
        }

        let mut tools: Vec<Value> = req
            .tools
            .iter()
            .filter(|t| !t.defer_loading)
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                })
            })
            .collect();

        let want_native_web = (req.native_web.search || req.native_web.fetch)
            && (compat.supports_native_web_search.unwrap_or(false)
                || compat.supports_native_web_fetch.unwrap_or(false));
        if want_native_web {
            let mut ws = json!({ "type": "web_search" });
            if let Some(m) = ws.as_object_mut() {
                if !req.native_web.allowed_domains.is_empty() {
                    m.insert(
                        "filters".into(),
                        json!({ "allowed_domains": req.native_web.allowed_domains }),
                    );
                }
                if let Some(ref sz) = req.native_web.search_context_size
                    && matches!(sz.as_str(), "low" | "medium" | "high")
                {
                    m.insert("search_context_size".into(), json!(sz));
                }
            }
            tools.push(ws);
        }

        let store = compat.store.unwrap_or(false);
        let mut body = Value::from_iter([
            ("model", Value::String(req.model.clone())),
            ("input", Value::Array(input_items)),
            ("max_output_tokens", req.max_output_tokens.into()),
            ("stream", true.into()),
            ("store", store.into()),
        ]);

        if let Some(m) = body.as_object_mut() {
            if !tools.is_empty() {
                m.insert("tools".into(), Value::Array(tools));
                if req.disable_tool_use {
                    m.insert("tool_choice".into(), json!("none"));
                }
            }
            if compat.include_encrypted_reasoning.unwrap_or(true) {
                m.insert("include".into(), json!(["reasoning.encrypted_content"]));
            }
            if compat.supports_prompt_cache_key.unwrap_or(true) {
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
            if compat.supports_reasoning_effort.unwrap_or(true) {
                let allow_xhigh = compat.supports_xhigh_reasoning.unwrap_or(false);
                let allow_max = compat.supports_max_reasoning.unwrap_or(false);
                let effort_str = openai_effort_label(req.effort, allow_xhigh, allow_max);
                m.insert("reasoning".into(), json!({ "effort": effort_str }));
            }
        }

        self.spec.apply_body_patches(&req.model, &mut body);
        body
    }
}

impl Provider for OpenAiResponsesProvider {
    fn name(&self) -> &str {
        &self.spec.provider_id
    }

    fn clear_sticky_turn(&self, turn_id: &str) {
        if let Ok(mut g) = self.sticky_headers.lock() {
            g.remove(turn_id);
        }
    }

    fn web_capabilities(&self, model: &str) -> ProviderWebCapabilities {
        let compat = self.spec.effective_compat(model);
        ProviderWebCapabilities {
            native_search: compat.supports_native_web_search.unwrap_or(false),
            native_fetch: compat.supports_native_web_fetch.unwrap_or(false),
        }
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
            let raw_url = format!("{}/responses", self.spec.base_url);
            let body = self.build_body(&request);
            let mut extra_headers: Vec<(String, String)> = Vec::new();
            let compat = self.spec.effective_compat(&request.model);
            let cache_key = session_cache_key(&request.prefix_hash, &request.session_id);
            append_session_affinity_headers(
                &compat,
                &self.spec.headers,
                &cache_key,
                &mut extra_headers,
            );
            let sticky_turn = request
                .sticky_turn_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if let Some(ref sticky_hdr) = compat.sticky_response_header
                && let Some(ref turn_id) = sticky_turn
                && let Some(val) = self.sticky_header_for(turn_id)
            {
                extra_headers.push((sticky_hdr.clone(), val));
            }

            if cancel.is_cancelled() {
                if let Some(ref turn_id) = sticky_turn {
                    self.clear_sticky_turn(turn_id);
                }
                return Err(carnot_core::CarnotError::Cancelled);
            }

            let resp = match tokio::select! {
                biased;
                () = cancel.cancelled() => Err(carnot_core::CarnotError::Cancelled),
                res = crate::send_authorized_json_post(
                    &self.client,
                    &self.spec,
                    &raw_url,
                    &extra_headers,
                    &body,
                    HTTP_HEADERS_TIMEOUT,
                ) => res,
            } {
                Ok(r) => r,
                Err(e) => {
                    if let Some(ref turn_id) = sticky_turn {
                        self.clear_sticky_turn(turn_id);
                    }
                    return Err(e);
                }
            };

            if cancel.is_cancelled() {
                if let Some(ref turn_id) = sticky_turn {
                    self.clear_sticky_turn(turn_id);
                }
                return Err(carnot_core::CarnotError::Cancelled);
            }

            if !resp.status().is_success() {
                if let Some(ref turn_id) = sticky_turn {
                    self.clear_sticky_turn(turn_id);
                }
                return Err(http_error(&self.spec.provider_id, resp).await);
            }

            let pending_sticky = compat.sticky_response_header.as_ref().and_then(|hdr| {
                let turn_id = sticky_turn.clone()?;
                let val = resp
                    .headers()
                    .get(hdr.as_str())
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                Some((turn_id, val))
            });

            let (tx, rx) = mpsc::channel(64);
            let pricing = self.spec.effective_pricing(&request.model);
            let origin = ContentOrigin::new(API_ID, &self.spec.provider_id, &request.model);
            let sticky_map = Arc::clone(&self.sticky_headers);

            tokio::spawn(async move {
                let mut sink = ResponsesSink::default();
                let outcome = drive_sse(resp, &cancel, &tx, SseUnit::Event, &mut sink).await;
                let clear_sticky = |pending: Option<(String, Option<String>)>| {
                    if let Some((turn_id, _)) = pending
                        && let Ok(mut g) = sticky_map.lock()
                    {
                        g.remove(&turn_id);
                    }
                };
                match outcome {
                    SseOutcome::Aborted => {
                        clear_sticky(pending_sticky);
                        return;
                    }
                    SseOutcome::Cancelled => {
                        clear_sticky(pending_sticky);
                        send_error(&tx, "cancelled", false).await;
                        return;
                    }
                    SseOutcome::Finished => {}
                }
                let Some(done_ev) = sink.into_done_event(&origin, pricing) else {
                    clear_sticky(pending_sticky);
                    send_error(
                        &tx,
                        "responses stream terminated before response.completed",
                        true,
                    )
                    .await;
                    return;
                };
                // Wait for channel capacity while observing cancellation so a full channel
                // cancelled under backpressure can never emit `Done` or commit `x-codex-turn-state`.
                let permit = tokio::select! {
                    biased;
                    () = cancel.cancelled() => None,
                    res = tx.reserve() => res.ok(),
                };
                match permit {
                    Some(permit) if !cancel.is_cancelled() => {
                        if let Some((turn_id, Some(val))) = pending_sticky {
                            record_sticky_value(&sticky_map, turn_id, &val);
                        }
                        permit.send(done_ev);
                    }
                    _ => {
                        clear_sticky(pending_sticky);
                        if cancel.is_cancelled() {
                            send_error(&tx, "cancelled", false).await;
                        }
                    }
                }
            });

            Ok(rx)
        })
    }
}

/// `(call_id, name)` of a `function_call` output item.
fn function_call_identity(item: &Value) -> (String, String) {
    let text = |key: &str| item.get(key).and_then(Value::as_str);
    (
        text("call_id")
            .or_else(|| text("id"))
            .unwrap_or("")
            .to_string(),
        text("name").unwrap_or("").to_string(),
    )
}

/// Responses API events accumulated into one assistant message.
#[derive(Default)]
struct ResponsesSink {
    text: String,
    thinking: String,
    opaque_items: Vec<Value>,
    /// Function calls by `output_index`: `(call_id, name, arguments)`.
    fn_calls: BTreeMap<u64, (String, String, String)>,
    usage: Usage,
    stop_reason: StopReason,
    saw_completed: bool,
}

impl ResponsesSink {
    async fn on_item_done(&mut self, idx: u64, item: &Value, tx: &mpsc::Sender<StreamEvent>) {
        match item.get("type").and_then(Value::as_str) {
            Some("reasoning" | "web_search_call") => self.opaque_items.push(item.clone()),
            Some("function_call") => {
                let (cid, name) = function_call_identity(item);
                let args = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| self.fn_calls.get(&idx).map(|e| e.2.clone()))
                    .unwrap_or_default();
                let (input, invalid_json) = parse_tool_args(&args);
                self.fn_calls.insert(idx, (cid.clone(), name.clone(), args));
                let _ = tx
                    .send(StreamEvent::ToolCallReady {
                        id: cid,
                        name,
                        input,
                        invalid_json,
                    })
                    .await;
            }
            _ => {}
        }
    }

    fn on_completed(&mut self, response: &Value) {
        if let Some(u) = response.get("usage") {
            let count = |path: &str| u.pointer(path).and_then(Value::as_u64).unwrap_or(0);
            let cached = count("/input_tokens_details/cached_tokens");
            self.usage.cache_read_tokens = cached;
            self.usage.input_tokens = count("/input_tokens").saturating_sub(cached);
            self.usage.output_tokens = count("/output_tokens");
            self.usage.reasoning_tokens = count("/output_tokens_details/reasoning_tokens");
        }
        if response.get("status").and_then(Value::as_str) == Some("incomplete") {
            let reason = response
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str)
                .unwrap_or("");
            self.stop_reason = if reason == "content_filter" {
                StopReason::Refusal
            } else {
                StopReason::MaxTokens
            };
        }
    }

    fn into_done_event(
        mut self,
        origin: &ContentOrigin,
        pricing: carnot_core::ModelPricing,
    ) -> Option<StreamEvent> {
        if !self.saw_completed {
            return None;
        }

        let mut blocks: Vec<ContentBlock> = Vec::new();
        for raw in self.opaque_items {
            blocks.push(ContentBlock::Opaque {
                raw,
                origin: Some(origin.clone()),
            });
        }
        if !self.thinking.is_empty() {
            blocks.push(ContentBlock::Thinking {
                thinking: self.thinking,
                signature: None,
                origin: Some(origin.clone()),
            });
        }
        if !self.text.is_empty() {
            blocks.push(ContentBlock::Text { text: self.text });
        }
        if !self.fn_calls.is_empty() && self.stop_reason == StopReason::EndTurn {
            self.stop_reason = StopReason::ToolUse;
        }
        for (_, (id, name, args)) in self.fn_calls {
            let (input, invalid_json) = parse_tool_args(&args);
            blocks.push(ContentBlock::ToolUse {
                id,
                name,
                input,
                invalid_json,
                provider_meta: None,
                origin: Some(origin.clone()),
            });
        }
        Some(build_done_event(
            blocks,
            self.usage,
            pricing,
            self.stop_reason,
            Vec::new(),
        ))
    }
}

impl SseSink for ResponsesSink {
    async fn on_data(&mut self, data: &str, tx: &mpsc::Sender<StreamEvent>) -> Flow {
        if data.trim() == "[DONE]" {
            self.saw_completed = true;
            return Flow::Continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Flow::Continue;
        };
        let delta = || v.get("delta").and_then(Value::as_str);
        let output_index = || v.get("output_index").and_then(Value::as_u64).unwrap_or(0);
        match v.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta") => {
                if let Some(d) = delta() {
                    self.text.push_str(d);
                    let _ = tx.send(StreamEvent::TextDelta(d.to_string())).await;
                }
            }
            Some("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
                if let Some(d) = delta() {
                    self.thinking.push_str(d);
                    let _ = tx.send(StreamEvent::ThinkingDelta(d.to_string())).await;
                }
            }
            Some("response.output_item.added") => {
                if let Some(item) = v.get("item")
                    && item.get("type").and_then(Value::as_str) == Some("function_call")
                {
                    let (cid, name) = function_call_identity(item);
                    self.fn_calls
                        .insert(output_index(), (cid, name, String::new()));
                }
            }
            Some("response.function_call_arguments.delta") => {
                if let Some(d) = delta()
                    && let Some(entry) = self.fn_calls.get_mut(&output_index())
                {
                    entry.2.push_str(d);
                }
            }
            Some("response.output_item.done") => {
                if let Some(item) = v.get("item") {
                    self.on_item_done(output_index(), item, tx).await;
                }
            }
            Some("response.completed" | "response.incomplete") => {
                self.saw_completed = true;
                if let Some(response) = v.get("response") {
                    self.on_completed(response);
                }
            }
            Some("response.failed" | "error") => {
                let code = v
                    .pointer("/response/error/code")
                    .or_else(|| v.pointer("/error/code"))
                    .and_then(Value::as_str)
                    .unwrap_or("api_error");
                let msg = v
                    .pointer("/response/error/message")
                    .or_else(|| v.pointer("/error/message"))
                    .and_then(Value::as_str)
                    .unwrap_or("responses stream error");
                let retryable = !matches!(
                    code,
                    "invalid_request_error"
                        | "authentication_error"
                        | "context_length_exceeded"
                        | "insufficient_quota"
                );
                send_provider_error(tx, format!("{code}: {msg}"), retryable).await;
                return Flow::Abort;
            }
            _ => {}
        }
        Flow::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{CompatFlags, ResolvedAuth, UsageMap};
    use carnot_core::{Message, NativeWebConfig, ReasoningEffort, ToolSpec};
    use std::collections::BTreeMap;

    fn make_responses_spec(base_url: &str) -> ResolvedProviderSpec {
        let compat = CompatFlags {
            store: Some(false),
            include_encrypted_reasoning: Some(true),
            supports_reasoning_effort: Some(true),
            supports_prompt_cache_key: Some(true),
            supports_prompt_cache_retention: Some(true),
            ..CompatFlags::default()
        };
        ResolvedProviderSpec {
            provider_id: "openai-responses".into(),
            api: API_ID.into(),
            base_url: base_url.into(),
            fallback_base_urls: vec![],
            project_id: None,
            auth: ResolvedAuth::Bearer {
                token: "test-key".into(),
                source: "test".into(),
            },
            headers: BTreeMap::new(),
            query_params: BTreeMap::new(),
            betas: vec![],
            cache_diagnosis_beta: None,
            native_tool_search: false,
            compat,
            base_compat: None,
            model_routes: Vec::new(),
            usage_map: UsageMap::default(),
            body_patch: None,
            subprocess: None,
            catalog_models: BTreeMap::new(),
        }
    }

    #[test]
    fn build_body_sets_stateless_store_cache_retention_and_filters_foreign_opaque_origins() {
        let provider = OpenAiResponsesProvider::from_spec(make_responses_spec(
            "https://mock-responses.example.internal/v1",
        ));
        let same_origin = ContentOrigin::new(API_ID, "openai-responses", "gpt-5.4");
        let foreign_origin =
            ContentOrigin::new("anthropic-messages", "anthropic", "claude-opus-5-5");

        let req = ProviderRequest {
            model: "gpt-5.4".into(),
            static_system_prompt: "STATIC_PROMPT".into(),
            tools: vec![ToolSpec {
                name: "Read".into(),
                description: "Read file".into(),
                input_schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
                defer_loading: false,
            }],
            prefix_hash: "prefix123".into(),
            session_id: "sess-1".into(),
            messages: vec![
                Arc::new(Message::user_text("inspect main.rs")),
                Arc::new(Message {
                    role: Role::Assistant,
                    provenance: carnot_core::PromptProvenance::Directive,
                    content: vec![
                        ContentBlock::Opaque {
                            raw: json!({"type": "reasoning", "id": "rs_same", "encrypted_content": "enc_ok"}),
                            origin: Some(same_origin),
                        },
                        ContentBlock::Opaque {
                            raw: json!({"type": "redacted_thinking", "data": "foreign"}),
                            origin: Some(foreign_origin),
                        },
                        ContentBlock::ToolUse {
                            id: "call_1".into(),
                            name: "Read".into(),
                            input: json!({"path": "src/main.rs"}),
                            invalid_json: None,
                            provider_meta: None,
                            origin: None,
                        },
                    ],
                }),
                Arc::new(Message {
                    role: Role::User,
                    provenance: carnot_core::PromptProvenance::Directive,
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: "call_1".into(),
                        content: vec![ToolResultBlock::text("fn main() {}")],
                        is_error: false,
                    }],
                }),
            ],
            checkpoint_index: None,
            max_output_tokens: 4096,
            effort: ReasoningEffort::High,
            cache_ttl: CacheTtl::Long,
            skip_tail_cache_write: false,
            disable_tool_use: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: vec![],
            diagnosis_session_id: None,
            sticky_turn_id: None,
        };

        let body = provider.build_body(&req);
        assert_eq!(
            body["store"],
            json!(false),
            "stateless store=false must be set"
        );
        assert!(
            body.get("instructions").is_none(),
            "static system prompt must travel as leading developer input item, not top-level instructions"
        );
        let input = body["input"].as_array().expect("input array");
        assert_eq!(
            input[0],
            json!({
                "role": "developer",
                "content": [{ "type": "input_text", "text": "STATIC_PROMPT" }]
            }),
            "leading input item must carry static system prompt"
        );
        assert_eq!(
            body["include"],
            json!(["reasoning.encrypted_content"]),
            "encrypted reasoning include must be enabled"
        );
        assert_eq!(
            body["prompt_cache_retention"],
            json!("24h"),
            "CacheTtl::Long must request 24h prompt_cache_retention"
        );
        assert!(
            body["prompt_cache_key"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "prompt_cache_key must be set"
        );

        assert!(
            input
                .iter()
                .any(|item| item.get("id") == Some(&json!("rs_same"))),
            "same-origin encrypted reasoning item must be replayed"
        );
        assert!(
            !input
                .iter()
                .any(|item| item.get("type") == Some(&json!("redacted_thinking"))),
            "foreign-origin opaque block must be stripped"
        );
        assert!(
            input
                .iter()
                .any(|item| item.get("type") == Some(&json!("function_call"))
                    && item.get("name") == Some(&json!("Read"))),
            "tool call must serialize as function_call"
        );
        assert!(
            input.iter().any(
                |item| item.get("type") == Some(&json!("function_call_output"))
                    && item.get("output") == Some(&json!("fn main() {}"))
            ),
            "tool result must serialize as function_call_output"
        );
    }

    #[test]
    fn parse_tool_args_json_repairs_or_flags_malformed_json() {
        let (empty_v, empty_err) = parse_tool_args("   ");
        assert_eq!(empty_v, json!({}), "empty args must yield empty object");
        assert!(empty_err.is_none(), "empty args must not flag invalid_json");

        let (valid_v, valid_err) = parse_tool_args(r#"{"path":"a.rs"}"#);
        assert_eq!(valid_v["path"], json!("a.rs"), "valid JSON must parse");
        assert!(valid_err.is_none(), "valid JSON must not flag invalid_json");

        let (_bad_v, bad_err) = parse_tool_args("{not valid json at all!!!");
        assert!(
            bad_err.is_some_and(|m| m.contains("malformed tool JSON")),
            "unrepairable JSON must populate invalid_json"
        );
    }

    #[tokio::test]
    async fn stream_parses_sse_deltas_encrypted_reasoning_and_tool_calls() {
        use crate::test_support::{collect_stream, mock_sse, stream_request};

        let sse_body = concat!(
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"encrypted_content\":\"enc_abc\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking file.\"}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"call_id\":\"fc_1\",\"name\":\"Read\"}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"delta\":\"{\\\"path\\\":\\\"lib.rs\\\"}\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":42,\"input_tokens_details\":{\"cached_tokens\":800},\"output_tokens_details\":{\"reasoning_tokens\":12}}}}\n\n"
        );
        let base = mock_sse(sse_body).await;
        let provider =
            OpenAiResponsesProvider::from_spec(make_responses_spec(&format!("{base}/v1")));
        let req = stream_request("gpt-5.4", "p");

        let rx = provider
            .stream(req, CancellationToken::new())
            .await
            .expect("stream");
        let stream = collect_stream(rx).await;
        let (msg, usage, stop_reason) = (stream.message, stream.usage, stream.stop_reason);

        assert_eq!(stream.text, "Checking file.", "text delta must be streamed");
        assert_eq!(
            stop_reason,
            StopReason::ToolUse,
            "function_call must set StopReason::ToolUse"
        );
        assert_eq!(usage.cache_read_tokens, 800, "cached_tokens must be mapped");
        assert_eq!(usage.input_tokens, 200, "uncached input = 1000 - 800");
        assert_eq!(
            usage.reasoning_tokens, 12,
            "reasoning_tokens must be mapped"
        );
        assert!(
            msg.content
                .iter()
                .any(|b| matches!(b, ContentBlock::Opaque { raw, .. } if raw.get("id") == Some(&json!("rs_1")))),
            "encrypted reasoning item must be preserved as Opaque"
        );
        assert!(
            msg.content.iter().any(|b| matches!(
                b,
                ContentBlock::ToolUse { id, name, input, invalid_json: None, .. }
                    if id == "fc_1" && name == "Read" && input["path"] == json!("lib.rs")
            )),
            "function_call must be reconstructed cleanly"
        );
    }

    #[tokio::test]
    async fn sticky_response_header_is_turn_scoped_cleared_on_error_and_omitted_without_turn_id() {
        type SeenHeaders = Vec<(Option<String>, Option<String>)>;

        use crate::test_support::{collect_stream, stream_request};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen_headers: Arc<Mutex<SeenHeaders>> = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen_headers);

        let long_valid_token = format!("gAAAAAB{}", "A".repeat(773));
        assert_eq!(long_valid_token.len(), 780);
        let long_valid_hdr = format!("x-codex-turn-state: {long_valid_token}\r\n");
        let oversized_hdr = format!("x-codex-turn-state: {}\r\n", "X".repeat(9_000));
        let srv = tokio::spawn(async move {
            let sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n";
            for step in 0..7 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.expect("read");
                let head = String::from_utf8_lossy(&buf[..n]);
                let find_hdr = |name: &str| {
                    head.lines().find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case(name)
                            .then(|| v.trim().to_string())
                    })
                };
                seen_clone
                    .lock()
                    .expect("lock")
                    .push((find_hdr("session_id"), find_hdr("x-codex-turn-state")));
                if step == 3 {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy";
                    sock.write_all(resp.as_bytes()).await.expect("write");
                    continue;
                }
                if step == 5 {
                    // Truncated SSE stream (no response.completed) carrying a sticky header must
                    // clear the turn token instead of committing it for retries.
                    let truncated = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nx-codex-turn-state: shard-interrupted\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{truncated}",
                        truncated.len()
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write");
                    continue;
                }
                let sticky_out = match step {
                    0 => long_valid_hdr.as_str(),
                    // Oversized (> 8 KiB) header must be ignored so the previous valid token stays intact.
                    1 => oversized_hdr.as_str(),
                    4 => "x-codex-turn-state: shard-token-2\r\n",
                    _ => "",
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{sticky_out}Content-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let mut spec = make_responses_spec(&format!("http://{addr}/v1"));
        spec.compat.session_id_header = Some("session_id".into());
        spec.compat.sticky_response_header = Some("x-codex-turn-state".into());
        let provider = OpenAiResponsesProvider::from_spec(spec);

        let mut req_t1 = stream_request("gpt-6.2-sol", "prefix-a");
        req_t1.session_id = "sess-a".into();
        req_t1.sticky_turn_id = Some("turn-1".into());
        let _ = collect_stream(
            provider
                .stream(req_t1.clone(), CancellationToken::new())
                .await
                .expect("step 0"),
        )
        .await;
        let _ = collect_stream(
            provider
                .stream(req_t1.clone(), CancellationToken::new())
                .await
                .expect("step 1"),
        )
        .await;
        // Ephemeral `/btw` on the SAME session_id with `sticky_turn_id: None` must NOT replay turn state.
        let mut req_btw = req_t1.clone();
        req_btw.sticky_turn_id = None;
        let _ = collect_stream(
            provider
                .stream(req_btw, CancellationToken::new())
                .await
                .expect("step 2"),
        )
        .await;
        // Error on step 3 must clear stored turn token so step 4 retry does not replay stale state.
        let err = provider
            .stream(req_t1.clone(), CancellationToken::new())
            .await;
        assert!(err.is_err());
        // Step 4 captures shard-token-2; step 5 truncates mid-SSE and must clear turn state!
        let _ = collect_stream(
            provider
                .stream(req_t1.clone(), CancellationToken::new())
                .await
                .expect("step 4"),
        )
        .await;
        let mut truncated_rx = provider
            .stream(req_t1.clone(), CancellationToken::new())
            .await
            .expect("step 5");
        let mut saw_truncated_err = false;
        while let Some(ev) = truncated_rx.recv().await {
            if let StreamEvent::Error { retryable, .. } = ev {
                assert!(retryable, "truncated SSE stream error must be retryable");
                saw_truncated_err = true;
            }
        }
        assert!(
            saw_truncated_err,
            "truncated SSE stream must emit StreamEvent::Error"
        );
        let _ = collect_stream(
            provider
                .stream(req_t1, CancellationToken::new())
                .await
                .expect("step 6"),
        )
        .await;
        srv.await.expect("server");

        let recorded = seen_headers.lock().expect("lock").clone();
        assert_eq!(recorded.len(), 7);
        assert!(
            recorded[0]
                .0
                .as_deref()
                .is_some_and(|s| s.starts_with("carnot-"))
        );
        assert_eq!(recorded[0].1, None, "step 0 has no prior sticky token");
        assert_eq!(
            recorded[1].1.as_deref(),
            Some(long_valid_token.as_str()),
            "step 1 in same turn echoes 780-byte Fernet sticky token"
        );
        assert_eq!(
            recorded[2].0, recorded[0].0,
            "/btw shares session_id cache affinity"
        );
        assert_eq!(
            recorded[2].1, None,
            "/btw (sticky_turn_id=None) must never replay turn state"
        );
        assert_eq!(
            recorded[3].1.as_deref(),
            Some(long_valid_token.as_str()),
            "step 3 sends previous valid token (ignoring oversized step 1)"
        );
        assert_eq!(
            recorded[4].1, None,
            "HTTP error must clear stale sticky token before retry/failover"
        );
        assert_eq!(
            recorded[5].1.as_deref(),
            Some("shard-token-2"),
            "step 5 sends token captured on step 4"
        );
        assert_eq!(
            recorded[6].1, None,
            "truncated SSE stream must clear sticky turn state before retry"
        );
    }

    #[tokio::test]
    async fn cancelling_before_sse_read_never_commits_sticky_turn_state() {
        use crate::test_support::{collect_stream, stream_request};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen_sticky: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_sticky);

        let srv = tokio::spawn(async move {
            let sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n";
            for step in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.expect("read");
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let sticky = req_str.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("x-codex-turn-state")
                        .then(|| v.trim().to_string())
                });
                seen_srv.lock().expect("lock").push(sticky);
                let sticky_out = if step == 0 {
                    "x-codex-turn-state: cancelled-shard-token\r\n"
                } else {
                    ""
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{sticky_out}Content-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let mut spec = make_responses_spec(&format!("http://{addr}/v1"));
        spec.compat.sticky_response_header = Some("x-codex-turn-state".into());
        let provider = OpenAiResponsesProvider::from_spec(spec);

        let mut req = stream_request("gpt-6.2-sol", "prefix-cancel");
        req.session_id = "sess-cancel".into();
        req.sticky_turn_id = Some("turn-cancel".into());

        // Cancel right after stream() returns headers, BEFORE reading the ready SSE body.
        let cancel = CancellationToken::new();
        let mut rx = provider
            .stream(req.clone(), cancel.clone())
            .await
            .expect("stream headers");
        cancel.cancel();
        let mut saw_done = false;
        while let Some(ev) = rx.recv().await {
            if matches!(ev, StreamEvent::Done { .. }) {
                saw_done = true;
            }
        }
        assert!(!saw_done, "cancelled SSE stream must never emit Done");

        // Follow-up request in the same turn must NOT echo the cancelled stream's sticky token.
        let _ = collect_stream(
            provider
                .stream(req, CancellationToken::new())
                .await
                .expect("step 1"),
        )
        .await;
        srv.await.expect("server");

        let recorded = seen_sticky.lock().expect("lock").clone();
        assert_eq!(recorded, vec![None, None]);
    }

    #[tokio::test]
    async fn cancelling_while_done_waits_on_full_channel_never_emits_done_or_commits_sticky() {
        use crate::test_support::{collect_stream, stream_request};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen_sticky: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_sticky);

        let srv = tokio::spawn(async move {
            let mut full_sse = String::new();
            for _ in 0..64 {
                full_sse.push_str(
                    "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n",
                );
            }
            full_sse.push_str(
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":64}}}\n\n",
            );
            let short_sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n";

            for step in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.expect("read");
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let sticky = req_str.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("x-codex-turn-state")
                        .then(|| v.trim().to_string())
                });
                seen_srv.lock().expect("lock").push(sticky);
                let (sticky_out, body) = if step == 0 {
                    (
                        "x-codex-turn-state: backpressure-token\r\n",
                        full_sse.as_str(),
                    )
                } else {
                    ("", short_sse)
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{sticky_out}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let mut spec = make_responses_spec(&format!("http://{addr}/v1"));
        spec.compat.sticky_response_header = Some("x-codex-turn-state".into());
        let provider = OpenAiResponsesProvider::from_spec(spec);

        let mut req = stream_request("gpt-6.2-sol", "prefix-bp");
        req.session_id = "sess-bp".into();
        req.sticky_turn_id = Some("turn-bp".into());

        let cancel = CancellationToken::new();
        let mut rx = provider
            .stream(req.clone(), cancel.clone())
            .await
            .expect("stream headers");

        // Let the producer fill all 64 slots and block waiting for capacity to send `Done`.
        for _ in 0..50 {
            if rx.len() == 64 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(rx.len(), 64, "producer should fill the 64-event channel");

        // Cancel while `Done` is blocked on backpressure, then drain the channel.
        cancel.cancel();
        let mut saw_done = false;
        let mut saw_cancelled_err = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Done { .. } => saw_done = true,
                StreamEvent::Error { message, .. } if message == "cancelled" => {
                    saw_cancelled_err = true;
                }
                _ => {}
            }
        }
        assert!(
            !saw_done,
            "cancelled backpressured stream must never emit Done"
        );
        assert!(
            saw_cancelled_err,
            "cancelled backpressured stream must end with cancelled error"
        );

        let _ = collect_stream(
            provider
                .stream(req, CancellationToken::new())
                .await
                .expect("step 1"),
        )
        .await;
        srv.await.expect("server");

        let recorded = seen_sticky.lock().expect("lock").clone();
        assert_eq!(recorded, vec![None, None]);
    }

    #[tokio::test]
    async fn cancelling_while_on_data_waits_on_full_channel_delivers_cancelled_not_provider_error()
    {
        use crate::test_support::{collect_stream, stream_request};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen_sticky: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_sticky);

        let srv = tokio::spawn(async move {
            let ok_sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n";
            let mut full_sse = String::new();
            for _ in 0..64 {
                full_sse.push_str(
                    "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n",
                );
            }
            full_sse.push_str(
                "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"boom\"}}}\n\n",
            );
            for step in 0..3 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.expect("read");
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let sticky = req_str.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("x-codex-turn-state")
                        .then(|| v.trim().to_string())
                });
                seen_srv.lock().expect("lock").push(sticky);
                let (sticky_out, body) = match step {
                    0 => ("x-codex-turn-state: prior-turn-token\r\n", ok_sse),
                    1 => ("", full_sse.as_str()),
                    _ => ("", ok_sse),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{sticky_out}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let mut spec = make_responses_spec(&format!("http://{addr}/v1"));
        spec.compat.sticky_response_header = Some("x-codex-turn-state".into());
        let provider = OpenAiResponsesProvider::from_spec(spec);
        let mut req = stream_request("gpt-6.2-sol", "prefix-bp-fail");
        req.session_id = "sess-bp-fail".into();
        req.sticky_turn_id = Some("turn-bp-fail".into());

        // Step 0 seeds a live sticky token for this turn.
        let _ = collect_stream(
            provider
                .stream(req.clone(), CancellationToken::new())
                .await
                .expect("step 0"),
        )
        .await;

        // Step 1 saturates the 64-slot channel and parks `response.failed` inside `feed_events`.
        let cancel = CancellationToken::new();
        let mut rx = provider
            .stream(req.clone(), cancel.clone())
            .await
            .expect("step 1 headers");
        for _ in 0..50 {
            if rx.len() == 64 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(rx.len(), 64);

        cancel.cancel();
        // Even BEFORE draining `rx`, `drive_sse` must unwind immediately and clear the prior
        // sticky token without blocking on the full channel.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let _ = collect_stream(
            provider
                .stream(req, CancellationToken::new())
                .await
                .expect("step 2"),
        )
        .await;

        let mut errors = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::Error {
                message, retryable, ..
            } = ev
            {
                errors.push((message, retryable));
            }
        }
        srv.await.expect("server");
        assert_eq!(errors, vec![("cancelled".to_string(), false)]);
        let recorded = seen_sticky.lock().expect("lock").clone();
        assert_eq!(
            recorded,
            vec![None, Some("prior-turn-token".into()), None],
            "cancelling while feed_events blocks on full channel must clear sticky state before rx drains"
        );
    }

    #[test]
    fn responses_effort_sends_max_only_when_supported() {
        let spec = ResolvedProviderSpec::from_catalog(
            "openai",
            "openai-responses",
            "https://gateway.example.internal/v1",
            ResolvedAuth::None,
        );
        let provider = OpenAiResponsesProvider::from_spec(spec);

        let mut req_sol = crate::test_support::stream_request("gpt-6.2-sol", "ph");
        req_sol.effort = carnot_core::ReasoningEffort::Max;
        let body_sol = provider.build_body(&req_sol);
        assert_eq!(body_sol.pointer("/reasoning/effort"), Some(&json!("max")));

        let mut req_54 = crate::test_support::stream_request("gpt-5.4", "ph");
        req_54.effort = carnot_core::ReasoningEffort::Max;
        let body_54 = provider.build_body(&req_54);
        assert_eq!(body_54.pointer("/reasoning/effort"), Some(&json!("xhigh")));
    }
}
