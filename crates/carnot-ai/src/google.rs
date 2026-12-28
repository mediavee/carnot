//! Google Gemini (`api = "google-generative"`) and Cloud Code Envelope (`api = "google-cloudcode"`)
//! wire protocol adapters.
//!
//! Zero hardcoded provider names, URLs, or User-Agent strings! All endpoints, fallback URLs,
//! headers, system preambles, and thinking styles come strictly from `providers.json`.
//!
//! Protocol fidelity guarantees:
//! - Captures & replays `thoughtSignature` on the EXACT `ToolUse` part (via `provider_meta`)
//!   and on `Thinking` parts; injects `skip_thought_signature_validator` ONLY for unsigned
//!   cross-model function calls.
//! - Mutual exclusion of `thinkingLevel` (Gemini 3/4) vs `thinkingBudget` (Gemini 2.5) — never both!
//! - Accurate usage accounting: `cachedContentTokenCount` subtracted from `promptTokenCount`;
//!   `output_tokens = candidatesTokenCount + thoughtsTokenCount`.
//! - Inline multimodal images (`inlineData`) in both user messages and tool results.
//! - Deterministic synthetic tool call IDs generated once when a provider omits `call.id`.
//! - Cloud Code envelope (`{ model, project, requestType, userAgent, requestId, request }`),
//!   `chunk.response` unwrapping, Gemini schema sanitizer, and `fallback_base_urls` failover on 403/404.

use crate::catalog::ResolvedProviderSpec;
use crate::compat::{
    append_session_affinity_headers, can_replay_origin, is_retryable_status,
    sanitize_gemini_schema, session_cache_key,
};
use crate::registry::ApiAdapter;
use crate::sse::{
    Flow, HTTP_HEADERS_TIMEOUT, SseOutcome, SseSink, SseUnit, drive_sse, http_error, send_done,
    send_error, send_provider_error,
};
use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    CarnotError, ContentBlock, ContentOrigin, ProviderWebCapabilities, ReasoningEffort, Result,
    Role, StopReason, ToolResultBlock, Usage,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const API_GENERATIVE: &str = "google-generative";
const API_CLOUDCODE: &str = "google-cloudcode";
const SKIP_THOUGHT_SIG_SENTINEL: &str = "skip_thought_signature_validator";

static SYNTHETIC_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct GoogleGenerativeAdapter;

impl ApiAdapter for GoogleGenerativeAdapter {
    fn api_id(&self) -> &'static str {
        API_GENERATIVE
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        Ok(Arc::new(GoogleProvider::from_spec(spec.clone(), false)))
    }
}

#[derive(Debug)]
pub struct GoogleCloudCodeAdapter;

impl ApiAdapter for GoogleCloudCodeAdapter {
    fn api_id(&self) -> &'static str {
        API_CLOUDCODE
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        Ok(Arc::new(GoogleProvider::from_spec(spec.clone(), true)))
    }
}

#[derive(Debug, Clone)]
pub struct GoogleProvider {
    client: reqwest::Client,
    spec: ResolvedProviderSpec,
    cloudcode_envelope: bool,
}

impl GoogleProvider {
    pub fn from_spec(spec: ResolvedProviderSpec, cloudcode_envelope: bool) -> Self {
        let client = crate::build_http_client_for_url(&spec.base_url);
        Self {
            client,
            spec,
            cloudcode_envelope,
        }
    }

    fn api_id(&self) -> &'static str {
        if self.cloudcode_envelope {
            API_CLOUDCODE
        } else {
            API_GENERATIVE
        }
    }

    /// Builds the inner Gemini `GenerateContent` request payload.
    pub fn build_inner_body(&self, req: &ProviderRequest) -> Value {
        let compat = self.spec.effective_compat(&req.model);
        let api_id = self.api_id();

        // Map tool_use_id -> function name so `functionResponse.name` always matches its call.
        let mut id_to_name: HashMap<String, String> = HashMap::new();
        for msg in &req.messages {
            for b in &msg.content {
                if let ContentBlock::ToolUse { id, name, .. } = b {
                    id_to_name.insert(id.clone(), name.clone());
                }
            }
        }

        // Static system prompt (+ optional provider data-driven preamble, kept constant for cache!)
        let mut system_parts: Vec<Value> = Vec::new();
        if let Some(ref preamble) = compat.system_preamble
            && !preamble.is_empty()
        {
            system_parts.push(json!({ "text": preamble }));
        }
        system_parts.push(json!({ "text": req.static_system_prompt }));

        let mut contents: Vec<Value> = Vec::new();
        for msg in &req.messages {
            let role = match msg.role {
                Role::Assistant => "model",
                Role::User | Role::System => "user",
            };
            let mut parts: Vec<Value> = Vec::new();
            let mut saw_first_fn_call_in_turn = false;

            for b in &msg.content {
                match b {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        parts.push(json!({ "text": text }));
                    }
                    ContentBlock::Thinking {
                        thinking,
                        signature,
                        origin,
                    } => {
                        if can_replay_origin(
                            origin.as_ref(),
                            api_id,
                            &self.spec.provider_id,
                            &req.model,
                            false,
                        ) {
                            let mut part = json!({
                                "thought": true,
                                "text": thinking,
                            });
                            if let Some(sig) = signature
                                && let Some(obj) = part.as_object_mut()
                            {
                                obj.insert("thoughtSignature".into(), json!(sig));
                            }
                            parts.push(part);
                        }
                    }
                    ContentBlock::Image {
                        media_type,
                        data_base64,
                    } => {
                        parts.push(json!({
                            "inlineData": {
                                "mimeType": media_type,
                                "data": data_base64,
                            }
                        }));
                    }
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        provider_meta,
                        origin,
                        ..
                    } => {
                        let same_origin = can_replay_origin(
                            origin.as_ref(),
                            api_id,
                            &self.spec.provider_id,
                            &req.model,
                            false,
                        );
                        let mut part = json!({
                            "functionCall": {
                                "id": id,
                                "name": name,
                                "args": input,
                            }
                        });
                        if let Some(obj) = part.as_object_mut() {
                            if same_origin {
                                if let Some(sig) = provider_meta
                                    .as_ref()
                                    .and_then(|m| m.get("thoughtSignature"))
                                    .and_then(Value::as_str)
                                {
                                    obj.insert("thoughtSignature".into(), json!(sig));
                                }
                            } else if !saw_first_fn_call_in_turn {
                                // Cross-model unsigned functionCall sentinel (never overwrite real sigs!)
                                obj.insert(
                                    "thoughtSignature".into(),
                                    json!(SKIP_THOUGHT_SIG_SENTINEL),
                                );
                            }
                        }
                        saw_first_fn_call_in_turn = true;
                        parts.push(part);
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => {
                        let fn_name = id_to_name
                            .get(tool_use_id)
                            .cloned()
                            .unwrap_or_else(|| "tool".to_string());
                        let mut text_out = String::new();
                        let mut inline_imgs: Vec<Value> = Vec::new();
                        for tb in content {
                            match tb {
                                ToolResultBlock::Text { text } => {
                                    if !text_out.is_empty() {
                                        text_out.push('\n');
                                    }
                                    text_out.push_str(text);
                                }
                                ToolResultBlock::Image {
                                    media_type,
                                    data_base64,
                                } => {
                                    inline_imgs.push(json!({
                                        "inlineData": {
                                            "mimeType": media_type,
                                            "data": data_base64,
                                        }
                                    }));
                                }
                            }
                        }
                        let key = if *is_error { "error" } else { "output" };
                        let response = Value::from_iter([
                            ("id", Value::String(tool_use_id.clone())),
                            ("name", fn_name.into()),
                            ("response", Value::from_iter([(key, text_out)])),
                        ]);
                        parts.push(Value::from_iter([("functionResponse", response)]));
                        parts.extend(inline_imgs);
                    }
                    ContentBlock::Opaque { .. } | ContentBlock::Text { .. } => {
                        // Drop foreign opaques (e.g. Anthropic `redacted_thinking`, OpenAI `reasoning`)
                        // and empty text blocks.
                    }
                }
            }

            if parts.is_empty() {
                continue;
            }
            // Coalesce consecutive identical roles (`user` + `user` or `model` + `model`)
            if let Some(last) = contents.last_mut()
                && last.get("role").and_then(Value::as_str) == Some(role)
                && let Some(prev_parts) = last.get_mut("parts").and_then(Value::as_array_mut)
            {
                prev_parts.extend(parts);
            } else {
                contents.push(Value::from_iter([
                    ("role", role.into()),
                    ("parts", Value::Array(parts)),
                ]));
            }
        }

        for note in &req.ephemeral_tail_notes {
            if !note.trim().is_empty() {
                if let Some(last) = contents.last_mut()
                    && last.get("role").and_then(Value::as_str) == Some("user")
                    && let Some(prev_parts) = last.get_mut("parts").and_then(Value::as_array_mut)
                {
                    prev_parts.push(json!({ "text": note }));
                } else {
                    contents.push(json!({ "role": "user", "parts": [{ "text": note }] }));
                }
            }
        }

        let sanitize = compat
            .sanitize_tool_schemas
            .unwrap_or(self.cloudcode_envelope);
        let decls: Vec<Value> = req
            .tools
            .iter()
            .filter(|t| !t.defer_loading)
            .map(|t| {
                if sanitize {
                    Value::from_iter([
                        ("name", Value::String(t.name.clone())),
                        ("description", Value::String(t.description.clone())),
                        ("parameters", sanitize_gemini_schema(&t.input_schema)),
                    ])
                } else {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parametersJsonSchema": t.input_schema,
                    })
                }
            })
            .collect();

        let mut gen_cfg = json!({
            "maxOutputTokens": req.max_output_tokens,
        });
        if let Some(gc) = gen_cfg.as_object_mut() {
            let include_thoughts = compat.include_thoughts.unwrap_or(true);
            match compat.thinking_style.as_deref() {
                Some("level") => {
                    let allow_xhigh = compat.supports_xhigh_reasoning.unwrap_or(false);
                    let level = match req.effort {
                        ReasoningEffort::Low => "LOW",
                        ReasoningEffort::Medium => "MEDIUM",
                        ReasoningEffort::Xhigh | ReasoningEffort::Max if allow_xhigh => "XHIGH",
                        ReasoningEffort::High | ReasoningEffort::Xhigh | ReasoningEffort::Max => {
                            "HIGH"
                        }
                    };
                    gc.insert(
                        "thinkingConfig".into(),
                        json!({
                            "includeThoughts": include_thoughts,
                            "thinkingLevel": level,
                        }),
                    );
                }
                Some("budget") => {
                    let desired: u32 = match req.effort {
                        ReasoningEffort::Low => 2_048,
                        ReasoningEffort::Medium => 8_192,
                        ReasoningEffort::High => 16_384,
                        ReasoningEffort::Xhigh | ReasoningEffort::Max => 24_576,
                    };
                    let max_budget = req.max_output_tokens.saturating_sub(1_024).max(1_024);
                    let budget = desired.min(max_budget);
                    gc.insert(
                        "thinkingConfig".into(),
                        json!({
                            "includeThoughts": include_thoughts,
                            "thinkingBudget": budget,
                        }),
                    );
                }
                _ => {}
            }
        }

        let system = Value::from_iter([("parts", Value::Array(system_parts))]);
        let mut inner = Value::from_iter([
            ("systemInstruction", system),
            ("contents", Value::Array(contents)),
            ("generationConfig", gen_cfg),
        ]);
        let mut tools_arr: Vec<Value> = Vec::new();
        if !decls.is_empty() {
            tools_arr.push(Value::from_iter([(
                "functionDeclarations",
                Value::Array(decls),
            )]));
        }
        if !req.disable_tool_use {
            if req.native_web.search && compat.supports_native_web_search.unwrap_or(false) {
                tools_arr.push(json!({ "googleSearch": {} }));
            }
            if req.native_web.fetch && compat.supports_native_web_fetch.unwrap_or(false) {
                tools_arr.push(json!({ "urlContext": {} }));
            }
        }
        if !tools_arr.is_empty()
            && let Some(obj) = inner.as_object_mut()
        {
            obj.insert("tools".into(), Value::Array(tools_arr));
            if req.disable_tool_use {
                obj.insert(
                    "toolConfig".into(),
                    json!({ "functionCallingConfig": { "mode": "NONE" } }),
                );
            }
        }
        inner
    }

    /// Builds the final wire body (either direct Gemini payload or Cloud Code envelope).
    pub fn build_body(&self, req: &ProviderRequest) -> Value {
        let compat = self.spec.effective_compat(&req.model);
        let inner = self.build_inner_body(req);
        let mut body = if self.cloudcode_envelope {
            let prefix_short: String = req.prefix_hash.chars().take(8).collect();
            let req_id = format!(
                "carnot-{prefix_short}-{}",
                SYNTHETIC_CALL_SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let request_type = compat.envelope_request_type.as_deref().unwrap_or("agent");
            let user_agent = compat.envelope_user_agent.as_deref().unwrap_or("carnot");
            let mut env = Value::from_iter([
                ("model", Value::String(req.model.clone())),
                ("request", inner),
                ("requestType", request_type.into()),
                ("userAgent", user_agent.into()),
                ("requestId", req_id.into()),
            ]);
            if let Some(ref proj) = self.spec.project_id
                && let Some(obj) = env.as_object_mut()
            {
                obj.insert("project".into(), json!(proj));
            }
            env
        } else {
            inner
        };
        self.spec.apply_body_patches(&req.model, &mut body);
        body
    }

    fn endpoint_urls(&self, model: &str) -> Vec<String> {
        let mut bases = vec![self.spec.base_url.clone()];
        bases.extend(self.spec.fallback_base_urls.iter().cloned());
        bases
            .into_iter()
            .filter(|b| !b.is_empty())
            .map(|base| {
                let b = base.trim_end_matches('/');
                if self.cloudcode_envelope {
                    format!("{b}/v1internal:streamGenerateContent?alt=sse")
                } else if b.ends_with("/v1beta") || b.ends_with("/v1") || b.ends_with("/v1alpha") {
                    format!("{b}/models/{model}:streamGenerateContent?alt=sse")
                } else {
                    format!("{b}/v1beta/models/{model}:streamGenerateContent?alt=sse")
                }
            })
            .collect()
    }
}

impl Provider for GoogleProvider {
    fn name(&self) -> &str {
        &self.spec.provider_id
    }

    fn web_capabilities(&self, model: &str) -> ProviderWebCapabilities {
        let compat = self.spec.effective_compat(model);
        ProviderWebCapabilities {
            native_search: compat.supports_native_web_search.unwrap_or(false),
            native_fetch: compat.supports_native_web_fetch.unwrap_or(false),
        }
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            let body = self.build_body(&request);
            let urls = self.endpoint_urls(&request.model);
            if urls.is_empty() {
                return Err(CarnotError::Provider {
                    provider: self.spec.provider_id.clone(),
                    message: "no base_url configured".into(),
                    retryable: false,
                    retry_after_ms: None,
                });
            }

            let mut resp_opt: Option<reqwest::Response> = None;
            let mut last_err: Option<CarnotError> = None;

            let cache_key = session_cache_key(&request.prefix_hash, &request.session_id);

            for (idx, raw_url) in urls.iter().enumerate() {
                // Re-evaluate per target URL so falling back from a custom gateway to an official
                // upstream fallback_base_url never forwards gateway-only session-affinity headers.
                let url_compat = self.spec.effective_compat_for_url(&request.model, raw_url);
                let mut extra_headers: Vec<(String, String)> = Vec::new();
                append_session_affinity_headers(
                    &url_compat,
                    &self.spec.headers,
                    &cache_key,
                    &mut extra_headers,
                );
                let send_res = match crate::send_authorized_json_post(
                    &self.client,
                    &self.spec,
                    raw_url,
                    &extra_headers,
                    &body,
                    HTTP_HEADERS_TIMEOUT,
                )
                .await
                {
                    Ok(r) => r,
                    Err(err) => {
                        if idx + 1 < urls.len() {
                            tracing::warn!(
                                provider = %self.spec.provider_id,
                                "endpoint error; trying fallback_base_urls"
                            );
                            last_err = Some(err);
                            continue;
                        }
                        return Err(err);
                    }
                };

                let status = send_res.status();
                if status.is_success() {
                    resp_opt = Some(send_res);
                    break;
                }
                let mut err = http_error(&self.spec.provider_id, send_res).await;

                // Fallback to next configured endpoint (e.g. daily -> prod) on 403 / 404!
                if matches!(status.as_u16(), 403 | 404)
                    && idx + 1 < urls.len()
                    && let CarnotError::Provider { retryable, .. } = &mut err
                {
                    tracing::warn!(
                        provider = %self.spec.provider_id,
                        status = status.as_u16(),
                        "endpoint returned 403/404; trying fallback_base_urls"
                    );
                    *retryable = false;
                    last_err = Some(err);
                    continue;
                }
                return Err(err);
            }

            let Some(resp) = resp_opt else {
                return Err(last_err.unwrap_or_else(|| CarnotError::Provider {
                    provider: self.spec.provider_id.clone(),
                    message: "all endpoints failed".into(),
                    retryable: false,
                    retry_after_ms: None,
                }));
            };

            let (tx, rx) = mpsc::channel(64);
            let pricing = self.spec.effective_pricing(&request.model);
            let origin = Some(ContentOrigin::new(
                self.api_id(),
                &self.spec.provider_id,
                &request.model,
            ));
            let mut sink = GeminiSink {
                unwrap_envelope: self.cloudcode_envelope,
                origin,
                ..GeminiSink::default()
            };

            tokio::spawn(async move {
                match drive_sse(resp, &cancel, &tx, SseUnit::Event, &mut sink).await {
                    SseOutcome::Finished => sink.finish(&tx, pricing).await,
                    SseOutcome::Cancelled => send_error(&tx, "cancelled", false).await,
                    SseOutcome::Aborted => {}
                }
            });

            Ok(rx)
        })
    }
}

/// `streamGenerateContent` chunks accumulated into one assistant message.
#[derive(Default)]
struct GeminiSink {
    /// Cloud Code wraps each chunk in `{ "response": … }`.
    unwrap_envelope: bool,
    origin: Option<ContentOrigin>,
    text: String,
    thinking: String,
    thinking_sig: Option<String>,
    tool_blocks: Vec<ContentBlock>,
    /// `(title, uri)` of the grounding sources cited so far, capped at 10.
    grounding_sources: Vec<(String, String)>,
    usage: Usage,
    stop_reason: StopReason,
    saw_any_candidate: bool,
}

impl GeminiSink {
    fn on_usage(&mut self, um: &Value) {
        let count = |key: &str| um.get(key).and_then(Value::as_u64).unwrap_or(0);
        let cached = count("cachedContentTokenCount");
        let thoughts = count("thoughtsTokenCount");
        self.usage.cache_read_tokens = cached;
        self.usage.input_tokens = count("promptTokenCount").saturating_sub(cached);
        self.usage.output_tokens = count("candidatesTokenCount").saturating_add(thoughts);
        self.usage.reasoning_tokens = thoughts;
    }

    fn on_grounding_chunks(&mut self, chunks: &[Value]) {
        for chunk in chunks {
            if self.grounding_sources.len() >= 10 {
                break;
            }
            if let Some(uri) = chunk.pointer("/web/uri").and_then(Value::as_str)
                && !uri.is_empty()
                && !self.grounding_sources.iter().any(|(_, u)| u == uri)
            {
                let title = chunk
                    .pointer("/web/title")
                    .and_then(Value::as_str)
                    .filter(|t| !t.trim().is_empty())
                    .unwrap_or(uri);
                self.grounding_sources
                    .push((title.to_string(), uri.to_string()));
            }
        }
    }

    async fn on_part(&mut self, part: &Value, tx: &mpsc::Sender<StreamEvent>) {
        let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
        let part_sig = part
            .get("thoughtSignature")
            .and_then(Value::as_str)
            .map(str::to_string);

        if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let id = fc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(
                    || {
                        let seq = SYNTHETIC_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
                        format!("call_{name}_{seq}")
                    },
                    str::to_string,
                );
            let input = fc.get("args").cloned().unwrap_or_else(|| json!({}));
            let _ = tx
                .send(StreamEvent::ToolCallReady {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    invalid_json: None,
                })
                .await;
            self.tool_blocks.push(ContentBlock::ToolUse {
                id,
                name,
                input,
                invalid_json: None,
                provider_meta: part_sig.map(|sig| json!({ "thoughtSignature": sig })),
                origin: self.origin.clone(),
            });
        } else if let Some(txt) = part.get("text").and_then(Value::as_str) {
            // Gemini 3 attaches thoughtSignature to the final text part on non-tool turns
            if let Some(sig) = part_sig {
                self.thinking_sig = Some(sig);
            }
            if is_thought {
                self.thinking.push_str(txt);
                let _ = tx.send(StreamEvent::ThinkingDelta(txt.to_string())).await;
            } else {
                self.text.push_str(txt);
                let _ = tx.send(StreamEvent::TextDelta(txt.to_string())).await;
            }
        } else if is_thought && let Some(sig) = part_sig {
            self.thinking_sig = Some(sig);
        }
    }

    async fn finish(mut self, tx: &mpsc::Sender<StreamEvent>, pricing: carnot_core::ModelPricing) {
        if !self.saw_any_candidate {
            send_error(tx, "stream ended without any candidate response", true).await;
            return;
        }

        let missing_sources: Vec<&(String, String)> = self
            .grounding_sources
            .iter()
            .filter(|(_, uri)| !self.text.contains(uri.as_str()))
            .collect();
        if !missing_sources.is_empty() && self.tool_blocks.is_empty() {
            use std::fmt::Write as _;
            let mut footer = String::from("\n\nSources:\n");
            for (title, uri) in missing_sources {
                let _ = writeln!(footer, "- [{title}]({uri})");
            }
            self.text.push_str(&footer);
            let _ = tx.send(StreamEvent::TextDelta(footer)).await;
        }

        let mut blocks: Vec<ContentBlock> = Vec::new();
        if !self.thinking.is_empty() || self.thinking_sig.is_some() {
            blocks.push(ContentBlock::Thinking {
                thinking: self.thinking,
                signature: self.thinking_sig,
                origin: self.origin,
            });
        }
        if !self.text.is_empty() {
            blocks.push(ContentBlock::Text { text: self.text });
        }
        if !self.tool_blocks.is_empty() && self.stop_reason == StopReason::EndTurn {
            self.stop_reason = StopReason::ToolUse;
        }
        blocks.extend(self.tool_blocks);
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

impl SseSink for GeminiSink {
    async fn on_data(&mut self, data: &str, tx: &mpsc::Sender<StreamEvent>) -> Flow {
        let Ok(raw_v) = serde_json::from_str::<Value>(data) else {
            return Flow::Continue;
        };
        if let Some(err) = raw_v.get("error") {
            let code = err.get("code").and_then(Value::as_u64).unwrap_or(500);
            send_provider_error(tx, err.to_string(), is_retryable_status(code as u16)).await;
            return Flow::Abort;
        }
        let v = if self.unwrap_envelope {
            raw_v.get("response").unwrap_or(&raw_v)
        } else {
            &raw_v
        };

        if let Some(um) = v.get("usageMetadata") {
            self.on_usage(um);
        }
        let Some(cand) = v.pointer("/candidates/0") else {
            return Flow::Continue;
        };
        self.saw_any_candidate = true;
        if let Some(fr) = cand.get("finishReason").and_then(Value::as_str) {
            if fr == "MALFORMED_FUNCTION_CALL" {
                send_error(tx, "provider returned MALFORMED_FUNCTION_CALL", true).await;
                return Flow::Abort;
            }
            self.stop_reason = match fr {
                "MAX_TOKENS" => StopReason::MaxTokens,
                "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT" | "BLOCKLIST" => StopReason::Refusal,
                _ => StopReason::EndTurn,
            };
        }
        if let Some(chunks) = cand
            .pointer("/groundingMetadata/groundingChunks")
            .and_then(Value::as_array)
        {
            self.on_grounding_chunks(chunks);
        }
        if let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) {
            for part in parts {
                self.on_part(part, tx).await;
            }
        }
        Flow::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{CompatFlags, ResolvedAuth, UsageMap};
    use carnot_core::{CacheTtl, Message};
    use std::collections::BTreeMap;

    fn make_spec(base_url: &str) -> ResolvedProviderSpec {
        ResolvedProviderSpec {
            provider_id: "gemini".into(),
            api: "google-generative".into(),
            base_url: base_url.into(),
            fallback_base_urls: vec![],
            project_id: None,
            auth: ResolvedAuth::None,
            headers: BTreeMap::new(),
            query_params: BTreeMap::new(),
            betas: vec![],
            cache_diagnosis_beta: None,
            native_tool_search: false,
            compat: CompatFlags::default(),
            base_compat: None,
            model_routes: Vec::new(),
            usage_map: UsageMap::default(),
            body_patch: None,
            subprocess: None,
            catalog_models: BTreeMap::new(),
        }
    }

    #[test]
    fn endpoint_urls_normalizes_bare_host_and_preserves_v1beta() {
        let p_bare = GoogleProvider::from_spec(make_spec("https://gateway.example.com"), false);
        assert_eq!(
            p_bare.endpoint_urls("gemini-3-pro"),
            vec![
                "https://gateway.example.com/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse"
            ]
        );

        let p_v1beta =
            GoogleProvider::from_spec(make_spec("https://api.example.com/v1beta/"), false);
        assert_eq!(
            p_v1beta.endpoint_urls("gemini-3-pro"),
            vec![
                "https://api.example.com/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse"
            ],
            "v1beta suffix must not be duplicated"
        );
    }

    #[test]
    fn build_body_preserves_same_origin_thought_signature_strips_foreign_and_wraps_cloudcode() {
        use carnot_core::{NativeWebConfig, ToolSpec};

        let same_origin = ContentOrigin::new("google-generative", "gemini", "gemini-3-pro");
        let foreign_origin =
            ContentOrigin::new("anthropic-messages", "anthropic", "claude-sonnet-5-5");

        let req = ProviderRequest {
            model: "gemini-3-pro".into(),
            static_system_prompt: "SYS_GEMINI".into(),
            tools: vec![ToolSpec {
                name: "Read".into(),
                description: "Read file".into(),
                input_schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
                defer_loading: false,
            }],
            prefix_hash: "ph".into(),
            session_id: "sess".into(),
            messages: vec![
                Arc::new(Message::user_text("read Cargo.toml")),
                Arc::new(Message {
                    role: Role::Assistant,
                    provenance: carnot_core::PromptProvenance::Directive,
                    content: vec![
                        ContentBlock::ToolUse {
                            id: "call_same".into(),
                            name: "Read".into(),
                            input: json!({"path": "Cargo.toml"}),
                            invalid_json: None,
                            provider_meta: Some(json!({"thoughtSignature": "sig_valid_123"})),
                            origin: Some(same_origin),
                        },
                        ContentBlock::ToolUse {
                            id: "call_foreign".into(),
                            name: "Read".into(),
                            input: json!({"path": "README.md"}),
                            invalid_json: None,
                            provider_meta: Some(json!({"thoughtSignature": "sig_foreign_999"})),
                            origin: Some(foreign_origin),
                        },
                    ],
                }),
            ],
            checkpoint_index: None,
            max_output_tokens: 2048,
            effort: ReasoningEffort::High,
            cache_ttl: CacheTtl::Short,
            skip_tail_cache_write: false,
            disable_tool_use: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: vec![],
            diagnosis_session_id: None,
            sticky_turn_id: None,
        };

        let direct = GoogleProvider::from_spec(
            make_spec("https://mock-gemini.example.internal/v1beta"),
            false,
        );
        let body = direct.build_body(&req);
        assert_eq!(
            body.pointer("/systemInstruction/parts/0/text"),
            Some(&json!("SYS_GEMINI")),
            "systemInstruction must carry static prompt"
        );
        let model_parts = body["contents"][1]["parts"]
            .as_array()
            .expect("model parts");
        assert_eq!(
            model_parts[0].get("thoughtSignature"),
            Some(&json!("sig_valid_123")),
            "same-origin thoughtSignature must be preserved"
        );
        assert!(
            model_parts[1].get("thoughtSignature").is_none(),
            "foreign-origin thoughtSignature must be stripped"
        );

        let mut cc_spec = make_spec("https://mock-cloudcode.example.internal");
        cc_spec.api = "google-cloudcode".into();
        cc_spec.project_id = Some("proj-123".into());
        let cc = GoogleProvider::from_spec(cc_spec, true);
        let cc_body = cc.build_body(&req);
        assert_eq!(
            cc_body["project"],
            json!("proj-123"),
            "cloudcode envelope must include project"
        );
        assert_eq!(
            cc_body["model"],
            json!("gemini-3-pro"),
            "cloudcode envelope must include model"
        );
        assert!(
            cc_body.get("request").is_some_and(Value::is_object),
            "cloudcode envelope must wrap inner request"
        );
    }

    #[tokio::test]
    async fn stream_parses_thoughts_function_calls_thought_signature_and_safety_refusal() {
        use crate::test_support::{collect_stream, mock_sse, stream_request};

        let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true,\"text\":\"reasoning...\"},{\"text\":\"Done.\"},{\"functionCall\":{\"name\":\"Read\",\"args\":{\"path\":\"a.rs\"}},\"thoughtSignature\":\"sig_xyz\"}]},\"finishReason\":\"SAFETY\"}],\"usageMetadata\":{\"promptTokenCount\":500,\"cachedContentTokenCount\":300,\"candidatesTokenCount\":25,\"thoughtsTokenCount\":10}}\n\n";
        let base = mock_sse(sse).await;
        let provider = GoogleProvider::from_spec(make_spec(&format!("{base}/v1beta")), false);
        let req = stream_request("gemini-3-pro", "ph");

        let rx = provider
            .stream(req, CancellationToken::new())
            .await
            .expect("stream");
        let stream = collect_stream(rx).await;
        let (msg, usage, stop_reason) = (stream.message, stream.usage, stream.stop_reason);

        assert_eq!(
            stop_reason,
            StopReason::Refusal,
            "SAFETY finishReason must map to StopReason::Refusal"
        );
        assert_eq!(
            usage.cache_read_tokens, 300,
            "cachedContentTokenCount must map"
        );
        assert_eq!(usage.input_tokens, 200, "uncached input = 500 - 300");
        assert_eq!(usage.reasoning_tokens, 10, "thoughtsTokenCount must map");
        assert!(
            msg.content.iter().any(|b| matches!(
                b,
                ContentBlock::ToolUse { name, provider_meta: Some(meta), .. }
                    if name == "Read" && meta.get("thoughtSignature") == Some(&json!("sig_xyz"))
            )),
            "functionCall thoughtSignature must be captured in provider_meta"
        );
    }

    #[test]
    fn gemini_4_neon_emits_xhigh_thinking_level_while_carbon_clamps_to_high() {
        let spec = ResolvedProviderSpec::from_catalog(
            "gemini",
            "google-generative",
            "https://gateway.example.internal",
            ResolvedAuth::None,
        );
        let provider = GoogleProvider::from_spec(spec, false);

        let mut req_neon = crate::test_support::stream_request("gemini-4-neon", "ph");
        req_neon.effort = ReasoningEffort::Xhigh;
        let body_neon = provider.build_body(&req_neon);
        assert_eq!(
            body_neon.pointer("/generationConfig/thinkingConfig/thinkingLevel"),
            Some(&json!("XHIGH"))
        );

        let mut req_carbon = crate::test_support::stream_request("gemini-4-carbon", "ph");
        req_carbon.effort = ReasoningEffort::Xhigh;
        let body_carbon = provider.build_body(&req_carbon);
        assert_eq!(
            body_carbon.pointer("/generationConfig/thinkingConfig/thinkingLevel"),
            Some(&json!("HIGH"))
        );
    }
}
