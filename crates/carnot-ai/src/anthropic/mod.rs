//! Anthropic Messages wire protocol adapter (`api = "anthropic-messages"`).
//!
//! Zero hardcoded provider names or URLs! Auth scheme (`Bearer` vs `x-api-key` — never both),
//! base URL, headers, `betas`, model capabilities, pricing, and `body_patch` all come from
//! `ResolvedProviderSpec` (`providers.json`).

mod request;
mod stream;
#[cfg(test)]
mod tests;

pub use carnot_core::sse::find_frame_end as find_sse_frame_end;

use self::stream::{SseParseState, handle_sse_data};
use crate::catalog::{ProviderCatalog, ResolvedAuth, ResolvedProviderSpec};
use crate::compat::{
    append_session_affinity_headers, is_retryable_status, parse_rate_limit_windows,
    session_cache_key,
};
use crate::registry::ApiAdapter;
use crate::sse::{
    Flow, HTTP_HEADERS_TIMEOUT, SseOutcome, SseSink, SseUnit, drive_sse, http_error, send_done,
    send_error, send_provider_error,
};
use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    CarnotError, ContentBlock, ContentOrigin, ProviderWebCapabilities, Result, Usage,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const API_ID: &str = "anthropic-messages";
const MAX_TRACKED_SESSIONS: usize = 1_024;
const MAX_TRACKED_SEARCHES: usize = 4_096;
const KEEP_WARM_TIMEOUT: Duration = Duration::from_secs(15);

/// Optional wire-framing hook allowing external `anthropic-messages`-based provider extensions
/// to customize HTTP headers, beta flags, system blocks, and tool-name casing without duplicating
/// the streaming HTTP/SSE client or polluting `carnot-ai` with vendor-specific logic.
pub trait AnthropicWireHook: Send + Sync + std::fmt::Debug {
    /// Additional HTTP headers (inserted only when not already present in `spec.headers`).
    fn extra_headers(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Additional `anthropic-beta` values appended before request dispatch.
    fn extra_betas(&self) -> Vec<String> {
        Vec::new()
    }

    /// Maps an outgoing tool name onto its wire name.
    fn map_outgoing_tool_name<'a>(&self, name: &'a str) -> &'a str {
        name
    }

    /// Maps an incoming streamed `tool_use` name back to Carnot's declared tool name.
    fn map_incoming_tool_name(&self, wire_name: &str, _declared_tools: &[String]) -> String {
        wire_name.to_owned()
    }

    /// Optional custom `system` blocks. When `Some(blocks)` is returned, `system` carries those
    /// blocks and Carnot's static system prompt is relocated to the start of the first user
    /// message with BP1 cache control intact.
    fn override_system_blocks(&self, _first_user_text: &str) -> Option<Vec<Value>> {
        None
    }
}

#[derive(Debug)]
pub struct AnthropicMessagesAdapter;

impl ApiAdapter for AnthropicMessagesAdapter {
    fn api_id(&self) -> &'static str {
        API_ID
    }

    fn build(&self, spec: &ResolvedProviderSpec) -> Result<Arc<dyn Provider>> {
        let p = AnthropicProvider::from_spec(spec.clone());
        if tokio::runtime::Handle::try_current().is_ok() {
            p.spawn_prewarm();
        }
        Ok(Arc::new(p))
    }
}

fn messages_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    }
}

/// Anthropic Messages API provider with hybrid cache TTLs, cache diagnostics, and TLS pre-warm.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    client: reqwest::Client,
    spec: ResolvedProviderSpec,
    cache_diagnosis: bool,
    /// Last response id per `ProviderRequest::session_id`: one provider instance serves the
    /// coordinator and its subagents, whose cache diagnostics must not cross sessions.
    last_message_id: Arc<std::sync::Mutex<HashMap<String, String>>>,
    /// `tool_use_id` of the web search results the API refused to decrypt, replayed as text.
    unreadable_searches: Arc<std::sync::Mutex<HashSet<String>>>,
    wire_hook: Option<Arc<dyn AnthropicWireHook>>,
}

impl AnthropicProvider {
    /// Convenience constructor for direct Rust embedding & tests using embedded catalog metadata.
    pub fn new(api_key: String) -> Self {
        Self::with_base_url(api_key, ProviderCatalog::embedded_base_url("anthropic"))
    }

    pub fn with_base_url(api_key: String, base_url: String) -> Self {
        let auth = ResolvedAuth::Header {
            name: "x-api-key".into(),
            value: api_key,
            source: "direct".into(),
        };
        let mut spec = ResolvedProviderSpec::direct("anthropic", API_ID, base_url, auth);
        spec.headers
            .insert("anthropic-version".into(), "2023-06-01".into());
        spec.cache_diagnosis_beta = Some("cache-diagnosis-2026-04-07".into());
        spec.native_tool_search = true;
        Self::from_spec(spec)
    }

    pub fn from_spec(spec: ResolvedProviderSpec) -> Self {
        let client = crate::build_http_client_for_url(&spec.base_url);
        let cache_diagnosis = std::env::var("CARNOT_CACHE_DIAGNOSIS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            client,
            spec,
            cache_diagnosis,
            last_message_id: Arc::new(std::sync::Mutex::new(HashMap::new())),
            unreadable_searches: Arc::new(std::sync::Mutex::new(HashSet::new())),
            wire_hook: None,
        }
    }

    /// Attaches an optional [`AnthropicWireHook`] for protocol-compatible extensions.
    #[must_use]
    pub fn with_wire_hook(mut self, hook: Arc<dyn AnthropicWireHook>) -> Self {
        self.wire_hook = Some(hook);
        self
    }

    pub(super) fn wire_hook(&self) -> Option<&dyn AnthropicWireHook> {
        self.wire_hook.as_deref()
    }

    #[must_use]
    pub fn with_cache_diagnosis(mut self, enabled: bool) -> Self {
        self.cache_diagnosis = enabled;
        self
    }

    /// Background non-blocking DNS+TLS pool pre-warming toward remote HTTPS endpoints.
    pub fn spawn_prewarm(&self) {
        if !self.spec.base_url.starts_with("https://") {
            return;
        }
        let client = self.client.clone();
        let url = messages_url(&self.spec.base_url);
        tokio::spawn(async move {
            let _ = tokio::time::timeout(Duration::from_secs(3), client.head(&url).send()).await;
        });
    }

    fn supports_mid_system_role(&self, model: &str) -> bool {
        self.spec
            .model_entry(model)
            .and_then(|m| m.supports_mid_system_role)
            .unwrap_or(false)
    }

    fn supports_effort(&self, model: &str) -> bool {
        self.spec
            .model_entry(model)
            .and_then(|m| m.supports_effort)
            .unwrap_or(false)
    }

    fn supports_xhigh(&self, model: &str) -> bool {
        self.spec
            .model_entry(model)
            .and_then(|m| m.supports_xhigh)
            .unwrap_or(false)
    }

    /// Version, hook and beta headers of a Messages request. Betas can change how the prompt is
    /// rendered, so a cache refresh sends the same set as the request it refreshes.
    pub(crate) fn request_headers(&self, request: &ProviderRequest) -> Vec<(String, String)> {
        let mut extra_headers: Vec<(String, String)> = Vec::new();
        let has_header = |name: &str| {
            self.spec
                .headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case(name))
        };
        if !has_header("anthropic-version") {
            extra_headers.push(("anthropic-version".into(), "2023-06-01".into()));
        }
        if let Some(hook) = self.wire_hook() {
            for (name, value) in hook.extra_headers() {
                if !has_header(&name) {
                    extra_headers.push((name, value));
                }
            }
        }
        // Data-driven betas (empty by default so gateways/Bedrock/Vertex never 400!)
        let mut betas = self.spec.betas.clone();
        if let Some(hook) = self.wire_hook() {
            for beta in hook.extra_betas() {
                if !betas.iter().any(|b| b == &beta) {
                    betas.push(beta);
                }
            }
        }
        let compat = self.spec.effective_compat(&request.model);
        let cache_key = session_cache_key(&request.prefix_hash, &request.session_id);
        append_session_affinity_headers(
            &compat,
            &self.spec.headers,
            &cache_key,
            &mut extra_headers,
        );
        if request.native_web.fetch
            && compat.supports_native_web_fetch.unwrap_or(false)
            && let Some(ref wf_beta) = compat.native_web_fetch_beta
            && !betas.iter().any(|b| b == wf_beta)
        {
            betas.push(wf_beta.clone());
        }
        if self.cache_diagnosis
            && let Some(ref diag_beta) = self.spec.cache_diagnosis_beta
            && !betas.iter().any(|b| b == diag_beta)
        {
            betas.push(diag_beta.clone());
        }
        if !betas.is_empty() {
            extra_headers.push(("anthropic-beta".into(), betas.join(",")));
        }
        extra_headers
    }

    /// Body of a cache refresh: the request as `stream` would send it, asking for no output.
    /// `None` when the request carries parameters incompatible with Anthropic's `max_tokens: 0`
    /// rule (extended thinking `type: "enabled"`, structured outputs `output_config.format`, or
    /// forced `tool_choice` `"tool"` / `"any"`).
    fn keep_warm_body(&self, request: &ProviderRequest) -> Option<Value> {
        let mut body = self.build_body(request);
        if body.pointer("/thinking/type").and_then(Value::as_str) == Some("enabled")
            || body.pointer("/output_config/format").is_some()
            || matches!(
                body.pointer("/tool_choice/type").and_then(Value::as_str),
                Some("tool" | "any")
            )
        {
            return None;
        }
        let obj = body.as_object_mut()?;
        obj.insert("stream".into(), Value::Bool(false));
        obj.insert("max_tokens".into(), Value::from(0));
        // The diagnosis id would compare this refresh against the reply it follows.
        obj.remove("diagnostics");
        Some(body)
    }

    /// Records the web search results of a request the API rejected for their `encrypted_content`.
    /// Returns `false` when `error` is another failure or the request carries no such result.
    ///
    /// Only the organization that ran a search can decrypt its results, so a session a gateway
    /// moves to another account is rejected on every later turn.
    fn mark_unreadable_searches(&self, error: &CarnotError, body: &Value) -> bool {
        let CarnotError::Provider { message, .. } = error else {
            return false;
        };
        if !message.starts_with("HTTP 400") || !message.contains("Invalid `encrypted_content`") {
            return false;
        }
        let ids = request::search_result_ids(body);
        if ids.is_empty() {
            return false;
        }
        let Ok(mut unreadable) = self.unreadable_searches.lock() else {
            return false;
        };
        if unreadable.len() + ids.len() > MAX_TRACKED_SEARCHES {
            unreadable.clear();
        }
        unreadable.extend(ids);
        true
    }

    fn thinking_mode<'a>(&'a self, model: &str) -> Option<&'a str> {
        let entry = self.spec.model_entry(model)?;
        if let Some(ref mode) = entry.thinking_mode {
            return Some(mode.as_str());
        }
        if entry.needs_adaptive_thinking == Some(true) {
            return Some("adaptive");
        }
        None
    }
}

impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.spec.provider_id
    }

    fn supports_native_tool_search(&self) -> bool {
        self.spec.native_tool_search
    }

    fn web_capabilities(&self, model: &str) -> ProviderWebCapabilities {
        let compat = self.spec.effective_compat(model);
        ProviderWebCapabilities {
            native_search: compat.supports_native_web_search.unwrap_or(false),
            native_fetch: compat.supports_native_web_fetch.unwrap_or(false),
        }
    }

    /// Always `false`: the top-level `output_config.effort` value is rendered into the prompt,
    /// so changing it between two requests of a session invalidates the cached message blocks
    /// (Anthropic prompt-caching invalidation table; arXiv:2612.11850). Vary effort across
    /// sessions (a fresh subagent per role) instead of across turns.
    fn effort_preserves_cache(&self, _model: &str) -> bool {
        false
    }

    fn max_output_affects_cache(&self, model: &str) -> bool {
        self.thinking_mode(model) == Some("budget")
    }

    fn thinking_binds_prefix(&self, model: &str) -> bool {
        self.thinking_mode(model).is_some()
    }

    fn uses_explicit_cache_breakpoints(&self, _model: &str) -> bool {
        true
    }

    fn can_keep_warm(&self, request: &ProviderRequest) -> bool {
        self.keep_warm_body(request).is_some()
    }

    /// Sends the request again with `max_tokens: 0`: the API reads the prompt, restarts the
    /// lifetime of every cache entry it hits, bills the read and returns no content.
    fn keep_warm(
        &self,
        request: &ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<Option<Usage>>> {
        let Some(body) = self.keep_warm_body(request) else {
            return Box::pin(async { Ok(None) });
        };
        let extra_headers = self.request_headers(request);
        let pricing = self.spec.effective_pricing(&request.model);
        let default_ttl = request.cache_ttl;
        Box::pin(async move {
            let raw_url = messages_url(&self.spec.base_url);
            // Prefer an already-ready HTTP response over concurrent cancellation so a billed
            // HTTP 200 never disappears from session metrics.
            let resp = tokio::select! {
                biased;
                res = crate::send_authorized_json_post(
                    &self.client,
                    &self.spec,
                    &raw_url,
                    &extra_headers,
                    &body,
                    KEEP_WARM_TIMEOUT,
                ) => res?,
                () = cancel.cancelled() => return Err(CarnotError::Cancelled),
            };
            let status = resp.status();
            let text = tokio::time::timeout(KEEP_WARM_TIMEOUT, resp.text())
                .await
                .map_err(|_| CarnotError::Provider {
                    provider: self.spec.provider_id.clone(),
                    message: format!(
                        "cache keep-warm body timed out ({}s)",
                        KEEP_WARM_TIMEOUT.as_secs()
                    ),
                    retryable: true,
                    retry_after_ms: None,
                })?
                .unwrap_or_default();
            if !status.is_success() {
                return Err(CarnotError::Provider {
                    provider: self.spec.provider_id.clone(),
                    message: format!("cache keep-warm HTTP {status}: {text}"),
                    retryable: is_retryable_status(status.as_u16()),
                    retry_after_ms: None,
                });
            }
            let parsed: Value = serde_json::from_str(&text).map_err(|e| CarnotError::Provider {
                provider: self.spec.provider_id.clone(),
                message: format!("cache keep-warm returned invalid JSON: {e}"),
                retryable: false,
                retry_after_ms: None,
            })?;
            let mut usage = Usage::default();
            if let Some(u) = parsed.get("usage") {
                stream::add_prompt_usage(&mut usage, u, default_ttl);
                usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            }
            usage.compute_cost(pricing);
            Ok(Some(usage))
        })
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            let raw_url = messages_url(&self.spec.base_url);
            let mut body = self.build_body(&request);
            let extra_headers = self.request_headers(&request);

            let mut rebuilt = false;
            let resp = loop {
                let resp = crate::send_authorized_json_post(
                    &self.client,
                    &self.spec,
                    &raw_url,
                    &extra_headers,
                    &body,
                    HTTP_HEADERS_TIMEOUT,
                )
                .await?;
                if resp.status().is_success() {
                    break resp;
                }
                let error = http_error(&self.spec.provider_id, resp).await;
                if rebuilt || cancel.is_cancelled() || !self.mark_unreadable_searches(&error, &body)
                {
                    return Err(error);
                }
                rebuilt = true;
                body = self.build_body(&request);
            };

            let rate_limits = parse_rate_limit_windows(resp.headers());
            let (tx, rx) = mpsc::channel(64);
            let pricing = self.spec.effective_pricing(&request.model);
            let default_ttl = request.cache_ttl;
            let last_msg_id = Arc::clone(&self.last_message_id);
            let diag_session_id = request
                .diagnosis_session_id
                .clone()
                .unwrap_or_else(|| request.session_id.clone());
            let record_diag_id = !request.skip_tail_cache_write;
            let origin = ContentOrigin::new(API_ID, &self.spec.provider_id, &request.model);
            let stream_hook = self.wire_hook.clone();
            let declared_tools: Vec<String> = if stream_hook.is_some() {
                request.tools.iter().map(|t| t.name.clone()).collect()
            } else {
                Vec::new()
            };

            tokio::spawn(async move {
                let mut sink = MessagesSink {
                    state: SseParseState::default(),
                    default_ttl,
                    wire_hook: stream_hook,
                    declared_tools,
                };
                match drive_sse(resp, &cancel, &tx, SseUnit::Event, &mut sink).await {
                    SseOutcome::Finished => {}
                    SseOutcome::Cancelled => {
                        send_error(&tx, "cancelled", false).await;
                        return;
                    }
                    SseOutcome::Aborted => return,
                }
                let state = sink.state;

                // EOF without `message_stop` is a truncated stream error, never a silent success.
                if !state.saw_message_stop {
                    send_error(&tx, "stream terminated before message_stop", true).await;
                    return;
                }

                if record_diag_id
                    && let Some(mid) = state.message_id
                    && let Ok(mut g) = last_msg_id.lock()
                {
                    if g.len() >= MAX_TRACKED_SESSIONS && !g.contains_key(&diag_session_id) {
                        g.clear();
                    }
                    g.insert(diag_session_id, mid);
                }
                let content: Vec<ContentBlock> = state
                    .blocks
                    .into_values()
                    .map(|b| b.finish(&origin))
                    .collect();
                send_done(
                    &tx,
                    content,
                    state.usage,
                    pricing,
                    state.stop_reason,
                    rate_limits,
                )
                .await;
            });

            Ok(rx)
        })
    }
}

/// Messages API events applied to the block builders of one response.
struct MessagesSink {
    state: SseParseState,
    default_ttl: carnot_core::CacheTtl,
    wire_hook: Option<Arc<dyn AnthropicWireHook>>,
    declared_tools: Vec<String>,
}

impl SseSink for MessagesSink {
    async fn on_data(&mut self, data: &str, tx: &mpsc::Sender<StreamEvent>) -> Flow {
        let failure = handle_sse_data(
            data,
            &mut self.state,
            self.default_ttl,
            self.wire_hook.as_deref(),
            &self.declared_tools,
            tx,
        )
        .await;
        match failure {
            Some((message, retryable)) => {
                send_provider_error(tx, message, retryable).await;
                Flow::Abort
            }
            None => Flow::Continue,
        }
    }
}
