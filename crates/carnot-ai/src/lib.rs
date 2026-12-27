//! Modular, zero-hardcode multi-provider streaming wire layer:
//!   - 3-layer separation: `api` (code adapters) / `provider` (data in `providers.json`) / `model` (data)
//!   - 7 registered protocol adapters: `anthropic-messages`, `openai-completions`, `openai-responses`,
//!     `google-generative`, `google-cloudcode`, `subprocess-jsonl`, `faux`
//!   - Out-of-the-box declarative catalog for Anthropic, `OpenAI`, `OpenAI` Responses, Grok (xAI),
//!     Muse (Meta/Llama), Gemini, Antigravity (Cloud Code), `OpenRouter`, `DeepSeek`, Ollama, Faux
//!   - Origin-aware cross-provider history replay (zero 400s on foreign signatures/opaques)
//!   - Full multimodal image support (incl. tool-result bridge) & declarative `UsageMap`

pub mod anthropic;
pub mod catalog;
pub mod compat;
pub mod faux;
pub mod google;
pub mod oauth;
pub mod openai;
pub mod openai_responses;
pub mod registry;
pub mod retry;
mod sse;
pub mod subprocess;

#[cfg(test)]
mod conformance_tests;
#[cfg(test)]
mod test_support;

use carnot_core::{
    CacheTtl, Message, NativeWebConfig, ProviderWebCapabilities, RateLimitWindow, ReasoningEffort,
    Result, StopReason, ToolSpec, Usage,
};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Build an HTTP client using the OS certificate store, falling back to the
/// compiled-in Mozilla `WebPKI` root certificates when running inside minimal
/// containers (e.g., Alpine / Bun / distroless) that ship without system CA bundles.
pub fn build_http_client() -> reqwest::Client {
    build_http_client_for_url("https://")
}

fn url_origin(url: &reqwest::Url) -> Option<(String, String, Option<u16>)> {
    Some((
        url.scheme().to_ascii_lowercase(),
        url.host_str()?.to_ascii_lowercase(),
        url.port_or_known_default(),
    ))
}

/// Allows same-origin redirects (up to 10 hops) while refusing cross-origin redirects so custom
/// credentials (`x-api-key`, `x-goog-api-key`) and gateway-only headers (`x-session-affinity`)
/// can never be forwarded to a different origin via `307`/`308`.
fn same_origin_redirect_policy() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        let same_origin = attempt
            .previous()
            .first()
            .and_then(url_origin)
            .is_some_and(|orig| url_origin(attempt.url()).as_ref() == Some(&orig));
        if same_origin {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

/// URL-aware HTTP client builder: avoids OS root-store / macOS Keychain initialization on
/// plaintext `http://` endpoints (local proxies, Ollama, vLLM, tests), while preserving full
/// OS-store + `webpki-root-certs` fallback for all `https://` endpoints.
///
/// # Panics
///
/// Panics if constructing the fallback `reqwest::Client` with bundled `webpki-root-certs` fails.
pub fn build_http_client_for_url(base_url: &str) -> reqwest::Client {
    let base = || {
        reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .tcp_keepalive(std::time::Duration::from_secs(30))
            .redirect(same_origin_redirect_policy())
    };
    if base_url.trim_start().starts_with("http://")
        && let Ok(client) = base().tls_certs_only(Vec::new()).build()
    {
        return client;
    }
    carnot_core::http::build_client(base)
        .expect("reqwest client with bundled webpki roots should always build")
}

/// Outgoing provider request carrying exact cache-breakpoint metadata (`Arc<Message>` zero-copy).
#[derive(Debug, Clone)]
pub struct ProviderRequest {
    pub model: String,
    pub static_system_prompt: String,
    pub tools: Vec<ToolSpec>,
    pub prefix_hash: String,
    /// Stable session identifier used to isolate per-session provider cache keys (`prompt_cache_key`,
    /// `session_id_header`) so concurrent sessions with the same static prefix never collide.
    /// Forked sessions inherit the parent's cache key here to share its warm prompt cache.
    pub session_id: String,
    /// Unique per-session identity for provider-side diagnostics (e.g. Anthropic
    /// `previous_message_id`), distinct from `session_id` when a fork inherits a cache key.
    pub diagnosis_session_id: Option<String>,
    /// Per-turn routing scope for turn-bound sticky response headers (e.g. `x-codex-turn-state`).
    /// Shared across tool-call steps within ONE logical user turn, cleared at turn exit and on
    /// errors/failover, and `None` for ephemeral `/btw` / compaction / keep-warm calls.
    pub sticky_turn_id: Option<String>,
    pub messages: Vec<Arc<Message>>,
    pub checkpoint_index: Option<usize>,
    pub cache_ttl: CacheTtl,
    pub effort: ReasoningEffort,
    pub max_output_tokens: u32,
    /// When `true` (used by one-shot cache-warm compaction calls), reuse the warm prompt cache
    /// up to the previous turn's boundary without paying a `1.25x`/`2.0x` cache-write surcharge
    /// on the discarded tail + compaction prompt.
    pub skip_tail_cache_write: bool,
    /// When `true` (used by ephemeral `/btw` side questions), forbid both function tools and
    /// provider-native hosted tools (`tool_choice: none`) while preserving the cached tool prefix.
    pub disable_tool_use: bool,
    /// Optional provider-native server-side web search & fetch configuration.
    pub native_web: NativeWebConfig,
    /// Ephemeral per-turn tail notes attached AFTER all provider prompt-cache breakpoints so
    /// transient reminders NEVER invalidate or re-bill cached conversation prefixes.
    pub ephemeral_tail_notes: Vec<String>,
}

/// Incremental streaming event from any model provider.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
    /// Emitted when a complete `ToolUse` finishes streaming (carries `invalid_json` if malformed).
    ToolCallReady {
        id: String,
        name: String,
        input: serde_json::Value,
        invalid_json: Option<String>,
    },
    Done {
        message: Message,
        usage: Usage,
        stop_reason: StopReason,
        rate_limits: Vec<RateLimitWindow>,
    },
    Error {
        message: String,
        retryable: bool,
    },
    /// Mid-stream context-window overflow signaled over SSE (routed directly to emergency compaction).
    ContextOverflow(String),
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait Provider: Send + Sync + std::fmt::Debug {
    fn name(&self) -> &str;

    /// True if this provider natively supports `defer_loading: true` + server-side tool search.
    /// When false, `carnot-agent` enables the cache-invariant local `ToolSearch` + `CallDeferredTool` fallback.
    fn supports_native_tool_search(&self) -> bool {
        false
    }

    /// Drops any turn-scoped sticky routing state associated with `turn_id` once a logical turn
    /// finishes or fails over.
    fn clear_sticky_turn(&self, _turn_id: &str) {}

    /// Declares whether this provider + model natively supports server-side web search and/or fetch.
    fn web_capabilities(&self, _model: &str) -> ProviderWebCapabilities {
        ProviderWebCapabilities::default()
    }

    /// True when changing `ProviderRequest::effort` preserves the provider's prompt cache for
    /// `model` (false on Anthropic, where top-level `output_config.effort` and `thinking`
    /// parameters are rendered into the prompt and invalidate cached message blocks).
    fn effort_preserves_cache(&self, _model: &str) -> bool {
        false
    }

    /// True when `ProviderRequest::max_output_tokens` feeds a cached request parameter for
    /// `model` (Anthropic `thinking.budget_tokens` is clamped below `max_tokens`).
    fn max_output_affects_cache(&self, _model: &str) -> bool {
        false
    }

    /// True when signed thinking blocks are cryptographically bound to the exact preceding message
    /// prefix (Anthropic thinking models), so ephemeral notes cannot be dropped on later requests
    /// without returning HTTP 400.
    fn thinking_binds_prefix(&self, _model: &str) -> bool {
        false
    }

    /// True when this provider/model uses explicit request-side `cache_control` breakpoints
    /// (Anthropic Messages, or `OpenRouter` pass-through for Anthropic/Gemini models).
    fn uses_explicit_cache_breakpoints(&self, _model: &str) -> bool {
        false
    }

    /// Expected rolling prompt-cache lifetime in milliseconds for `model` under `ttl`.
    /// Used by `carnot-agent` to avoid cold-cache pruning while the provider's cache is still warm
    /// (e.g. `OpenAI` 24h extended retention in `Hybrid`/`Long` vs Anthropic 5m rolling tail in `Hybrid`).
    fn rolling_cache_ttl_ms(&self, _model: &str, ttl: CacheTtl) -> u64 {
        carnot_core::default_rolling_cache_ttl_ms(ttl)
    }

    /// Session-scoped variant of [`Self::rolling_cache_ttl_ms`] so failover wrappers can report
    /// the TTL of the provider that actually served `session_id`'s last stream.
    fn rolling_cache_ttl_ms_for_session(
        &self,
        _session_id: &str,
        model: &str,
        ttl: CacheTtl,
    ) -> u64 {
        self.rolling_cache_ttl_ms(model, ttl)
    }

    /// True when concurrent speculative background calls (such as compaction prefetch) are safe
    /// alongside the main turn stream. False for sequential cassette replayers/recorders where
    /// concurrent requests would interleave out of order.
    fn supports_concurrent_prefetch(&self) -> bool {
        true
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>>;

    /// True when `keep_warm` can issue a cache refresh for `request` without being rejected by
    /// the provider (e.g., false for requests with incompatible `thinking.type: "enabled"`,
    /// structured outputs, or forced `tool_choice`).
    fn can_keep_warm(&self, _request: &ProviderRequest) -> bool {
        false
    }

    /// Re-sends `request` so the provider restarts the lifetime of the cache entries it reads,
    /// without generating a reply. Returns the billed usage, or `None` when the provider or
    /// model has no such request. Provider-side state kept for `stream` is left untouched.
    fn keep_warm(
        &self,
        _request: &ProviderRequest,
        _cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<Option<Usage>>> {
        Box::pin(async { Ok(None) })
    }
}

/// Sends a JSON POST request applying static `query_params`, provider headers, live auth
/// (including proactive OAuth refresh), and a single reactive retry on HTTP `401 Unauthorized`
/// when credentials are refreshable.
pub(crate) async fn send_authorized_json_post(
    client: &reqwest::Client,
    spec: &crate::catalog::ResolvedProviderSpec,
    raw_url: &str,
    extra_headers: &[(String, String)],
    body: &serde_json::Value,
    timeout: std::time::Duration,
) -> Result<reqwest::Response> {
    let url = spec.build_url(raw_url);
    let mut rejected_token: Option<String> = None;
    for attempt in 0..2 {
        let mut rb = client.post(&url).header("content-type", "application/json");
        let used_token;
        (rb, used_token) = spec
            .auth
            .apply_to_request_async(rb, rejected_token.as_deref())
            .await?;
        for (k, v) in &spec.headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        for (k, v) in extra_headers {
            rb = rb.header(k.as_str(), v.as_str());
        }

        let resp = tokio::time::timeout(timeout, rb.json(body).send())
            .await
            .map_err(|_| carnot_core::CarnotError::Provider {
                provider: spec.provider_id.clone(),
                message: format!("HTTP response headers timeout ({}s)", timeout.as_secs()),
                retryable: true,
                retry_after_ms: None,
            })?
            .map_err(|e| carnot_core::CarnotError::Provider {
                provider: spec.provider_id.clone(),
                message: e.without_url().to_string(),
                retryable: true,
                retry_after_ms: None,
            })?;

        if attempt == 0
            && resp.status() == reqwest::StatusCode::UNAUTHORIZED
            && spec.auth.supports_refresh()
        {
            tracing::debug!(
                provider = %spec.provider_id,
                "received HTTP 401; forcing single-flight OAuth token refresh and retrying once"
            );
            rejected_token = used_token;
            continue;
        }
        return Ok(resp);
    }
    unreachable!("loop always returns on attempt 1")
}

#[cfg(test)]
mod redirect_tests {
    use super::*;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    #[tokio::test]
    async fn cross_origin_redirect_is_stopped_without_forwarding_custom_headers() {
        let target_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind target");
        let target_addr = target_listener.local_addr().expect("addr");
        let target_hit = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hit_flag = Arc::clone(&target_hit);
        let target_srv = tokio::spawn(async move {
            if let Ok(Ok((mut sock, _))) = tokio::time::timeout(
                std::time::Duration::from_millis(200),
                target_listener.accept(),
            )
            .await
            {
                hit_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                    .await;
            }
        });

        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind gw");
        let gw_addr = gw_listener.local_addr().expect("addr");
        let gw_srv = tokio::spawn(async move {
            let (mut sock, _) = gw_listener.accept().await.expect("accept");
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            let resp = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{target_addr}/v1/messages\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let client = build_http_client_for_url(&format!("http://{gw_addr}"));
        let resp = client
            .post(format!("http://{gw_addr}/v1/messages"))
            .header("x-session-affinity", "carnot-secret-affinity")
            .body("{}")
            .send()
            .await
            .expect("send");

        assert_eq!(resp.status(), reqwest::StatusCode::TEMPORARY_REDIRECT);
        gw_srv.await.expect("gw");
        target_srv.await.expect("target");
        assert!(
            !target_hit.load(std::sync::atomic::Ordering::SeqCst),
            "cross-origin 307 redirect must never forward custom headers to another origin"
        );
    }
}
