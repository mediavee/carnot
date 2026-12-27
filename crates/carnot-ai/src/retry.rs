use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{CarnotError, Result};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const MAX_TRACKED_SESSIONS: usize = 256;
const DEFAULT_MAX_TOTAL_ATTEMPTS: u32 = 8;

/// Exponential backoff retry + ordered provider failover wrapper.
#[derive(Debug)]
pub struct ResilientProvider {
    providers: Vec<Arc<dyn Provider>>,
    max_attempts_per_provider: u32,
    max_total_attempts: u32,
    base_backoff_ms: u64,
    /// Bounded LRU ring of `(routing_session_id, provider_idx)` for the most recent successful
    /// `stream` per session, keyed by `diagnosis_session_id` (falling back to `session_id`) so
    /// parents and forked subagents that share a `cache_key_id` keep isolated failover routes.
    last_active_by_session: Mutex<VecDeque<(String, usize)>>,
}

impl ResilientProvider {
    pub fn new(providers: Vec<Arc<dyn Provider>>) -> Self {
        Self {
            providers,
            max_attempts_per_provider: 5,
            max_total_attempts: DEFAULT_MAX_TOTAL_ATTEMPTS,
            base_backoff_ms: 1_500,
            last_active_by_session: Mutex::new(VecDeque::new()),
        }
    }

    fn routing_key(request: &ProviderRequest) -> &str {
        request
            .diagnosis_session_id
            .as_deref()
            .unwrap_or(&request.session_id)
    }

    fn provider_for_session(&self, session_id: &str) -> Option<&Arc<dyn Provider>> {
        let idx = {
            let mut g = self
                .last_active_by_session
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = g.iter().rposition(|(s, _)| s == session_id) {
                let idx = g[pos].1;
                if pos + 1 < g.len()
                    && let Some(entry) = g.remove(pos)
                {
                    g.push_back(entry);
                }
                idx
            } else {
                0
            }
        };
        self.providers.get(idx).or_else(|| self.providers.first())
    }

    fn record_session_provider(&self, session_id: &str, idx: usize) {
        let mut g = self
            .last_active_by_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = g.iter().position(|(s, _)| s == session_id) {
            g.remove(pos);
        }
        g.push_back((session_id.to_string(), idx));
        while g.len() > MAX_TRACKED_SESSIONS {
            g.pop_front();
        }
    }

    #[must_use]
    pub fn with_retries(mut self, attempts: u32, base_backoff_ms: u64) -> Self {
        self.max_attempts_per_provider = attempts.max(1);
        self.base_backoff_ms = base_backoff_ms;
        self
    }

    #[must_use]
    pub fn with_max_total_attempts(mut self, total: u32) -> Self {
        self.max_total_attempts = total.max(1);
        self
    }
}

impl Provider for ResilientProvider {
    fn name(&self) -> &str {
        self.providers.first().map_or("resilient", |p| p.name())
    }

    fn supports_native_tool_search(&self) -> bool {
        self.providers
            .first()
            .is_some_and(|p| p.supports_native_tool_search())
    }

    fn web_capabilities(&self, model: &str) -> carnot_core::ProviderWebCapabilities {
        self.providers
            .first()
            .map(|p| p.web_capabilities(model))
            .unwrap_or_default()
    }

    fn effort_preserves_cache(&self, model: &str) -> bool {
        self.providers
            .first()
            .is_some_and(|p| p.effort_preserves_cache(model))
    }

    fn max_output_affects_cache(&self, model: &str) -> bool {
        self.providers
            .first()
            .is_some_and(|p| p.max_output_affects_cache(model))
    }

    fn thinking_binds_prefix(&self, model: &str) -> bool {
        self.providers
            .first()
            .is_some_and(|p| p.thinking_binds_prefix(model))
    }

    fn uses_explicit_cache_breakpoints(&self, model: &str) -> bool {
        self.providers
            .first()
            .is_some_and(|p| p.uses_explicit_cache_breakpoints(model))
    }

    fn rolling_cache_ttl_ms(&self, model: &str, ttl: carnot_core::CacheTtl) -> u64 {
        self.providers.first().map_or_else(
            || carnot_core::default_rolling_cache_ttl_ms(ttl),
            |p| p.rolling_cache_ttl_ms(model, ttl),
        )
    }

    fn rolling_cache_ttl_ms_for_session(
        &self,
        session_id: &str,
        model: &str,
        ttl: carnot_core::CacheTtl,
    ) -> u64 {
        self.provider_for_session(session_id).map_or_else(
            || carnot_core::default_rolling_cache_ttl_ms(ttl),
            |p| p.rolling_cache_ttl_ms(model, ttl),
        )
    }

    fn can_keep_warm(&self, request: &ProviderRequest) -> bool {
        self.provider_for_session(Self::routing_key(request))
            .is_some_and(|p| p.can_keep_warm(request))
    }

    fn supports_concurrent_prefetch(&self) -> bool {
        self.providers
            .iter()
            .all(|p| p.supports_concurrent_prefetch())
    }

    fn clear_sticky_turn(&self, turn_id: &str) {
        for p in &self.providers {
            p.clear_sticky_turn(turn_id);
        }
    }

    /// One attempt on the provider that served this session's last stream (after failover, that
    /// is the provider holding the warm cache entry for this session).
    fn keep_warm(
        &self,
        request: &ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<Option<carnot_core::Usage>>> {
        match self.provider_for_session(Self::routing_key(request)) {
            Some(p) => p.keep_warm(request, cancel),
            None => Box::pin(async { Ok(None) }),
        }
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            const MAX_RETRY_DELAY_MS: u64 = 60_000;
            let mut last_err: Option<CarnotError> = None;
            let mut min_retry_after_ms: Option<u64> = None;
            let mut total_attempts: u32 = 0;
            'providers: for (idx, provider) in self.providers.iter().enumerate() {
                for attempt in 0..self.max_attempts_per_provider {
                    if cancel.is_cancelled() {
                        return Err(CarnotError::Cancelled);
                    }
                    if total_attempts >= self.max_total_attempts {
                        break 'providers;
                    }
                    total_attempts += 1;
                    match provider.stream(request.clone(), cancel.clone()).await {
                        Ok(rx) => {
                            self.record_session_provider(Self::routing_key(&request), idx);
                            return Ok(rx);
                        }
                        Err(CarnotError::Provider {
                            retryable: true,
                            retry_after_ms,
                            provider: prov,
                            message,
                        }) => {
                            let is_last_attempt = attempt + 1 >= self.max_attempts_per_provider
                                || total_attempts >= self.max_total_attempts;
                            // Fail fast if server explicitly demands a wait longer than our cap
                            // (e.g. 1-hour quota block) instead of burning 5x60s retries.
                            let exceeds_cap =
                                retry_after_ms.is_some_and(|ms| ms > MAX_RETRY_DELAY_MS);
                            // Only record terminal per-provider retry delays; earlier transient
                            // backoffs (e.g. 1s) have already elapsed and must not shadow a later
                            // quota-reset delay (e.g. 120s).
                            if (is_last_attempt || exceeds_cap)
                                && let Some(ms) = retry_after_ms.filter(|&v| v > 0)
                            {
                                min_retry_after_ms =
                                    Some(min_retry_after_ms.map_or(ms, |cur| cur.min(ms)));
                            }
                            last_err = Some(CarnotError::Provider {
                                provider: prov.clone(),
                                message: message.clone(),
                                retryable: true,
                                retry_after_ms: min_retry_after_ms.or(retry_after_ms),
                            });
                            if is_last_attempt || exceeds_cap {
                                tracing::warn!(
                                    provider = %prov,
                                    attempt,
                                    total_attempts,
                                    ?retry_after_ms,
                                    %message,
                                    "transient provider error exhausted retry budget or exceeded max delay; failing over"
                                );
                                break;
                            }
                            let shift = 1u64.checked_shl(attempt.min(10)).unwrap_or(1024);
                            let base_delay = retry_after_ms
                                .unwrap_or_else(|| self.base_backoff_ms.saturating_mul(shift))
                                .min(MAX_RETRY_DELAY_MS);
                            // Proportional +-20% jitter desynchronizes 429 retry storms cleanly
                            let nanos = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map_or(0, |d| u64::from(d.subsec_nanos()));
                            let jitter_band = (base_delay / 5).max(1);
                            let jitter_offset = (nanos
                                ^ u64::from(attempt).wrapping_mul(0x9e37_79b9))
                                % (jitter_band * 2);
                            let delay = base_delay
                                .saturating_sub(jitter_band)
                                .saturating_add(jitter_offset)
                                .clamp(100, MAX_RETRY_DELAY_MS);
                            tracing::warn!(
                                provider = %prov,
                                attempt,
                                total_attempts,
                                delay_ms = delay,
                                %message,
                                "transient provider error; retrying"
                            );
                            tokio::select! {
                                () = cancel.cancelled() => return Err(CarnotError::Cancelled),
                                () = tokio::time::sleep(Duration::from_millis(delay)) => {}
                            }
                        }
                        Err(other) => return Err(other),
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| CarnotError::Provider {
                provider: "resilient".into(),
                message: "no providers configured".into(),
                retryable: false,
                retry_after_ms: None,
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_core::{CacheTtl, NativeWebConfig, ReasoningEffort, Usage};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct StubProvider {
        label: &'static str,
        ttl_ms: u64,
        fail_stream: AtomicBool,
        keep_warm_hits: AtomicUsize,
    }

    impl StubProvider {
        fn new(label: &'static str, ttl_ms: u64, fail_stream: bool) -> Arc<Self> {
            Arc::new(Self {
                label,
                ttl_ms,
                fail_stream: AtomicBool::new(fail_stream),
                keep_warm_hits: AtomicUsize::new(0),
            })
        }
    }

    impl Provider for StubProvider {
        fn name(&self) -> &str {
            self.label
        }

        fn rolling_cache_ttl_ms(&self, _model: &str, _ttl: CacheTtl) -> u64 {
            self.ttl_ms
        }

        fn can_keep_warm(&self, _request: &ProviderRequest) -> bool {
            true
        }

        fn keep_warm(
            &self,
            _request: &ProviderRequest,
            _cancel: CancellationToken,
        ) -> BoxFuture<'_, Result<Option<Usage>>> {
            self.keep_warm_hits.fetch_add(1, Ordering::Relaxed);
            Box::pin(async { Ok(Some(Usage::default())) })
        }

        fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
            let fail = self.fail_stream.load(Ordering::Relaxed);
            let label = self.label;
            Box::pin(async move {
                if fail {
                    return Err(CarnotError::Provider {
                        provider: label.into(),
                        message: "overloaded".into(),
                        retryable: true,
                        retry_after_ms: Some(120_000),
                    });
                }
                let (_tx, rx) = mpsc::channel(1);
                Ok(rx)
            })
        }
    }

    fn req(cache_key: &str, diag_id: Option<&str>) -> ProviderRequest {
        ProviderRequest {
            model: "test-model".into(),
            static_system_prompt: String::new(),
            tools: Vec::new(),
            prefix_hash: String::new(),
            session_id: cache_key.into(),
            diagnosis_session_id: diag_id.map(str::to_string),
            sticky_turn_id: None,
            messages: Vec::new(),
            checkpoint_index: None,
            cache_ttl: CacheTtl::Hybrid,
            effort: ReasoningEffort::Medium,
            max_output_tokens: 1024,
            skip_tail_cache_write: false,
            disable_tool_use: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn failover_routes_isolate_forks_and_refresh_lru_on_keep_warm() {
        let primary = StubProvider::new("primary", 86_400_000, true);
        let fallback = StubProvider::new("fallback", 310_000, false);
        let resilient = ResilientProvider::new(vec![
            Arc::clone(&primary) as Arc<dyn Provider>,
            Arc::clone(&fallback) as Arc<dyn Provider>,
        ])
        .with_retries(1, 1);

        // Parent fails over to fallback.
        let parent_req = req("shared-cache-key", Some("parent-sess"));
        resilient
            .stream(parent_req.clone(), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            resilient.rolling_cache_ttl_ms_for_session("parent-sess", "m", CacheTtl::Hybrid),
            310_000
        );

        // Primary recovers; forked subagent shares `session_id` ("shared-cache-key") but has its
        // own `diagnosis_session_id` ("fork-sess") and streams on primary.
        primary.fail_stream.store(false, Ordering::Relaxed);
        let fork_req = req("shared-cache-key", Some("fork-sess"));
        resilient
            .stream(fork_req.clone(), CancellationToken::new())
            .await
            .unwrap();

        // Parent keeps its fallback route and TTL despite sharing `session_id` with the fork.
        assert_eq!(
            resilient.rolling_cache_ttl_ms_for_session("parent-sess", "m", CacheTtl::Hybrid),
            310_000
        );
        assert_eq!(
            resilient.rolling_cache_ttl_ms_for_session("fork-sess", "m", CacheTtl::Hybrid),
            86_400_000
        );

        // Fill 200 new sessions, then keep-warm parent (refreshing LRU), then fill 100 more (>256).
        for i in 0..200 {
            let sid = format!("other-{i}");
            resilient
                .stream(req(&sid, Some(&sid)), CancellationToken::new())
                .await
                .unwrap();
        }
        resilient
            .keep_warm(&parent_req, CancellationToken::new())
            .await
            .unwrap();
        for i in 200..300 {
            let sid = format!("other-{i}");
            resilient
                .stream(req(&sid, Some(&sid)), CancellationToken::new())
                .await
                .unwrap();
        }

        // Parent's route survived eviction because keep_warm refreshed its LRU position.
        resilient
            .keep_warm(&parent_req, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(fallback.keep_warm_hits.load(Ordering::Relaxed), 2);
        assert_eq!(primary.keep_warm_hits.load(Ordering::Relaxed), 0);
    }

    #[derive(Debug)]
    struct QuotaStub {
        label: &'static str,
        retry_after_ms: Option<u64>,
        calls: AtomicUsize,
    }

    impl QuotaStub {
        fn new(label: &'static str, retry_after_ms: Option<u64>) -> Arc<Self> {
            Arc::new(Self {
                label,
                retry_after_ms,
                calls: AtomicUsize::new(0),
            })
        }
    }

    impl Provider for QuotaStub {
        fn name(&self) -> &str {
            self.label
        }

        fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let label = self.label.to_string();
            let retry_after_ms = self.retry_after_ms;
            Box::pin(async move {
                Err(CarnotError::Provider {
                    provider: label,
                    message: "HTTP 429: quota exhausted".into(),
                    retryable: true,
                    retry_after_ms,
                })
            })
        }
    }

    #[derive(Debug)]
    struct EscalatingStub {
        calls: AtomicUsize,
    }

    impl Provider for EscalatingStub {
        fn name(&self) -> &'static str {
            "escalating"
        }
        fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
            let n = self.calls.fetch_add(1, Ordering::Relaxed);
            let retry_after_ms = if n == 0 { Some(1) } else { Some(120_000) };
            Box::pin(async move {
                Err(CarnotError::Provider {
                    provider: "escalating".into(),
                    message: "HTTP 429".into(),
                    retryable: true,
                    retry_after_ms,
                })
            })
        }
    }

    #[tokio::test]
    async fn global_retry_cap_bounds_failover_and_preserves_minimum_retry_after() {
        let p1 = QuotaStub::new("p1", None);
        let p2 = QuotaStub::new("p2", None);
        let p3 = QuotaStub::new("p3", None);
        let resilient = ResilientProvider::new(vec![
            Arc::clone(&p1) as Arc<dyn Provider>,
            Arc::clone(&p2) as Arc<dyn Provider>,
            Arc::clone(&p3) as Arc<dyn Provider>,
        ])
        .with_retries(5, 1)
        .with_max_total_attempts(8);

        let err = resilient
            .stream(req("s1", None), CancellationToken::new())
            .await
            .expect_err("all providers fail");
        assert!(
            matches!(
                err,
                CarnotError::Provider {
                    retryable: true,
                    ..
                }
            ),
            "expected retryable provider error, got {err:?}"
        );
        let total = p1.calls.load(Ordering::Relaxed)
            + p2.calls.load(Ordering::Relaxed)
            + p3.calls.load(Ordering::Relaxed);
        assert_eq!(
            total, 8,
            "global retry cap must halt failover at 8 attempts"
        );

        let q1 = QuotaStub::new("q1", Some(300_000));
        let q2 = QuotaStub::new("q2", Some(120_000));
        let q3 = QuotaStub::new("q3", Some(600_000));
        let resilient_q = ResilientProvider::new(vec![
            Arc::clone(&q1) as Arc<dyn Provider>,
            Arc::clone(&q2) as Arc<dyn Provider>,
            Arc::clone(&q3) as Arc<dyn Provider>,
        ])
        .with_retries(5, 1);
        let qerr = resilient_q
            .stream(req("s2", None), CancellationToken::new())
            .await
            .expect_err("all quota-blocked");
        assert!(
            matches!(
                qerr,
                CarnotError::Provider {
                    retryable: true,
                    retry_after_ms: Some(120_000),
                    ..
                }
            ),
            "must report minimum retry_after_ms across providers, got {qerr:?}"
        );
        assert_eq!(q1.calls.load(Ordering::Relaxed), 1, "q1 fails fast >60s");
        assert_eq!(q2.calls.load(Ordering::Relaxed), 1, "q2 fails fast >60s");
        assert_eq!(q3.calls.load(Ordering::Relaxed), 1, "q3 fails fast >60s");

        // A short transient delay (1ms) consumed on attempt 0 must not mask a later 120s quota
        // reset returned by the same provider on attempt 1.
        let esc = Arc::new(EscalatingStub {
            calls: AtomicUsize::new(0),
        });
        let esc_resilient =
            ResilientProvider::new(vec![esc as Arc<dyn Provider>]).with_retries(3, 1);
        let esc_err = esc_resilient
            .stream(req("s3", None), CancellationToken::new())
            .await
            .expect_err("escalates to quota block");
        assert!(
            matches!(
                esc_err,
                CarnotError::Provider {
                    retry_after_ms: Some(120_000),
                    ..
                }
            ),
            "later 120s quota delay must not be shadowed by earlier 1ms retry, got {esc_err:?}"
        );
    }
}
