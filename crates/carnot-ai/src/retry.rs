use crate::{BoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{CarnotError, Result};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const MAX_TRACKED_SESSIONS: usize = 256;

/// Exponential backoff retry + ordered provider failover wrapper.
#[derive(Debug)]
pub struct ResilientProvider {
    providers: Vec<Arc<dyn Provider>>,
    max_attempts_per_provider: u32,
    base_backoff_ms: u64,
    /// Bounded LRU ring of `(session_id, provider_idx)` for the most recent successful `stream`
    /// per session, so parent/subagent failovers stay isolated and evicting the oldest session
    /// never clears active routes.
    last_active_by_session: Mutex<VecDeque<(String, usize)>>,
}

impl ResilientProvider {
    pub fn new(providers: Vec<Arc<dyn Provider>>) -> Self {
        Self {
            providers,
            max_attempts_per_provider: 5,
            base_backoff_ms: 1_500,
            last_active_by_session: Mutex::new(VecDeque::new()),
        }
    }

    fn provider_for_session(&self, session_id: &str) -> Option<&Arc<dyn Provider>> {
        let idx = self
            .last_active_by_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .rev()
            .find(|(s, _)| s == session_id)
            .map_or(0, |(_, idx)| *idx);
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
        self.providers.first().map_or(
            match ttl {
                carnot_core::CacheTtl::Long => 3_610_000,
                carnot_core::CacheTtl::Short | carnot_core::CacheTtl::Hybrid => 310_000,
            },
            |p| p.rolling_cache_ttl_ms(model, ttl),
        )
    }

    fn rolling_cache_ttl_ms_for_session(
        &self,
        session_id: &str,
        model: &str,
        ttl: carnot_core::CacheTtl,
    ) -> u64 {
        self.provider_for_session(session_id).map_or(
            match ttl {
                carnot_core::CacheTtl::Long => 3_610_000,
                carnot_core::CacheTtl::Short | carnot_core::CacheTtl::Hybrid => 310_000,
            },
            |p| p.rolling_cache_ttl_ms(model, ttl),
        )
    }

    fn can_keep_warm(&self, request: &ProviderRequest) -> bool {
        self.provider_for_session(&request.session_id)
            .is_some_and(|p| p.can_keep_warm(request))
    }

    /// One attempt on the provider that served this session's last stream (after failover, that
    /// is the provider holding the warm cache entry for `request.session_id`).
    fn keep_warm(
        &self,
        request: &ProviderRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<Option<carnot_core::Usage>>> {
        match self.provider_for_session(&request.session_id) {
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
            for (idx, provider) in self.providers.iter().enumerate() {
                for attempt in 0..self.max_attempts_per_provider {
                    if cancel.is_cancelled() {
                        return Err(CarnotError::Cancelled);
                    }
                    match provider.stream(request.clone(), cancel.clone()).await {
                        Ok(rx) => {
                            self.record_session_provider(&request.session_id, idx);
                            return Ok(rx);
                        }
                        Err(CarnotError::Provider {
                            retryable: true,
                            retry_after_ms,
                            provider: prov,
                            message,
                        }) => {
                            let is_last_attempt = attempt + 1 >= self.max_attempts_per_provider;
                            // Fail fast if server explicitly demands a wait longer than our cap
                            // (e.g. 1-hour quota block) instead of burning 5x60s retries.
                            let exceeds_cap =
                                retry_after_ms.is_some_and(|ms| ms > MAX_RETRY_DELAY_MS);
                            last_err = Some(CarnotError::Provider {
                                provider: prov.clone(),
                                message: message.clone(),
                                retryable: true,
                                retry_after_ms,
                            });
                            if is_last_attempt || exceeds_cap {
                                tracing::warn!(
                                    provider = %prov,
                                    attempt,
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
