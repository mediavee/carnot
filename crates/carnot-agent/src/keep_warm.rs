//! Cache clock: while the session waits on a long tool wave, its workers or its next prompt,
//! re-send its last request with no output so the provider restarts the lifetime of the
//! short-TTL cache entries the next turn will read.

use crate::{Agent, EventLog, add_cost_micros};
use carnot_ai::{Provider, ProviderRequest};
use carnot_core::{AgentEvent, SessionMetrics};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

/// A smaller cached prefix is cheaper to rewrite than to keep refreshing.
const MIN_WARM_PREFIX_TOKENS: u64 = 2_048;
/// Entries on a longer TTL outlive any wait worth refreshing.
const MAX_REFRESHED_TTL_MS: u64 = 600_000;
/// Margin before expiry: the lifetime restarts when the provider starts the request.
const EXPIRY_MARGIN_MS: u64 = 45_000;
const MAX_PINGS: usize = 8;

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// When to refresh, how often, and how many times at most.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeepWarmSchedule {
    pub(crate) first_delay: Duration,
    pub(crate) interval: Duration,
    pub(crate) max_pings: usize,
}

/// Plans the refreshes of a cache entry last read or written at `request_start_ms`, or `None`
/// when it is too small, too long-lived or already expired.
///
/// A refresh costs one cache read of the prefix and a lapse one cache write of it, so a wait
/// is worth at most `write_read_ratio` reads; half of that keeps the clock clearly profitable.
pub(crate) fn keep_warm_schedule(
    cached_prefix_tokens: u64,
    rolling_ttl_ms: u64,
    request_start_ms: u64,
    now_ms: u64,
    interval_override_ms: Option<u64>,
    write_read_ratio: f64,
) -> Option<KeepWarmSchedule> {
    if cached_prefix_tokens < MIN_WARM_PREFIX_TOKENS || rolling_ttl_ms > MAX_REFRESHED_TTL_MS {
        return None;
    }
    let interval_ms =
        interval_override_ms.unwrap_or_else(|| rolling_ttl_ms.saturating_sub(EXPIRY_MARGIN_MS));
    let elapsed_ms = now_ms.saturating_sub(request_start_ms);
    if interval_ms == 0 || elapsed_ms >= rolling_ttl_ms {
        return None;
    }
    let max_pings = if write_read_ratio.is_finite() {
        ((write_read_ratio / 2.0).floor().max(0.0) as usize).clamp(1, MAX_PINGS)
    } else {
        1
    };
    Some(KeepWarmSchedule {
        first_delay: Duration::from_millis(interval_ms.saturating_sub(elapsed_ms)),
        interval: Duration::from_millis(interval_ms),
        max_pings,
    })
}

/// Keeps the cache clock running until dropped.
#[derive(Debug)]
pub struct KeepWarmGuard {
    cancel: CancellationToken,
    stopped: CancellationToken,
    _task: tokio::task::JoinHandle<()>,
}

impl KeepWarmGuard {
    /// True while the background keep-warm loop is still alive and able to refresh the cache.
    pub fn is_active(&self) -> bool {
        !self.stopped.is_cancelled()
    }

    /// Completes as soon as the background keep-warm loop exits (e.g. on provider error,
    /// zero-cache-read response, ping cap reached, or cancellation).
    pub async fn wait_stopped(&self) {
        self.stopped.cancelled().await;
    }

    /// Cancels the keep-warm loop and waits for any in-flight ping to finish recording its cost
    /// before returning.
    pub async fn stop(self) {
        self.cancel.cancel();
        self.stopped.cancelled().await;
    }
}

impl Drop for KeepWarmGuard {
    fn drop(&mut self) {
        // Cancel cooperatively (without `abort()`) so an already-received HTTP 200 keep-warm
        // response still finishes its microsecond cost accounting into `metrics`.
        self.cancel.cancel();
    }
}

struct StoppedOnDrop(CancellationToken);

impl Drop for StoppedOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct KeepWarmTask {
    provider: Arc<dyn Provider>,
    request: ProviderRequest,
    schedule: KeepWarmSchedule,
    /// No refresh starts after this.
    deadline: Option<Instant>,
    cost_limit_usd: Option<f64>,
    metrics: Arc<Mutex<SessionMetrics>>,
    total_cost_micros: Arc<AtomicU64>,
    last_refresh_ms: Arc<AtomicU64>,
    events: Arc<EventLog>,
    cancel: CancellationToken,
    stopped: CancellationToken,
}

impl KeepWarmTask {
    async fn run(self) {
        let _signal_stopped = StoppedOnDrop(self.stopped);
        let mut delay = self.schedule.first_delay;
        for _ in 0..self.schedule.max_pings {
            tokio::select! {
                biased;
                () = self.cancel.cancelled() => return,
                () = tokio::time::sleep(delay) => {}
            }
            let spent = self.total_cost_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
            if self.cost_limit_usd.is_some_and(|limit| spent >= limit)
                || self.deadline.is_some_and(|end| Instant::now() > end)
            {
                return;
            }
            let started_ms = now_unix_ms();
            let usage = match self
                .provider
                .keep_warm(&self.request, self.cancel.clone())
                .await
            {
                Ok(Some(usage)) => usage,
                Ok(None) => return,
                Err(err) => {
                    tracing::debug!(target: "carnot::cache", error = %err, "keep_warm_stopped");
                    return;
                }
            };
            // Always record usage once the provider billed a response, even if cancellation
            // raced right after the HTTP exchange finished.
            let refreshed_cache = usage.cache_read_tokens > 0
                || usage.cache_write_5m_tokens > 0
                || usage.cache_write_1h_tokens > 0;
            if refreshed_cache {
                self.last_refresh_ms
                    .fetch_max(started_ms, Ordering::Relaxed);
            }
            let turn = {
                let mut m = self.metrics.lock().await;
                m.keep_warm_pings += 1;
                m.keep_warm_cost_usd += usage.cost_usd;
                m.total_usage.add_assign(&usage);
                m.turns
            };
            add_cost_micros(&self.total_cost_micros, usage.cost_usd);
            tracing::info!(
                target: "carnot::cache",
                cache_read = usage.cache_read_tokens,
                cache_write = usage.cache_write_5m_tokens + usage.cache_write_1h_tokens,
                cost_usd = usage.cost_usd,
                "keep_warm_ping"
            );
            self.events.push(AgentEvent::UsageRecorded {
                turn,
                usage,
                rate_limits: Vec::new(),
            });
            if !refreshed_cache || self.cancel.is_cancelled() {
                return;
            }
            delay = self.schedule.interval;
        }
    }
}

impl Agent {
    /// Starts the cache clock for a wait that sends no request, when one is worth running: the
    /// option is on, the provider caches at explicit breakpoints and accepts keep-warm for this
    /// request, and the last request left a warm prefix on a short rolling TTL. Returns `None`
    /// otherwise.
    ///
    /// Each refresh re-sends the last request as it was sent, so the session's messages are
    /// never touched; its small cost is added to the session metrics. Dropping the guard
    /// stops the clock.
    pub async fn spawn_keep_warm_guard(&self) -> Option<KeepWarmGuard> {
        self.spawn_guard(None).await
    }

    /// Keeps the cache of a settled session warm until its next run, for at most
    /// `keep_warm_idle_max_secs`. Unlike a tool wave, that run may never come, so the option
    /// bounds what the wait can cost. The host calls this where no run can start meanwhile.
    pub async fn start_idle_keep_warm(&self) {
        let max_wait = Duration::from_secs(self.config.keep_warm_idle_max_secs);
        if max_wait.is_zero() {
            return;
        }
        // Held while the clock is built: a change of model, effort or cache lifetime either
        // comes first and is seen here, or finds the clock to cancel.
        let mut idle_clock = self.idle_clock.lock().await;
        // A run takes the clock; still there, none ran and the wait it bounds goes on.
        if idle_clock.is_none() {
            *idle_clock = self.spawn_guard(Some(max_wait)).await;
        }
    }

    /// Stops the refreshes of a prefix the next request will not read. The clock stays for the
    /// next run to wait on, so a refresh already answered is still billed before it.
    pub(crate) async fn cancel_idle_clock(&self) {
        if let Some(clock) = self.idle_clock.lock().await.as_ref() {
            clock.cancel.cancel();
        }
    }

    async fn spawn_guard(&self, max_wait: Option<Duration>) -> Option<KeepWarmGuard> {
        let (cfg, provider) = self.effective_config_and_provider().await;
        if !cfg.keep_warm_cache {
            return None;
        }
        let (request, schedule) = {
            let guard = self.last_prefix_state.lock().await;
            let fp = guard
                .as_ref()
                .filter(|fp| fp.provider == provider.name() && fp.model == cfg.model)?;
            let request = fp.keep_warm_request.clone()?;
            // An effort or cache lifetime changed since: the next request reads another entry.
            let changed = request.effort != cfg.effort || request.cache_ttl != cfg.cache_ttl;
            if (max_wait.is_some() && changed) || !provider.can_keep_warm(&request) {
                return None;
            }
            let schedule = keep_warm_schedule(
                fp.cached_prefix_tokens,
                fp.rolling_ttl_ms,
                fp.request_start_ms
                    .max(self.keep_warm_last_ms.load(Ordering::Relaxed)),
                now_unix_ms(),
                cfg.keep_warm_interval_override_ms,
                crate::compact_tool::write_read_ratio(&cfg.model, cfg.cache_ttl),
            )?;
            (request, schedule)
        };
        let cancel = self.cancel_current.lock().await.child_token();
        let stopped = CancellationToken::new();
        let task = KeepWarmTask {
            provider,
            request,
            schedule,
            deadline: max_wait.and_then(|wait| Instant::now().checked_add(wait)),
            cost_limit_usd: self.cost_limit_usd(),
            metrics: Arc::clone(&self.metrics),
            total_cost_micros: Arc::clone(&self.total_cost_micros),
            last_refresh_ms: Arc::clone(&self.keep_warm_last_ms),
            events: Arc::clone(&self.events),
            cancel: cancel.clone(),
            stopped: stopped.clone(),
        };
        Some(KeepWarmGuard {
            cancel,
            stopped,
            _task: tokio::spawn(task.run()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_waits_until_shortly_before_expiry_and_caps_pings_by_price_ratio() {
        // 310 s rolling TTL, 20 s already spent since the request started.
        let s = keep_warm_schedule(50_000, 310_000, 1_000_000, 1_020_000, None, 50.0)
            .expect("warm short-TTL prefix");
        assert_eq!(s.interval, Duration::from_secs(265));
        assert_eq!(s.first_delay, Duration::from_secs(245));
        assert_eq!(s.max_pings, 8, "50x ratio is capped at 8 refreshes");

        let ping_cap = |ratio: f64| {
            keep_warm_schedule(50_000, 310_000, 0, 0, None, ratio)
                .expect("schedule")
                .max_pings
        };
        assert_eq!(ping_cap(25.0), 8);
        assert_eq!(ping_cap(12.5), 6);
        assert_eq!(ping_cap(10.0), 5);
        assert_eq!(ping_cap(1.0), 1, "never fewer than one refresh");
        assert_eq!(ping_cap(f64::INFINITY), 1);
    }

    #[test]
    fn schedule_skips_small_long_lived_or_expired_prefixes() {
        assert_eq!(
            keep_warm_schedule(2_047, 310_000, 0, 0, None, 50.0),
            None,
            "prefix under 2,048 tokens"
        );
        assert_eq!(
            keep_warm_schedule(50_000, 3_610_000, 0, 0, None, 50.0),
            None,
            "1 h entries need no refresh"
        );
        assert_eq!(
            keep_warm_schedule(50_000, 310_000, 0, 310_000, None, 50.0),
            None,
            "entry already expired"
        );
        // A late start pings at once instead of sleeping past the expiry.
        let late = keep_warm_schedule(50_000, 310_000, 0, 300_000, None, 50.0).expect("late");
        assert_eq!(late.first_delay, Duration::ZERO);
        // The override replaces the derived interval.
        let fast = keep_warm_schedule(50_000, 310_000, 0, 10, Some(60), 50.0).expect("fast");
        assert_eq!(fast.interval, Duration::from_millis(60));
        assert_eq!(fast.first_delay, Duration::from_millis(50));
    }
}
