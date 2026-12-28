//! Late-threshold background pre-compaction.
//!
//! Starts a single cache-warm semantic handoff call shortly before `effective_proactive_trigger`
//! so that when compaction actually fires (`Soft`, `Manual` without custom focus, or
//! `EmergencyOverflow`), the handoff swaps in immediately without stalling the active turn.
//!
//! Invariants:
//! - At most one background attempt runs per history generation (failed attempts trip a
//!   per-generation circuit breaker rather than retrying every turn).
//! - Billed usage from a completed prefetch is recorded in `metrics`, `total_cost_micros`, and
//!   `AgentEvent::UsageRecorded`, NEVER in `SessionStore::record_usage` (the snapshot predates
//!   subsequent messages and would corrupt `last_usage_anchor` / `token_calibration`).
//! - `Drop` cooperatively cancels any in-flight prefetch so no background task outlives `Agent`.

use crate::EventLog;
use crate::compaction::{
    CompactionMode, build_semantic_handoff_request, effective_proactive_trigger, push_focus_unique,
    record_compaction_usage, run_semantic_handoff_stream, validate_prefetched_handoff,
};
use carnot_ai::Provider;
use carnot_core::{CarnotConfig, Message, SessionMetrics};
use carnot_ext::Module;
use carnot_session::SessionStore;
use carnot_tools::ToolRegistry;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tokio::sync::{Mutex, Notify};
use tokio_util::sync::CancellationToken;

/// Total timeout for one background prefetch call (transport retries inside `ResilientProvider`
/// still apply within this deadline).
const PREFETCH_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum wait for an already-in-flight prefetch during `EmergencyOverflow` recovery.
const EMERGENCY_PREFETCH_WAIT: Duration = Duration::from_secs(15);
/// Token headroom reserved for the semantic compaction prompt and focus text below `max_safe`
/// so a prefetch never nudges a call across a context ceiling or long-context pricing tier.
const COMPACTION_PROMPT_HEADROOM: u64 = 2_048;

/// Context token count at which background compaction prefetch starts.
///
/// Leaves a bounded lead below `trigger` (15% of `trigger`, clamped to `4_096..=24_000` and at
/// most 25% of `trigger`) so the background call has 1-3 turns to finish while capping the
/// unsummarized post-snapshot tail that must remain verbatim after the swap.
pub(crate) fn prefetch_trigger_tokens(trigger: u64) -> u64 {
    if trigger == 0 {
        return 0;
    }
    let lead = (trigger.saturating_mul(15) / 100)
        .clamp(4_096, 24_000)
        .min(trigger / 4);
    trigger.saturating_sub(lead)
}

/// Maximum unsummarized post-snapshot tokens allowed when applying a prefetched handoff in `Soft`
/// or `Manual` mode. Keeps the uncached post-compaction prefill bounded.
pub(crate) fn max_prefetch_tail_tokens(trigger: u64, tail_budget: u64) -> u64 {
    tail_budget.max((trigger / 3).min(32_000))
}

/// Collects deduplicated static compaction focus instructions declared by modules before
/// `before_compact` runs.
pub(crate) fn collect_static_module_focus(modules: &[Arc<dyn Module>]) -> Option<String> {
    let mut parts = Vec::new();
    for m in modules {
        if let Some(f) = m.static_compaction_focus() {
            push_focus_unique(&mut parts, f);
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n"))
}

/// Completed background handoff bound to the exact message snapshot it summarized.
#[derive(Debug, Clone)]
pub(crate) struct PrefetchedHandoff {
    pub(crate) snapshot_msg_count: usize,
    pub(crate) snapshot_last_msg: Arc<Message>,
    pub(crate) focus: Option<String>,
    pub(crate) text: String,
}

#[derive(Debug)]
enum PrefetchSlot {
    Idle,
    InFlight {
        snapshot_msg_count: usize,
        snapshot_last_msg: Arc<Message>,
        focus: Option<String>,
        cancel: CancellationToken,
        done: Arc<Notify>,
    },
    Ready(PrefetchedHandoff),
    Failed,
}

#[derive(Debug)]
struct PrefetchInner {
    generation: u64,
    slot: PrefetchSlot,
}

/// Per-`Agent` coordinator for background compaction handoff prefetching.
#[derive(Debug)]
pub(crate) struct CompactionPrefetch {
    inner: Arc<StdMutex<PrefetchInner>>,
}

impl Default for CompactionPrefetch {
    fn default() -> Self {
        Self {
            inner: Arc::new(StdMutex::new(PrefetchInner {
                generation: 0,
                slot: PrefetchSlot::Idle,
            })),
        }
    }
}

impl Drop for CompactionPrefetch {
    fn drop(&mut self) {
        self.invalidate();
    }
}

/// Ensures an aborted or panicking prefetch task always clears `InFlight` and wakes waiters.
struct InFlightGuard {
    inner: Arc<StdMutex<PrefetchInner>>,
    generation: u64,
    done: Arc<Notify>,
    armed: bool,
}

impl InFlightGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        {
            let mut g = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.generation == self.generation && matches!(g.slot, PrefetchSlot::InFlight { .. }) {
                g.slot = PrefetchSlot::Failed;
            }
        }
        self.done.notify_waiters();
    }
}

impl CompactionPrefetch {
    /// Invalidates any ready or in-flight prefetch and starts a new generation (called when
    /// session history or the active model changes).
    pub(crate) fn invalidate(&self) {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.generation = g.generation.wrapping_add(1);
        if let PrefetchSlot::InFlight { cancel, done, .. } =
            std::mem::replace(&mut g.slot, PrefetchSlot::Idle)
        {
            cancel.cancel();
            done.notify_waiters();
        }
    }

    /// Cancels an in-flight prefetch and marks the current generation `Failed` so neither
    /// `abort()` nor a wait timeout triggers an immediate retry in the same generation, while
    /// preserving any already-`Ready` handoff.
    pub(crate) fn cancel_in_flight(&self) {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(g.slot, PrefetchSlot::InFlight { .. }) {
            g.generation = g.generation.wrapping_add(1);
            if let PrefetchSlot::InFlight { cancel, done, .. } =
                std::mem::replace(&mut g.slot, PrefetchSlot::Failed)
            {
                cancel.cancel();
                done.notify_waiters();
            }
        }
    }

    /// Returns the snapshot metadata of an active `Ready` or `InFlight` prefetch so callers can
    /// reject stale entries BEFORE awaiting completion.
    pub(crate) fn peek_snapshot(&self) -> Option<(usize, Arc<Message>)> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &g.slot {
            PrefetchSlot::Ready(h) => {
                Some((h.snapshot_msg_count, Arc::clone(&h.snapshot_last_msg)))
            }
            PrefetchSlot::InFlight {
                snapshot_msg_count,
                snapshot_last_msg,
                ..
            } => Some((*snapshot_msg_count, Arc::clone(snapshot_last_msg))),
            PrefetchSlot::Idle | PrefetchSlot::Failed => None,
        }
    }

    fn is_in_flight(&self) -> bool {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        matches!(g.slot, PrefetchSlot::InFlight { .. })
    }

    /// Spawns a single background semantic handoff call if the session has reached the late
    /// prefetch threshold (`pre_est >= prefetch_trigger`, below the physical/long-context ceiling)
    /// and no valid attempt exists in this generation. Returns `true` when a new background task
    /// was spawned.
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows disjoint Agent fields without holding a full Agent lock"
    )]
    pub(crate) async fn maybe_spawn(
        &self,
        config: &CarnotConfig,
        provider: &Arc<dyn Provider>,
        tools: &Arc<ToolRegistry>,
        modules: &[Arc<dyn Module>],
        session: &Arc<Mutex<SessionStore>>,
        metrics: &Arc<Mutex<SessionMetrics>>,
        total_cost_micros: &Arc<AtomicU64>,
        events: &Arc<EventLog>,
        cost_limit_usd: Option<f64>,
        pre_est: u64,
        msg_count: usize,
    ) -> bool {
        if !config.modules.compaction
            || !config.background_compaction_prefetch
            || !provider.supports_concurrent_prefetch()
            || modules.iter().any(|m| m.has_dynamic_compaction_focus())
        {
            return false;
        }
        let trigger = effective_proactive_trigger(config);
        let prefetch_at = prefetch_trigger_tokens(trigger);
        let output_headroom = u64::from(config.max_output_tokens).min(config.context_window / 2);
        let mut max_safe = config.context_window.saturating_sub(output_headroom);
        if let Some(tier) =
            carnot_core::ModelPricing::for_model(&config.model).long_context_threshold_tokens()
        {
            max_safe = max_safe.min(tier);
        }
        if trigger == 0
            || msg_count < 10
            || pre_est < prefetch_at
            || pre_est.saturating_add(COMPACTION_PROMPT_HEADROOM) >= max_safe
        {
            return false;
        }
        if let Some(limit) = cost_limit_usd {
            let spent = total_cost_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
            if spent >= limit {
                return false;
            }
        }
        // If an already-Ready prefetch went stale (e.g. session grew past `max_prefetch_tail`
        // while below `trigger`), discard it so a fresh prefetch can take its place.
        let ready_snap = {
            let g = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &g.slot {
                PrefetchSlot::Idle => None,
                PrefetchSlot::Ready(h) => Some((
                    g.generation,
                    h.snapshot_msg_count,
                    Arc::clone(&h.snapshot_last_msg),
                )),
                PrefetchSlot::InFlight { .. } | PrefetchSlot::Failed => return false,
            }
        };
        if let Some((ready_gen, snap_len, snap_last)) = ready_snap {
            let still_valid = {
                let s = session.lock().await;
                validate_prefetched_handoff(&s, config, CompactionMode::Soft, snap_len, &snap_last)
                    .is_some()
            };
            if still_valid {
                return false;
            }
            let mut g = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.generation == ready_gen && matches!(g.slot, PrefetchSlot::Ready(_)) {
                g.slot = PrefetchSlot::Idle;
            }
        }
        let start_gen = {
            let g = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !matches!(g.slot, PrefetchSlot::Idle) {
                return false;
            }
            g.generation
        };

        let static_focus = collect_static_module_focus(modules);
        let Some((req, snapshot_msg_count, snapshot_last_msg)) = build_semantic_handoff_request(
            config,
            provider,
            tools,
            session,
            static_focus.as_deref(),
        )
        .await
        else {
            return false;
        };
        if snapshot_msg_count < 10 {
            return false;
        }

        let cancel = CancellationToken::new();
        let done = Arc::new(Notify::new());
        let my_gen = {
            let mut g = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.generation != start_gen || !matches!(g.slot, PrefetchSlot::Idle) {
                return false;
            }
            let generation = g.generation;
            g.slot = PrefetchSlot::InFlight {
                snapshot_msg_count,
                snapshot_last_msg: Arc::clone(&snapshot_last_msg),
                focus: static_focus.clone(),
                cancel: cancel.clone(),
                done: Arc::clone(&done),
            };
            generation
        };

        tracing::info!(
            target: "carnot::compaction",
            pre_est,
            prefetch_at,
            trigger,
            snapshot_msg_count,
            "compaction_prefetch_started"
        );

        let inner = Arc::clone(&self.inner);
        let provider = Arc::clone(provider);
        let metrics = Arc::clone(metrics);
        let total_cost_micros = Arc::clone(total_cost_micros);
        let events = Arc::clone(events);

        tokio::spawn(async move {
            let mut guard = InFlightGuard {
                inner: Arc::clone(&inner),
                generation: my_gen,
                done: Arc::clone(&done),
                armed: true,
            };
            let (accepted_text, billed_usage) =
                run_semantic_handoff_stream(&provider, req, 1, PREFETCH_TIMEOUT, cancel).await;
            if let Some(usage) = billed_usage {
                // Always account for billed provider usage (including rejected replies), without
                // touching SessionStore calibration whose active messages may have advanced.
                record_compaction_usage(&metrics, &total_cost_micros, &events, usage).await;
            }
            if let Some(text) = accepted_text {
                let mut stored = false;
                {
                    let mut g = inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if g.generation == my_gen && matches!(g.slot, PrefetchSlot::InFlight { .. }) {
                        g.slot = PrefetchSlot::Ready(PrefetchedHandoff {
                            snapshot_msg_count,
                            snapshot_last_msg,
                            focus: static_focus,
                            text,
                        });
                        stored = true;
                    }
                }
                tracing::info!(
                    target: "carnot::compaction",
                    stored,
                    snapshot_msg_count,
                    "compaction_prefetch_ready"
                );
                guard.disarm();
                done.notify_waiters();
            } else {
                tracing::debug!(
                    target: "carnot::compaction",
                    snapshot_msg_count,
                    "compaction_prefetch_failed"
                );
                // Dropping `guard` transitions `InFlight -> Failed` and wakes waiters.
            }
        });
        true
    }

    /// Consumes a ready prefetched handoff or awaits a matching in-flight one.
    ///
    /// For `Soft` and `Manual` modes, a focus mismatch discards/cancels the prefetch so the caller
    /// runs a synchronous handoff with the requested focus. For `EmergencyOverflow`, any valid
    /// prefetched handoff is accepted because no synchronous LLM call can succeed past overflow.
    pub(crate) async fn take_or_await(
        &self,
        mode: CompactionMode,
        effective_focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Option<PrefetchedHandoff> {
        let wait_cap = if mode == CompactionMode::EmergencyOverflow {
            EMERGENCY_PREFETCH_WAIT
        } else {
            PREFETCH_TIMEOUT
        };
        let deadline = tokio::time::Instant::now() + wait_cap;

        loop {
            let wait_done = {
                let mut g = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match &g.slot {
                    PrefetchSlot::Ready(h) => {
                        let matches_focus = mode == CompactionMode::EmergencyOverflow
                            || h.focus.as_deref() == effective_focus;
                        let PrefetchSlot::Ready(taken) =
                            std::mem::replace(&mut g.slot, PrefetchSlot::Idle)
                        else {
                            unreachable!()
                        };
                        return matches_focus.then_some(taken);
                    }
                    PrefetchSlot::InFlight {
                        focus,
                        cancel: task_cancel,
                        done,
                        ..
                    } => {
                        let matches_focus = mode == CompactionMode::EmergencyOverflow
                            || focus.as_deref() == effective_focus;
                        if !matches_focus {
                            let task_cancel = task_cancel.clone();
                            let done = Arc::clone(done);
                            g.generation = g.generation.wrapping_add(1);
                            g.slot = PrefetchSlot::Idle;
                            task_cancel.cancel();
                            done.notify_waiters();
                            return None;
                        }
                        Arc::clone(done)
                    }
                    PrefetchSlot::Idle | PrefetchSlot::Failed => return None,
                }
            };

            let notified = wait_done.notified();
            tokio::pin!(notified);
            // Register interest BEFORE re-checking state so a completion between unlock and
            // await cannot be missed.
            notified.as_mut().enable();
            if !self.is_in_flight() {
                continue;
            }
            tokio::select! {
                biased;
                () = cancel.cancelled() => return None,
                () = tokio::time::sleep_until(deadline) => {
                    self.cancel_in_flight();
                    return None;
                }
                () = notified => {}
            }
        }
    }

    #[cfg(test)]
    pub(crate) async fn wait_until_settled(&self) {
        loop {
            let wait_done = {
                let g = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match &g.slot {
                    PrefetchSlot::InFlight { done, .. } => Arc::clone(done),
                    _ => return,
                }
            };
            let notified = wait_done.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !self.is_in_flight() {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Agent;
    use carnot_ai::{BoxFuture, ProviderRequest, StreamEvent};
    use carnot_cas::CasStore;
    use carnot_core::{AgentEvent, CarnotError, ContentBlock, Result, Role, StopReason, Usage};
    use carnot_ext::{CompactionHookAction, CompactionHookContext};
    use carnot_session::SessionEntry;
    use serde_json::json;
    use std::collections::VecDeque;
    use tokio::sync::mpsc;

    #[derive(Debug, Clone)]
    enum TurnReply {
        Message {
            blocks: Vec<ContentBlock>,
            stop_reason: StopReason,
            usage: Usage,
        },
        ContextOverflow,
    }

    impl TurnReply {
        fn text(s: impl Into<String>, context_tokens: u64) -> Self {
            Self::Message {
                blocks: vec![ContentBlock::Text { text: s.into() }],
                stop_reason: StopReason::EndTurn,
                usage: Usage {
                    input_tokens: context_tokens,
                    output_tokens: 32,
                    cost_usd: 0.005,
                    ..Usage::default()
                },
            }
        }

        fn tool_call(id: &str, name: &str, input: serde_json::Value, context_tokens: u64) -> Self {
            Self::Message {
                blocks: vec![ContentBlock::ToolUse {
                    id: id.into(),
                    name: name.into(),
                    input,
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                }],
                stop_reason: StopReason::ToolUse,
                usage: Usage {
                    input_tokens: context_tokens,
                    output_tokens: 48,
                    cost_usd: 0.005,
                    ..Usage::default()
                },
            }
        }
    }

    #[derive(Debug, Clone)]
    enum CompactionReply {
        Ok { text: String, cost_usd: f64 },
        Refusal { text: String, cost_usd: f64 },
        Fail,
    }

    impl CompactionReply {
        fn ok(tag: &str) -> Self {
            Self::Ok {
                text: format!(
                    "## 1. Exact Constraints & Edge Cases\n- {tag}: preserve exact schema and paths."
                ),
                cost_usd: 0.012,
            }
        }
    }

    #[derive(Debug)]
    struct ConcurrentTestProvider {
        supports_prefetch: bool,
        turns: StdMutex<VecDeque<TurnReply>>,
        compaction_replies: StdMutex<VecDeque<CompactionReply>>,
        compaction_requests: StdMutex<Vec<ProviderRequest>>,
        compaction_started: Arc<Notify>,
        compaction_gate: StdMutex<Option<Arc<Notify>>>,
    }

    impl ConcurrentTestProvider {
        fn new(turns: Vec<TurnReply>, compaction_replies: Vec<CompactionReply>) -> Arc<Self> {
            Arc::new(Self {
                supports_prefetch: true,
                turns: StdMutex::new(turns.into()),
                compaction_replies: StdMutex::new(compaction_replies.into()),
                compaction_requests: StdMutex::new(Vec::new()),
                compaction_started: Arc::new(Notify::new()),
                compaction_gate: StdMutex::new(None),
            })
        }

        fn with_gate(self: Arc<Self>, gate: Arc<Notify>) -> Arc<Self> {
            *self.compaction_gate.lock().expect("gate") = Some(gate);
            self
        }

        fn without_prefetch(mut self: Arc<Self>) -> Arc<Self> {
            Arc::get_mut(&mut self).expect("unique").supports_prefetch = false;
            self
        }

        fn compaction_requests(&self) -> Vec<ProviderRequest> {
            self.compaction_requests
                .lock()
                .expect("compaction_requests")
                .clone()
        }
    }

    impl Provider for ConcurrentTestProvider {
        fn name(&self) -> &'static str {
            "concurrent-test"
        }

        fn supports_concurrent_prefetch(&self) -> bool {
            self.supports_prefetch
        }

        fn stream(
            &self,
            request: ProviderRequest,
            cancel: CancellationToken,
        ) -> BoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
            Box::pin(async move {
                let is_compaction = request.disable_tool_use && request.skip_tail_cache_write;
                if is_compaction {
                    self.compaction_requests.lock().expect("lock").push(request);
                    self.compaction_started.notify_waiters();
                    let reply = self
                        .compaction_replies
                        .lock()
                        .expect("lock")
                        .pop_front()
                        .unwrap_or_else(|| CompactionReply::ok("default-handoff"));
                    let gate = self.compaction_gate.lock().expect("gate").take();
                    let (tx, rx) = mpsc::channel(8);
                    tokio::spawn(async move {
                        if let Some(gate) = gate {
                            let notified = gate.notified();
                            tokio::pin!(notified);
                            tokio::select! {
                                biased;
                                () = cancel.cancelled() => return,
                                () = notified => {}
                            }
                        }
                        if cancel.is_cancelled() {
                            return;
                        }
                        match reply {
                            CompactionReply::Ok { text, cost_usd } => {
                                let msg = Message::assistant_text(text);
                                let _ = tx
                                    .send(StreamEvent::Done {
                                        message: msg,
                                        usage: Usage {
                                            input_tokens: 1_000,
                                            cache_read_tokens: 80_000,
                                            output_tokens: 256,
                                            cost_usd,
                                            ..Usage::default()
                                        },
                                        stop_reason: StopReason::EndTurn,
                                        rate_limits: Vec::new(),
                                    })
                                    .await;
                            }
                            CompactionReply::Refusal { text, cost_usd } => {
                                let msg = Message::assistant_text(text);
                                let _ = tx
                                    .send(StreamEvent::Done {
                                        message: msg,
                                        usage: Usage {
                                            input_tokens: 1_000,
                                            cache_read_tokens: 80_000,
                                            output_tokens: 64,
                                            cost_usd,
                                            ..Usage::default()
                                        },
                                        stop_reason: StopReason::Refusal,
                                        rate_limits: Vec::new(),
                                    })
                                    .await;
                            }
                            CompactionReply::Fail => {
                                let _ = tx
                                    .send(StreamEvent::Error {
                                        message: "simulated prefetch error".into(),
                                        retryable: false,
                                    })
                                    .await;
                            }
                        }
                    });
                    return Ok(rx);
                }

                let reply = self
                    .turns
                    .lock()
                    .expect("lock")
                    .pop_front()
                    .unwrap_or_else(|| TurnReply::text("done", 10_000));
                match reply {
                    TurnReply::ContextOverflow => {
                        Err(CarnotError::ContextOverflow("prompt too long".into()))
                    }
                    TurnReply::Message {
                        blocks,
                        stop_reason,
                        usage,
                    } => {
                        let (tx, rx) = mpsc::channel(8);
                        let _ = tx
                            .send(StreamEvent::Done {
                                message: Message {
                                    role: Role::Assistant,
                                    provenance: carnot_core::PromptProvenance::Directive,
                                    content: blocks,
                                },
                                usage,
                                stop_reason,
                                rate_limits: Vec::new(),
                            })
                            .await;
                        Ok(rx)
                    }
                }
            })
        }
    }

    #[derive(Debug)]
    struct StaticFocusModule {
        focus: String,
        also_return_in_hook: bool,
    }

    impl Module for StaticFocusModule {
        fn name(&self) -> &'static str {
            "static-focus-test"
        }

        fn static_compaction_focus(&self) -> Option<&str> {
            Some(&self.focus)
        }

        fn before_compact<'a>(
            &'a self,
            _ctx: &'a CompactionHookContext,
        ) -> carnot_ext::BoxFuture<'a, Result<CompactionHookAction>> {
            Box::pin(async move {
                if self.also_return_in_hook {
                    Ok(CompactionHookAction::AddFocus(self.focus.clone()))
                } else {
                    Ok(CompactionHookAction::Continue)
                }
            })
        }
    }

    fn test_workspace(name: &str) -> (std::path::PathBuf, CarnotConfig) {
        let dir =
            std::env::temp_dir().join(format!("carnot-prefetch-{name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("note.txt"), "line1\nline2\n").expect("write");
        let mut cfg = CarnotConfig::new(dir.clone());
        cfg.modules.sandbox = false;
        cfg.session_dir = dir.join("sessions");
        cfg.context_window = 200_000;
        cfg.max_output_tokens = 16_384;
        cfg.compaction_reserve_tokens = 8_192;
        cfg.soft_compaction_tokens = Some(100_000);
        (dir, cfg)
    }

    fn build_agent(
        cfg: CarnotConfig,
        provider: Arc<ConcurrentTestProvider>,
        modules: Vec<Arc<dyn Module>>,
    ) -> Agent {
        let cas = Arc::new(CasStore::open(&cfg.workspace_root).expect("cas"));
        let tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
        Agent::new(cfg, provider as Arc<dyn Provider>, tools, modules, false).expect("agent")
    }

    /// Seeds `pairs` user/assistant message pairs into the agent's session so `msg_count >= 10`.
    async fn seed_history(agent: &Agent, pairs: usize, context_tokens: u64) {
        let mut s = agent.session.lock().await;
        for i in 0..pairs {
            s.push_message(Message::user_text(format!("seed user turn {i}")))
                .expect("push user");
            s.push_message(Message::assistant_text(format!("seed assistant turn {i}")))
                .expect("push assistant");
        }
        s.record_usage(
            pairs as u64,
            Usage {
                input_tokens: context_tokens,
                output_tokens: 64,
                ..Usage::default()
            },
        )
        .expect("record usage");
    }

    #[test]
    fn prefetch_trigger_bounds_lead_across_window_sizes() {
        assert_eq!(prefetch_trigger_tokens(0), 0);
        // Large triggers (600k, default 220k) cap lead at 24k to avoid giant uncached tails.
        assert_eq!(prefetch_trigger_tokens(600_000), 576_000);
        assert_eq!(prefetch_trigger_tokens(220_000), 196_000);
        // Medium triggers use 15% lead.
        assert_eq!(prefetch_trigger_tokens(150_000), 127_500);
        assert_eq!(prefetch_trigger_tokens(90_000), 76_500);
        assert_eq!(prefetch_trigger_tokens(40_000), 34_000);
        // Small triggers clamp lead to at most 25% of trigger.
        assert_eq!(prefetch_trigger_tokens(12_000), 9_000);
        // In every regime, lead < max_prefetch_tail so normal growth never goes stale before trigger.
        for trigger in [12_000, 40_000, 90_000, 150_000, 220_000, 600_000] {
            let lead = trigger - prefetch_trigger_tokens(trigger);
            let max_tail = max_prefetch_tail_tokens(trigger, 8_000);
            assert!(
                lead < max_tail,
                "trigger={trigger}: lead {lead} must stay below max_tail {max_tail}"
            );
        }
    }

    #[tokio::test]
    async fn mid_turn_prefetch_swaps_instantly_preserves_tail_and_calibration() {
        let (dir, cfg) = test_workspace("mid-turn");
        // trigger = 100_000, prefetch_trigger = 85_000.
        // Seed 6 pairs (12 msgs) at 86_000 tokens.
        // Step 0 of prompt(): pre_est >= 85_000 && < 100_000 -> spawns prefetch on snapshot (13 msgs).
        // Turn 1 returns a Read tool call whose usage pushes context to 105_000 (>= trigger).
        // Step 1 triggers Soft compaction -> consumes prefetched handoff with 0 extra LLM calls,
        // preserving the post-snapshot assistant(tool_use)+user(tool_result) pair verbatim!
        let provider = ConcurrentTestProvider::new(
            vec![
                TurnReply::tool_call("t1", "Read", json!({"file_path": "note.txt"}), 105_000),
                TurnReply::text("continued after instant swap", 20_000),
            ],
            vec![CompactionReply::ok("PREFETCHED-MIDTURN")],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 86_000).await;
        let usage_entries_before = agent
            .session_entries()
            .await
            .into_iter()
            .filter(|e| matches!(e, SessionEntry::Usage { .. }))
            .count();

        let out = agent.prompt("POST-SNAPSHOT-USER-GOAL").await.expect("run");
        assert_eq!(out.final_text, "continued after instant swap");
        assert_eq!(out.metrics.compactions_applied, 1);

        // Exactly 1 compaction LLM call (the background prefetch, reused at swap time).
        let comp_reqs = provider.compaction_requests();
        assert_eq!(comp_reqs.len(), 1, "must not make a second compaction call");
        assert!(comp_reqs[0].skip_tail_cache_write);
        assert!(comp_reqs[0].disable_tool_use);

        // Active messages: [compaction_summary, post-snapshot assistant(tool_use), user(tool_result), final assistant]
        let msgs = agent.active_messages().await;
        let summary = msgs
            .iter()
            .find(|m| m.text_concat().starts_with("[carnot:compaction "))
            .expect("compaction summary present")
            .text_concat();
        assert!(summary.contains("semantic_llm=true"), "{summary}");
        assert!(summary.contains("PREFETCHED-MIDTURN"), "{summary}");
        assert!(
            summary.contains("Captured before the trailing messages below"),
            "prefetch summary must warn model that trailing messages supersede earlier next steps: {summary}"
        );
        assert!(
            msgs.iter().any(|m| {
                m.content.iter().any(|b| match b {
                    ContentBlock::ToolResult { content, .. } => content.iter().any(|tb| {
                        matches!(
                            tb,
                            carnot_core::ToolResultBlock::Text { text } if text.contains("line1")
                        )
                    }),
                    _ => false,
                })
            }),
            "post-snapshot Read tool_result must survive compaction verbatim"
        );

        // Prefetch cost was accounted in metrics (2 turns * 0.005 + 1 prefetch * 0.012 = 0.022).
        assert!(
            (out.metrics.total_usage.cost_usd - 0.022).abs() < 1e-6,
            "cost_usd={}",
            out.metrics.total_usage.cost_usd
        );
        // Only the 2 main turns wrote `SessionEntry::Usage` (NOT the background prefetch).
        let usage_entries_after = agent
            .session_entries()
            .await
            .into_iter()
            .filter(|e| matches!(e, SessionEntry::Usage { .. }))
            .count();
        assert_eq!(
            usage_entries_after - usage_entries_before,
            2,
            "background prefetch must not append SessionEntry::Usage or perturb calibration"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn in_flight_prefetch_is_awaited_without_duplicate_llm_call() {
        let (dir, cfg) = test_workspace("in-flight");
        let gate = Arc::new(Notify::new());
        let provider =
            ConcurrentTestProvider::new(Vec::new(), vec![CompactionReply::ok("IN-FLIGHT-HANDOFF")])
                .with_gate(Arc::clone(&gate));
        let agent = Arc::new(build_agent(cfg, Arc::clone(&provider), Vec::new()));
        seed_history(&agent, 6, 90_000).await;

        let started = provider.compaction_started.notified();
        tokio::pin!(started);
        assert!(agent.maybe_prefetch_compaction().await);
        tokio::time::timeout(Duration::from_secs(30), started)
            .await
            .expect("prefetch started");

        // Trigger manual compaction while the prefetch is still in flight.
        let compact_agent = Arc::clone(&agent);
        let compact_task = tokio::spawn(async move { compact_agent.compact_now().await });
        tokio::task::yield_now().await;
        gate.notify_waiters();

        let (_, _, used_semantic) = tokio::time::timeout(Duration::from_secs(30), compact_task)
            .await
            .expect("join")
            .expect("task")
            .expect("compact");
        assert!(used_semantic);
        assert_eq!(
            provider.compaction_requests().len(),
            1,
            "in-flight prefetch must be awaited instead of starting a second LLM call"
        );
        let summary = agent.active_messages().await[0].text_concat();
        assert!(summary.contains("IN-FLIGHT-HANDOFF"), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stale_prefetch_falls_back_in_manual_but_rescues_emergency_overflow() {
        // Part A: Manual compaction rejects stale prefetch (post-snapshot tail > max_prefetch_tail).
        let (dir, cfg) = test_workspace("stale-manual");
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![
                CompactionReply::ok("STALE-PREFETCH"),
                CompactionReply::ok("FRESH-SYNC-HANDOFF"),
            ],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 90_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;

        // Append >32k tokens of post-snapshot messages (> max_prefetch_tail_tokens(100k, 8k) = 32k).
        {
            let mut s = agent.session.lock().await;
            s.push_message(Message::user_text("x".repeat(160_000)))
                .expect("push huge user");
            s.push_message(Message::assistant_text("acknowledged huge input"))
                .expect("push assistant");
        }
        let (_, _, used_semantic) = agent.compact_now().await.expect("compact");
        assert!(used_semantic);
        assert_eq!(
            provider.compaction_requests().len(),
            2,
            "stale prefetch must be discarded and replaced by a fresh sync call"
        );
        let summary = agent.active_messages().await[0].text_concat();
        assert!(summary.contains("FRESH-SYNC-HANDOFF"), "{summary}");
        assert!(!summary.contains("STALE-PREFETCH"), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);

        // Part B: EmergencyOverflow consumes prefetched handoff even when post-snapshot tail is
        // huge, rescuing the session with a semantic handoff instead of `Carried`.
        let (dir, mut cfg) = test_workspace("stale-emergency");
        cfg.soft_compaction_tokens = Some(150_000);
        let provider = ConcurrentTestProvider::new(
            vec![
                TurnReply::ContextOverflow,
                TurnReply::text("recovered via prefetched handoff", 15_000),
            ],
            vec![CompactionReply::ok("EMERGENCY-RESCUE-HANDOFF")],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        // trigger = 150_000, prefetch_at = 127_500. Warm at 130_000.
        seed_history(&agent, 6, 130_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;

        // Append >32k calibrated tokens of intermediate post-snapshot messages (3+ messages after
        // snapshot) while keeping the anchored estimate below `prefetch_trigger` so step 0 reaches
        // the provider and hits `ContextOverflow` directly.
        {
            let mut s = agent.session.lock().await;
            s.push_message(Message::user_text("z".repeat(260_000)))
                .expect("push huge post-snapshot msg");
            s.push_message(Message::assistant_text("acknowledged"))
                .expect("push ack");
            s.record_usage(
                7,
                Usage {
                    input_tokens: 125_000,
                    output_tokens: 32,
                    ..Usage::default()
                },
            )
            .expect("anchor below prefetch trigger");
        }
        let out = agent
            .prompt("trigger sudden overflow")
            .await
            .expect("recovered");
        assert_eq!(out.final_text, "recovered via prefetched handoff");
        assert_eq!(
            provider.compaction_requests().len(),
            1,
            "EmergencyOverflow must reuse the prefetched handoff with no new LLM call"
        );
        let msgs = agent.active_messages().await;
        let summary = msgs[0].text_concat();
        assert!(
            summary.contains("mode=emergency semantic_llm=true"),
            "{summary}"
        );
        assert!(summary.contains("EMERGENCY-RESCUE-HANDOFF"), "{summary}");
        assert!(
            summary.contains("some intermediate post-snapshot messages were truncated"),
            "emergency truncation must explicitly note the gap: {summary}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn emergency_overflow_preserves_bounded_post_snapshot_tail_without_gap() {
        let (dir, mut cfg) = test_workspace("emergency-no-gap");
        cfg.soft_compaction_tokens = Some(150_000);
        let provider = ConcurrentTestProvider::new(
            vec![
                TurnReply::ContextOverflow,
                TurnReply::text("recovered with full post-snapshot tail", 15_000),
            ],
            vec![CompactionReply::ok("EMERGENCY-FULL-TAIL")],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 130_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;

        // Add 3 small post-snapshot messages (fits well inside emergency keep cap).
        {
            let mut s = agent.session.lock().await;
            s.push_message(Message::user_text("POST_FACT_1"))
                .expect("u1");
            s.push_message(Message::assistant_text("POST_FACT_2"))
                .expect("a1");
            s.push_message(Message::user_text("POST_FACT_3"))
                .expect("u2");
            s.push_message(Message::assistant_text("POST_FACT_4"))
                .expect("a2");
            s.record_usage(
                7,
                Usage {
                    input_tokens: 140_000,
                    output_tokens: 32,
                    ..Usage::default()
                },
            )
            .expect("anchor");
        }
        let out = agent.prompt("POST_FACT_5").await.expect("recovered");
        assert_eq!(out.final_text, "recovered with full post-snapshot tail");
        let msgs = agent.active_messages().await;
        let joined: String = msgs
            .iter()
            .map(|m| m.text_concat())
            .collect::<Vec<_>>()
            .join("\n");
        for marker in [
            "EMERGENCY-FULL-TAIL",
            "POST_FACT_1",
            "POST_FACT_2",
            "POST_FACT_3",
            "POST_FACT_4",
            "POST_FACT_5",
        ] {
            assert!(joined.contains(marker), "missing {marker} in:\n{joined}");
        }
        assert!(
            !msgs[0]
                .text_concat()
                .contains("intermediate post-snapshot messages were truncated")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Debug)]
    struct DynamicOrVetoModule {
        dynamic_focus: bool,
        veto: bool,
    }

    impl Module for DynamicOrVetoModule {
        fn name(&self) -> &'static str {
            "dynamic-or-veto-test"
        }

        fn has_dynamic_compaction_focus(&self) -> bool {
            self.dynamic_focus
        }

        fn before_compact<'a>(
            &'a self,
            _ctx: &'a CompactionHookContext,
        ) -> carnot_ext::BoxFuture<'a, Result<CompactionHookAction>> {
            let veto = self.veto;
            Box::pin(async move {
                if veto {
                    Ok(CompactionHookAction::Cancel {
                        reason: "vetoed".into(),
                    })
                } else {
                    Ok(CompactionHookAction::Continue)
                }
            })
        }
    }

    #[tokio::test]
    async fn dynamic_focus_veto_and_abort_never_waste_prefetch_calls() {
        // 1) Dynamic-focus module skips speculative prefetch completely.
        let (dir, cfg) = test_workspace("dynamic-focus");
        let provider = ConcurrentTestProvider::new(Vec::new(), Vec::new());
        let dyn_mod: Arc<dyn Module> = Arc::new(DynamicOrVetoModule {
            dynamic_focus: true,
            veto: false,
        });
        let agent = build_agent(cfg.clone(), Arc::clone(&provider), vec![dyn_mod]);
        seed_history(&agent, 6, 90_000).await;
        assert!(!agent.maybe_prefetch_compaction().await);
        assert!(provider.compaction_requests().is_empty());
        let _ = std::fs::remove_dir_all(&dir);

        // 2) Vetoed compaction does NOT invalidate a Ready prefetch or trigger a re-prefetch.
        let (dir, cfg) = test_workspace("veto-keeps-ready");
        let provider =
            ConcurrentTestProvider::new(Vec::new(), vec![CompactionReply::ok("KEPT-ACROSS-VETO")]);
        let veto_mod: Arc<dyn Module> = Arc::new(DynamicOrVetoModule {
            dynamic_focus: false,
            veto: true,
        });
        let agent = build_agent(cfg, Arc::clone(&provider), vec![veto_mod]);
        seed_history(&agent, 6, 105_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        assert_eq!(provider.compaction_requests().len(), 1);

        let (_, _, used) = agent.compact_now().await.expect("vetoed");
        assert!(!used);
        assert!(
            !agent.maybe_prefetch_compaction().await,
            "vetoed compaction must not invalidate Ready slot and re-trigger prefetch"
        );
        assert_eq!(provider.compaction_requests().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);

        // 3) abort() cancels in-flight prefetch and suppresses idle relaunch.
        let (dir, cfg) = test_workspace("abort-no-relaunch");
        let gate = Arc::new(Notify::new());
        let provider =
            ConcurrentTestProvider::new(Vec::new(), vec![CompactionReply::ok("ABORTED")])
                .with_gate(Arc::clone(&gate));
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 90_000).await;
        let started = provider.compaction_started.notified();
        tokio::pin!(started);
        assert!(agent.maybe_prefetch_compaction().await);
        tokio::time::timeout(Duration::from_secs(30), started)
            .await
            .expect("started");
        agent.abort().await;
        assert!(
            !agent.maybe_prefetch_compaction().await,
            "idle prefetch must not relaunch right after abort()"
        );
        assert_eq!(provider.compaction_requests().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn refusal_handoff_is_rejected_while_still_accounting_for_billed_usage() {
        let (dir, cfg) = test_workspace("refusal-usage");
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![
                CompactionReply::Refusal {
                    text: "I cannot assist with summarizing this conversation right now due to policy."
                        .into(),
                    cost_usd: 0.015,
                },
                CompactionReply::ok("CLEAN-SYNC-HANDOFF"),
            ],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 90_000).await;

        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;

        // Refusal was billed even though rejected; cost must be reflected in metrics.
        let m = agent.metrics().await;
        assert!(
            (m.total_usage.cost_usd - 0.015).abs() < 1e-6,
            "rejected refusal usage must still be billed: {}",
            m.total_usage.cost_usd
        );

        // Compaction must NOT use the refusal text; it falls back to sync handoff.
        let (_, _, used_semantic) = agent.compact_now().await.expect("compact");
        assert!(used_semantic);
        assert_eq!(provider.compaction_requests().len(), 2);
        let summary = agent.active_messages().await[0].text_concat();
        assert!(summary.contains("CLEAN-SYNC-HANDOFF"), "{summary}");
        assert!(!summary.contains("cannot assist"), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stale_in_flight_prefetch_is_cancelled_immediately_without_waiting() {
        let (dir, cfg) = test_workspace("stale-in-flight");
        // Gate is NEVER notified; if `execute_compaction` waited on the stale in-flight prefetch
        // it would stall for PREFETCH_TIMEOUT (60s).
        let gate = Arc::new(Notify::new());
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![
                CompactionReply::ok("NEVER-FINISHES"),
                CompactionReply::ok("IMMEDIATE-SYNC-FALLBACK"),
            ],
        )
        .with_gate(Arc::clone(&gate));
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 90_000).await;

        let started = provider.compaction_started.notified();
        tokio::pin!(started);
        assert!(agent.maybe_prefetch_compaction().await);
        tokio::time::timeout(Duration::from_secs(30), started)
            .await
            .expect("prefetch started");

        // Grow the session past `max_prefetch_tail_tokens` while the prefetch is still in flight.
        {
            let mut s = agent.session.lock().await;
            s.push_message(Message::user_text("y".repeat(160_000)))
                .expect("push huge msg");
            s.push_message(Message::assistant_text("ack"))
                .expect("push ack");
        }

        let (_, _, used_semantic) =
            tokio::time::timeout(Duration::from_secs(5), agent.compact_now())
                .await
                .expect("stale in-flight prefetch must be rejected immediately without waiting")
                .expect("compact");
        assert!(used_semantic);
        assert_eq!(provider.compaction_requests().len(), 2);
        let summary = agent.active_messages().await[0].text_concat();
        assert!(summary.contains("IMMEDIATE-SYNC-FALLBACK"), "{summary}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn static_module_focus_matches_and_custom_focus_bypasses_prefetch() {
        let (dir, cfg) = test_workspace("focus");
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![
                CompactionReply::ok("STATIC-FOCUS-MATCH"),
                CompactionReply::ok("SECOND-PREFETCH"),
                CompactionReply::ok("CUSTOM-FOCUS-SYNC"),
            ],
        );
        let module: Arc<dyn Module> = Arc::new(StaticFocusModule {
            focus: "Preserve SQL migration state".into(),
            also_return_in_hook: true,
        });
        let agent = build_agent(cfg, Arc::clone(&provider), vec![module]);
        seed_history(&agent, 6, 90_000).await;

        // 1) Static module focus is embedded in the prefetch prompt and deduplicated with
        //    `before_compact`'s identical `AddFocus`, yielding a 0-call instant swap.
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        {
            let reqs = provider.compaction_requests();
            assert_eq!(reqs.len(), 1);
            let prompt = reqs[0].messages.last().expect("prompt").text_concat();
            assert_eq!(prompt.matches("Preserve SQL migration state").count(), 1);
        }
        let (_, _, used_semantic) = agent.compact_now().await.expect("compact");
        assert!(used_semantic);
        assert_eq!(provider.compaction_requests().len(), 1);
        assert!(
            agent.active_messages().await[0]
                .text_concat()
                .contains("STATIC-FOCUS-MATCH")
        );

        // 2) Custom `/compact <focus>` bypasses a mismatched prefetch and runs sync compaction.
        seed_history(&agent, 6, 90_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        assert_eq!(provider.compaction_requests().len(), 2);

        let (_, _, used_semantic) = agent
            .compact_now_with_focus(Some("Preserve auth token expiry"))
            .await
            .expect("custom compact");
        assert!(used_semantic);
        let reqs = provider.compaction_requests();
        assert_eq!(
            reqs.len(),
            3,
            "custom focus must bypass mismatched prefetch"
        );
        let sync_prompt = reqs[2].messages.last().expect("prompt").text_concat();
        assert!(sync_prompt.contains("Preserve auth token expiry"));
        assert_eq!(
            sync_prompt.matches("Preserve SQL migration state").count(),
            1
        );
        assert!(
            agent.active_messages().await[0]
                .text_concat()
                .contains("CUSTOM-FOCUS-SYNC")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn circuit_breaker_invalidation_and_opt_out_guards() {
        let (dir, cfg) = test_workspace("guards");
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![
                CompactionReply::Fail,
                CompactionReply::ok("AFTER-MODEL-SWITCH"),
            ],
        );
        let agent = build_agent(cfg.clone(), Arc::clone(&provider), Vec::new());
        seed_history(&agent, 6, 90_000).await;

        // Failed attempt trips the per-generation circuit breaker.
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        assert_eq!(provider.compaction_requests().len(), 1);
        assert!(
            !agent.maybe_prefetch_compaction().await,
            "circuit breaker must prevent retries in the same generation"
        );

        // Model switch invalidates the generation so prefetch can run again.
        agent
            .set_model(
                "claude-sonnet-5-5".into(),
                Arc::clone(&provider) as Arc<dyn Provider>,
                Some(200_000),
                Some(16_384),
            )
            .await
            .expect("set_model");
        // Re-anchor context tokens above prefetch_trigger after set_model reset calibration.
        seed_history(&agent, 1, 90_000).await;
        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        assert_eq!(provider.compaction_requests().len(), 2);

        // Opt-out config flag disables prefetch completely.
        let mut disabled_cfg = cfg.clone();
        disabled_cfg.background_compaction_prefetch = false;
        let disabled_provider = ConcurrentTestProvider::new(Vec::new(), Vec::new());
        let disabled_agent = build_agent(disabled_cfg, Arc::clone(&disabled_provider), Vec::new());
        seed_history(&disabled_agent, 6, 90_000).await;
        assert!(!disabled_agent.maybe_prefetch_compaction().await);
        assert!(disabled_provider.compaction_requests().is_empty());

        // Provider reporting `supports_concurrent_prefetch() == false` skips prefetch.
        let no_prefetch_provider =
            ConcurrentTestProvider::new(Vec::new(), Vec::new()).without_prefetch();
        let no_prefetch_agent = build_agent(cfg, Arc::clone(&no_prefetch_provider), Vec::new());
        seed_history(&no_prefetch_agent, 6, 90_000).await;
        assert!(!no_prefetch_agent.maybe_prefetch_compaction().await);
        assert!(no_prefetch_provider.compaction_requests().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn idle_prefetch_warms_above_soft_trigger_below_hard_ceiling() {
        let (dir, cfg) = test_workspace("idle-above-soft");
        let provider = ConcurrentTestProvider::new(
            Vec::new(),
            vec![CompactionReply::ok("IDLE-ABOVE-SOFT-HANDOFF")],
        );
        let agent = build_agent(cfg, Arc::clone(&provider), Vec::new());
        // Session settled at 105_000 (above soft trigger 100_000, below 200_000 - 16_384).
        seed_history(&agent, 6, 105_000).await;
        let after_seq = agent.latest_event_seq();

        assert!(agent.maybe_prefetch_compaction().await);
        agent.wait_for_compaction_prefetch().await;
        assert_eq!(provider.compaction_requests().len(), 1);

        let (_, _, used_semantic) = agent.compact_now().await.expect("compact");
        assert!(used_semantic);
        assert_eq!(
            provider.compaction_requests().len(),
            1,
            "idle prefetch above soft trigger must swap in immediately"
        );
        assert!(
            agent.active_messages().await[0]
                .text_concat()
                .contains("IDLE-ABOVE-SOFT-HANDOFF")
        );

        // Verify both `UsageRecorded` (from prefetch) and `CompactionApplied` were emitted.
        let mut saw_usage = false;
        let mut saw_applied = false;
        for env in agent.event_log().replay_after(after_seq) {
            match env.event {
                AgentEvent::UsageRecorded { .. } => saw_usage = true,
                AgentEvent::CompactionApplied {
                    semantic_llm: true, ..
                } => saw_applied = true,
                _ => {}
            }
        }
        assert!(saw_usage, "expected UsageRecorded from background prefetch");
        assert!(saw_applied, "expected CompactionApplied");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
