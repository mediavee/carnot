//! Core turn execution loop, provider streaming, retry/backoff, effect-scheduled tool waves,
//! permission/hook gating, autonomous verification gates, and proactive compaction.

use crate::compact_tool::compact_call_input;
use crate::compaction::{
    CompactionMode, EMPTY_REPLY_NUDGE, MAX_ANCHORED_GOAL_CHARS, MAX_TOKENS_NUDGE, USER_STEER_TAG,
    clip_anchor_text, effective_proactive_trigger, execute_compaction, hard_compaction_trigger,
    neutralize_harness_markers, pin_followup, proactive_compaction_allowed,
};
use crate::context::{
    PrefixFingerprint, cached_request_params, compute_messages_prefix_hash,
    compute_wire_static_hash, current_utc_date_ymd, is_repetition_dominated, prefix_arcs_unchanged,
    update_messages_prefix_hasher,
};
use crate::scheduler::EagerLaunch;
use crate::segment::MeterReading;
use crate::{Agent, RunOutcome, add_cost_micros, tool_search};
use carnot_ai::{ProviderRequest, StreamEvent};
use carnot_core::{
    AgentEvent, CarnotError, ContentBlock, Message, PromptProvenance, Result, Role, StopReason,
    ToolEffects, ToolOutput, ToolResultBlock, Usage,
};
use carnot_ext::{BoundaryAction, TurnBoundarySnapshot};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const MAX_EMPTY_REPLY_RETRIES: u8 = 3;
const MAX_QUOTA_PARKS: u8 = 8;
const QUOTA_PARK_MIN_DELAY_MS: u64 = 60_000;
const QUOTA_RESUME_GRACE_MS: u64 = 30_000;

/// Per-logical-turn sticky routing scope (e.g. `x-codex-turn-state`): shared only across
/// tool-call steps within ONE user turn, cleared automatically when `prompt_inner` returns.
struct StickyTurnGuard {
    turn_id: String,
    providers: Vec<Arc<dyn carnot_ai::Provider>>,
}

impl Drop for StickyTurnGuard {
    fn drop(&mut self) {
        for p in &self.providers {
            p.clear_sticky_turn(&self.turn_id);
        }
    }
}

/// Returns the bounded sleep duration when a provider reports a long quota reset (`> 60s`) inside
/// the configured `quota_park_max_secs` window; `None` means fail fast instead of parking.
pub(crate) fn quota_park_wait_ms(retry_after_ms: u64, max_park_secs: u64) -> Option<u64> {
    if max_park_secs == 0 || retry_after_ms <= QUOTA_PARK_MIN_DELAY_MS {
        return None;
    }
    let cap_ms = max_park_secs.saturating_mul(1_000);
    if retry_after_ms > cap_ms {
        return None;
    }
    Some(
        retry_after_ms
            .saturating_add(QUOTA_RESUME_GRACE_MS)
            .min(cap_ms),
    )
}

/// Detects silent context-window overflows reported as empty `EndTurn` / zero-output `MaxTokens`
/// replies by providers/gateways that omit an explicit overflow error code. Never discards a turn
/// that produced visible text or tool calls.
pub(crate) fn is_silent_context_overflow(
    usage: &Usage,
    stop_reason: StopReason,
    context_window: u64,
    has_useful_output: bool,
) -> bool {
    if context_window == 0 || has_useful_output {
        return false;
    }
    let total_ctx = usage.total_context_tokens();
    total_ctx > context_window
        || (stop_reason == StopReason::MaxTokens
            && usage.output_tokens == 0
            && total_ctx.saturating_mul(100) >= context_window.saturating_mul(99))
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

impl Agent {
    /// Runs a user text prompt through the full multi-turn agent loop until completion or halt.
    /// Serialized per agent and guaranteed to always emit a terminal `RunSettled` or `Error` event.
    pub async fn prompt(&self, user_prompt: impl Into<String>) -> Result<RunOutcome> {
        self.prompt_with_cancel(user_prompt, CancellationToken::new())
            .await
    }

    /// Runs a user text prompt with explicit [`PromptProvenance`] (`Notice` wakes run normally
    /// without entering Tier-0 compaction anchors).
    pub async fn prompt_with_provenance(
        &self,
        user_prompt: impl Into<String>,
        provenance: PromptProvenance,
    ) -> Result<RunOutcome> {
        self.prompt_blocks_with_cancel_and_provenance(
            vec![ContentBlock::Text {
                text: user_prompt.into(),
            }],
            CancellationToken::new(),
            provenance,
        )
        .await
    }

    /// Runs a user text prompt bound to an external `CancellationToken` (e.g. a worker lifecycle
    /// or parent tool cancellation token) so cancellation fired right before the run starts is
    /// never lost.
    pub async fn prompt_with_cancel(
        &self,
        user_prompt: impl Into<String>,
        external_cancel: CancellationToken,
    ) -> Result<RunOutcome> {
        self.prompt_blocks_with_cancel_and_provenance(
            vec![ContentBlock::Text {
                text: user_prompt.into(),
            }],
            external_cancel,
            PromptProvenance::Directive,
        )
        .await
    }

    /// Runs a multimodal user prompt (text + images) through the full multi-turn agent loop.
    pub async fn prompt_blocks(&self, user_blocks: Vec<ContentBlock>) -> Result<RunOutcome> {
        self.prompt_blocks_with_cancel_and_provenance(
            user_blocks,
            CancellationToken::new(),
            PromptProvenance::Directive,
        )
        .await
    }

    /// Runs a multimodal user prompt with explicit [`PromptProvenance`].
    pub async fn prompt_blocks_with_provenance(
        &self,
        user_blocks: Vec<ContentBlock>,
        provenance: PromptProvenance,
    ) -> Result<RunOutcome> {
        self.prompt_blocks_with_cancel_and_provenance(
            user_blocks,
            CancellationToken::new(),
            provenance,
        )
        .await
    }

    async fn emit_terminal_error_events(&self, err: &CarnotError) {
        let metrics = self.metrics.lock().await.clone();
        if matches!(err, CarnotError::Cancelled) {
            self.events.push(AgentEvent::TurnEnd {
                turn: metrics.turns,
                stop_reason: StopReason::Aborted,
            });
        } else {
            self.events.push(AgentEvent::Error {
                message: err.to_string(),
            });
        }
        self.events.push(AgentEvent::RunSettled {
            final_text: String::new(),
            metrics,
        });
    }

    /// Resumes an interrupted session without injecting a new user message when the last persisted
    /// message is not a settled assistant reply. Returns `Ok(None)` if the session is already settled.
    pub async fn continue_run(&self) -> Result<Option<RunOutcome>> {
        let _run_guard = self.run_lock.lock().await;
        let can_continue = {
            let mut s = self.session.lock().await;
            let _ = s.repair_dangling_tool_uses()?;
            let msgs = s.active_messages();
            match msgs.last() {
                None => false,
                Some(last) => last.role != Role::Assistant || last.has_tool_use(),
            }
        };
        if !can_continue {
            return Ok(None);
        }
        match self
            .prompt_inner_opts(
                Vec::new(),
                CancellationToken::new(),
                true,
                PromptProvenance::Directive,
            )
            .await
        {
            Ok(outcome) => Ok(Some(outcome)),
            Err(e) => {
                self.emit_terminal_error_events(&e).await;
                Err(e)
            }
        }
    }

    /// Runs a multimodal user prompt bound to an external `CancellationToken`.
    pub async fn prompt_blocks_with_cancel(
        &self,
        user_blocks: Vec<ContentBlock>,
        external_cancel: CancellationToken,
    ) -> Result<RunOutcome> {
        self.prompt_blocks_with_cancel_and_provenance(
            user_blocks,
            external_cancel,
            PromptProvenance::Directive,
        )
        .await
    }

    /// Runs a multimodal user prompt bound to an external `CancellationToken` and provenance.
    pub async fn prompt_blocks_with_cancel_and_provenance(
        &self,
        user_blocks: Vec<ContentBlock>,
        external_cancel: CancellationToken,
        provenance: PromptProvenance,
    ) -> Result<RunOutcome> {
        let _run_guard = self.run_lock.lock().await;
        match self
            .prompt_inner_opts(user_blocks, external_cancel, false, provenance)
            .await
        {
            Ok(outcome) => Ok(outcome),
            Err(e) => {
                self.emit_terminal_error_events(&e).await;
                Err(e)
            }
        }
    }

    async fn prompt_inner_opts(
        &self,
        user_blocks: Vec<ContentBlock>,
        external_cancel: CancellationToken,
        continue_existing: bool,
        provenance: PromptProvenance,
    ) -> Result<RunOutcome> {
        let cancel = external_cancel.child_token();
        *self.cancel_current.lock().await = cancel.clone();
        // After the token, so an abort during this wait stops the run; before the run's first
        // event, so a refresh already answered is not billed inside it.
        let idle_clock = self.idle_clock.lock().await.take();
        if let Some(clock) = idle_clock {
            clock.stop().await;
        }
        if cancel.is_cancelled() {
            return Err(CarnotError::Cancelled);
        }

        // Extract text portion for Tier-0 sacred objective anchor (preserving any image blocks intact!)
        let mut text_parts: Vec<String> = Vec::new();
        let mut extra_blocks: Vec<ContentBlock> = Vec::new();
        for b in user_blocks {
            match b {
                ContentBlock::Text { text } => {
                    if !text.is_empty() {
                        text_parts.push(text);
                    }
                }
                other => extra_blocks.push(other),
            }
        }
        let initial_text = text_parts.join("\n");
        let raw_prompt_for_hooks = initial_text.clone();
        // Harness context (turn-1 blocks, date tag) goes in its own block before the user's text
        // so resume can tell the two apart when rebuilding the Tier-0 anchor.
        let mut preamble_parts: Vec<String> = Vec::new();

        // Capture full verbatim user objective BEFORE Turn-1 `[workspace-facts]`/`AGENTS.md` injection
        // (and track any subsequent follow-up prompts so compaction NEVER drops user requirements!).
        // Machine notices (`PromptProvenance::Notice`) stay unpinned so async wakes never evict
        // human directives from the bounded `[carnot:user-followups]` ring.
        if !initial_text.trim().is_empty() && !provenance.is_notice() {
            let mut goal = self.raw_user_goal.lock().await;
            if goal.is_none() {
                *goal = Some(clip_anchor_text(&initial_text, MAX_ANCHORED_GOAL_CHARS));
            } else {
                drop(goal);
                pin_followup(&mut *self.user_instructions.lock().await, &initial_text);
            }
        }

        // Sparse UTC calendar date note (NEVER in the static system prompt, so `audit-prefix`
        // stays byte-identical): emitted once on the first user turn (placed AFTER Turn-1 context
        // blocks and directly before the user prompt) and again only if the UTC calendar date
        // changed across a resumed session.
        if !continue_existing {
            let today = current_utc_date_ymd();
            let mut last_date = self.last_emitted_date.lock().await;
            if last_date.as_deref() != Some(today.as_str()) {
                *last_date = Some(today.clone());
                preamble_parts.push(format!("[date: {today} UTC]"));
            }
        }

        // Inject execution-verified Turn-1 context (NEVER into static system prompt!)
        {
            let mut injected = self.turn1_injected.lock().await;
            if !*injected {
                *injected = true;
                let mut turn1_blocks = Vec::new();
                for m in &self.modules {
                    if let Ok(Some(ctx)) = m.on_session_start(&self.config).await {
                        turn1_blocks.push(ctx);
                    }
                }
                let supports_native_ts = self
                    .runtime
                    .lock()
                    .await
                    .provider
                    .supports_native_tool_search();
                if !tool_search::should_promote_deferred_directly(
                    self.tools.specs_ref(),
                    supports_native_ts,
                ) {
                    let deferred_descs = self
                        .deferred_server_descriptions
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    if let Some(dir) = tool_search::format_deferred_tools_directory(
                        &self.tools.deferred_tools(),
                        &deferred_descs,
                    ) {
                        turn1_blocks.push(dir);
                    }
                }
                preamble_parts.splice(0..0, turn1_blocks);
            }
        }

        let mut initial_content: Vec<ContentBlock> = Vec::with_capacity(2 + extra_blocks.len());
        if !preamble_parts.is_empty() {
            initial_content.push(ContentBlock::Text {
                text: preamble_parts.join("\n\n"),
            });
        }
        if !initial_text.is_empty() || (initial_content.is_empty() && extra_blocks.is_empty()) {
            initial_content.push(ContentBlock::Text { text: initial_text });
        }
        initial_content.extend(extra_blocks);

        // Cold-cache opportunistic tool-result pruning:
        // Only when the provider's rolling prompt cache is already expired (zero cache breaks,
        // zero LLM calls), replace oversized stale tool results outside the last 4 messages
        // with compact handle-preserving stubs before the cold cache rewrite.
        if self.config.modules.compaction {
            let live_model = self.current_model().await;
            let live_ttl = self.current_cache_ttl().await;
            let routing_session_id = self.session.lock().await.session_id.clone();
            let ttl_ms = self
                .current_provider()
                .await
                .rolling_cache_ttl_ms_for_session(&routing_session_id, &live_model, live_ttl);
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64);
            let reclaimed = {
                // A refresh sent while the session waited kept the cache alive like a request,
                // unless the session or its model changed since.
                let refreshed_ms = match *self.last_prefix_state.lock().await {
                    Some(_) => self.keep_warm_last_ms.load(Ordering::Relaxed),
                    None => 0,
                };
                let mut s = self.session.lock().await;
                let cache_expired = s
                    .last_activity_unix_ms()
                    .is_some_and(|last| now_ms.saturating_sub(last.max(refreshed_ms)) >= ttl_ms);
                if cache_expired && s.active_messages().len() >= 8 {
                    s.prune_cold_tool_results(4, 2_000, 24_000)?
                } else {
                    0
                }
            };
            if reclaimed > 0 {
                self.tools.forget_read_views();
                let surviving = self.session.lock().await.active_messages().to_vec();
                self.tools.rehydrate_read_tracker(
                    &self.config.workspace_root,
                    &self.config.deny_workspace_paths,
                    &surviving,
                );
                *self.last_prefix_state.lock().await = None;
                *self.last_prompt_context_tokens.lock().await = None;
                self.compaction_prefetch.invalidate();
                self.metrics.lock().await.compacted_tokens_saved += (reclaimed as u64) / 4;
            }
        }

        // Collect per-prompt module injections (`before_prompt`: durable vs ephemeral). Ephemeral
        // notes ride on the next completed request only, then make room for per-step advisories.
        let mut ephemeral_notes: Vec<String> = Vec::new();
        let mut durable_notes: Vec<String> = Vec::new();
        if !continue_existing {
            for m in &self.modules {
                if let Ok(injs) = m.before_prompt(&raw_prompt_for_hooks).await {
                    for inj in injs {
                        let t = inj.text.trim();
                        if t.is_empty() {
                            continue;
                        }
                        if inj.ephemeral {
                            ephemeral_notes.push(t.to_string());
                        } else {
                            durable_notes.push(t.to_string());
                        }
                    }
                }
            }
        }

        // Record user turn and mark Checkpoint C at the user boundary
        if !continue_existing {
            let mut s = self.session.lock().await;
            if s.active_messages().is_empty() && !durable_notes.is_empty() {
                let prefix = durable_notes.join("\n\n");
                let mut combined = Vec::with_capacity(1 + initial_content.len());
                combined.push(ContentBlock::Text { text: prefix });
                combined.extend(initial_content);
                s.push_message(Message::new(Role::User, combined).with_provenance(provenance))?;
            } else {
                for note in durable_notes {
                    s.push_message(Message::system_note(note))?;
                }
                s.push_message(
                    Message::new(Role::User, initial_content).with_provenance(provenance),
                )?;
            }
            s.mark_checkpoint("user_turn")?;
        }

        {
            let mut seg = self.active_segment.lock().await;
            seg.reset();
            seg.sensors.begin_prompt();
        }
        // On a resumed session, emit the one-time `[carnot:meter ...]` note right before the
        // first resumed LLM call so even a tool-free turn sees where the session stands.
        {
            let (eff_cfg, _) = self.effective_config_and_provider().await;
            let due = eff_cfg.modules.sensors
                && self
                    .active_segment
                    .lock()
                    .await
                    .sensors
                    .is_resume_meter_due();
            if due {
                let spent = self.metrics.lock().await.total_usage.cost_usd;
                let ctx_tokens = self.session.lock().await.effective_context_tokens();
                let reading = MeterReading {
                    turn: 0,
                    max_turns: self.config.max_turns,
                    context_tokens: ctx_tokens,
                    context_window: eff_cfg.context_window,
                    cost_usd: spent,
                    max_cost_usd: self.cost_limit_usd(),
                };
                let sensor_notes = {
                    let mut seg = self.active_segment.lock().await;
                    seg.sensors.observe_meter(reading);
                    seg.sensors.take_notes()
                };
                if !sensor_notes.is_empty() {
                    let message = sensor_notes.join("\n");
                    self.events.push(AgentEvent::ModuleAdvisory {
                        signal: "sensors".into(),
                        message: message.clone(),
                    });
                    self.session
                        .lock()
                        .await
                        .push_message(Message::system_note(message))?;
                }
            }
        }
        let mut final_text = String::new();
        let mut halted_reason: Option<String> = None;
        let mut settled_normally = false;
        let mut consecutive_emergency_compactions: u32 = 0;
        let mut consecutive_stream_retries: u32 = 0;
        // The entry id announced for the reply being requested. A retry of the same request
        // (transient stream error, emergency compaction) announces it again, so the id a host
        // bound while the failed attempt streamed is still the one journaled.
        let mut reserved_message_id: Option<String> = None;
        let mut consecutive_max_tokens: u8 = 0;
        let mut consecutive_pause_turns: u8 = 0;
        let mut idle_turn_streak: u32 = 0;
        let mut empty_reply_retries: u8 = 0;
        let mut quota_parks: u8 = 0;
        let mut last_failed_gate_state: Option<([u8; 32], String, u32)> = None;
        // `(cached prefix tokens, request start, rolling TTL)` of the previous request when this
        // one should read at least that prefix back from the provider cache.
        let mut cache_baseline: Option<(u64, u64, u64)>;
        let mut sticky_guard = StickyTurnGuard {
            turn_id: uuid::Uuid::now_v7().to_string(),
            providers: Vec::new(),
        };

        for step in 0..self.config.max_turns {
            if cancel.is_cancelled() {
                return Err(CarnotError::Cancelled);
            }

            self.note_request_start().await;
            let (eff_cfg, active_provider) = self.effective_config_and_provider().await;
            if !sticky_guard
                .providers
                .iter()
                .any(|p| Arc::ptr_eq(p, &active_provider))
            {
                sticky_guard.providers.push(Arc::clone(&active_provider));
            }

            // Proactive cache-warm compaction (provider-grounded token count + persisted cooldown),
            // with late-threshold background handoff prefetching shortly before `trigger`.
            if eff_cfg.modules.compaction {
                let (pre_est, msg_count, turns_since) = {
                    let s = self.session.lock().await;
                    (
                        s.effective_context_tokens(),
                        s.active_messages().len(),
                        s.turns_since_last_compaction(),
                    )
                };
                let trigger = effective_proactive_trigger(&eff_cfg);
                let hard_trigger = hard_compaction_trigger(&eff_cfg);
                let cooldown_ok = proactive_compaction_allowed(
                    turns_since,
                    eff_cfg.compaction_cooldown_turns,
                    pre_est,
                    hard_trigger,
                );
                if trigger > 0 && msg_count >= 10 && cooldown_ok {
                    if pre_est >= trigger {
                        if self
                            .compact_with_mode(CompactionMode::Soft, cancel.clone())
                            .await?
                        {
                            self.active_segment.lock().await.reset();
                        }
                    } else {
                        let _ = self
                            .spawn_compaction_prefetch(
                                &eff_cfg,
                                &active_provider,
                                pre_est,
                                msg_count,
                            )
                            .await;
                    }
                }
            }

            // Optional per-turn effort selector (applied ONLY when effort preserves prompt cache)
            let mut turn_effort = eff_cfg.effort;
            if active_provider.effort_preserves_cache(&eff_cfg.model) {
                for m in &self.modules {
                    if let Ok(Some(selected)) = m.select_effort().await {
                        turn_effort = selected;
                    }
                }
            }

            // BP3 slides to the previous request's tail: that request wrote a cache entry there,
            // so the read point exists even when this turn appends more than 20 lookback positions.
            let previous_tail = self
                .last_prefix_state
                .lock()
                .await
                .as_ref()
                .filter(|p| p.provider == active_provider.name() && p.model == eff_cfg.model)
                .and_then(|p| p.msg_count.checked_sub(1))
                .or(*self.inherited_tail.lock().await);
            let request_start_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64);

            // On providers whose signed thinking blocks bind to the exact preceding prefix
            // (Anthropic 5.x thinking models), dropping an ephemeral note after the model produces
            // a signed thinking reply triggers HTTP 400 on the next request. Persist the note into
            // the append-only session history instead so the wire prefix stays strictly monotonic.
            if !ephemeral_notes.is_empty() && active_provider.thinking_binds_prefix(&eff_cfg.model)
            {
                let note = ephemeral_notes.join("\n\n");
                self.session
                    .lock()
                    .await
                    .push_message(Message::system_note(note))?;
                ephemeral_notes.clear();
            }

            let (req, turn_num, ctx_est) = {
                let s = self.session.lock().await;
                let ctx_est = s.effective_context_tokens();
                let proj = s.project_context_with_tools(tool_search::effective_tools_for_provider(
                    self.tools.specs_ref(),
                    active_provider.supports_native_tool_search(),
                ));
                let mut m = self.metrics.lock().await;
                m.turns += 1;
                m.requests += 1;
                let turn_num = m.turns;
                let req = ProviderRequest {
                    model: eff_cfg.model.clone(),
                    static_system_prompt: proj.static_system_prompt,
                    tools: proj.tools,
                    prefix_hash: proj.prefix_hash,
                    session_id: proj.cache_key_id,
                    diagnosis_session_id: Some(s.session_id.clone()),
                    sticky_turn_id: Some(sticky_guard.turn_id.clone()),
                    checkpoint_index: previous_tail
                        .filter(|&i| i < proj.messages.len())
                        .or(proj.checkpoint_index),
                    messages: proj.messages,
                    cache_ttl: eff_cfg.cache_ttl,
                    effort: turn_effort,
                    max_output_tokens: eff_cfg.max_output_tokens,
                    skip_tail_cache_write: false,
                    disable_tool_use: false,
                    native_web: eff_cfg.native_web.clone(),
                    ephemeral_tail_notes: ephemeral_notes.clone(),
                };
                (req, turn_num, ctx_est)
            };
            let routing_session_id = req
                .diagnosis_session_id
                .clone()
                .unwrap_or_else(|| req.session_id.clone());
            // Live runtime prefix-freeze verification (< 5 µs BLAKE3) over PERSISTED messages.
            // Ephemeral notes travel separately in `req.ephemeral_tail_notes` AFTER all provider
            // cache breakpoints so they never bust prefix cache on Turn 1 or subsequent turns!
            {
                let prov_name = active_provider.name().to_string();
                let static_hash = compute_wire_static_hash(
                    &req.static_system_prompt,
                    &req.tools,
                    &req.native_web,
                );
                let persisted_slice = &req.messages;
                let cached_params = cached_request_params(
                    active_provider.as_ref(),
                    &req.model,
                    req.effort,
                    req.max_output_tokens,
                );
                let mut prev_guard = self.last_prefix_state.lock().await;
                let mut detected_break: Option<(String, String, String)> = None;
                let mut updated_in_place = false;
                let mut next_hasher: Option<(blake3::Hasher, Vec<Weak<Message>>)> = None;
                cache_baseline = None;
                if let Some(ref mut prev) = *prev_guard
                    && prev.provider == prov_name
                    && prev.model == req.model
                {
                    if prev.static_hash != static_hash {
                        detected_break = Some((
                            "static prefix (system/tools/native_web) mutated mid-session".into(),
                            prev.static_hash.clone(),
                            static_hash.clone(),
                        ));
                    } else if prev.cached_params != cached_params {
                        detected_break = Some((
                            "cached request parameters (thinking effort/budget) changed mid-session"
                                .into(),
                            prev.cached_params.clone(),
                            cached_params.clone(),
                        ));
                    } else if persisted_slice.len() < prev.msg_count {
                        detected_break = Some((
                            format!(
                                "conversation history shrank unexpectedly ({} -> {} messages) without compaction",
                                prev.msg_count,
                                persisted_slice.len()
                            ),
                            prev.msg_prefix_hash.clone(),
                            compute_messages_prefix_hash(persisted_slice),
                        ));
                    } else if prefix_arcs_unchanged(
                        &prev.msg_refs,
                        &persisted_slice[..prev.msg_count],
                    ) {
                        // Zero JSON re-serialization of unchanged history: extend the existing
                        // BLAKE3 hasher and `Weak<Message>` vector in place for newly appended turns.
                        if prev.wrote_cache {
                            cache_baseline = Some((
                                prev.cached_prefix_tokens,
                                prev.request_start_ms,
                                prev.rolling_ttl_ms,
                            ));
                        }
                        let tail = &persisted_slice[prev.msg_count..];
                        update_messages_prefix_hasher(&mut prev.msg_hasher, tail);
                        prev.msg_refs.extend(tail.iter().map(Arc::downgrade));
                        prev.msg_count = persisted_slice.len();
                        prev.msg_prefix_hash = prev.msg_hasher.finalize().to_hex().to_string();
                        prev.cached_prefix_tokens = 0;
                        prev.wrote_cache = false;
                        prev.keep_warm_request = None;
                        prev.request_start_ms = request_start_ms;
                        prev.rolling_ttl_ms =
                            active_provider.rolling_cache_ttl_ms(&req.model, req.cache_ttl);
                        updated_in_place = true;
                    } else {
                        let mut reused = blake3::Hasher::new();
                        update_messages_prefix_hasher(
                            &mut reused,
                            &persisted_slice[..prev.msg_count],
                        );
                        let reused_hash = reused.finalize().to_hex().to_string();
                        if reused_hash != prev.msg_prefix_hash {
                            detected_break = Some((
                                format!(
                                    "reused conversation prefix (first {} messages) mutated mid-session",
                                    prev.msg_count
                                ),
                                prev.msg_prefix_hash.clone(),
                                reused_hash,
                            ));
                        }
                        update_messages_prefix_hasher(
                            &mut reused,
                            &persisted_slice[prev.msg_count..],
                        );
                        let refs = persisted_slice.iter().map(Arc::downgrade).collect();
                        next_hasher = Some((reused, refs));
                    }
                    if !updated_in_place && detected_break.is_none() && prev.wrote_cache {
                        cache_baseline = Some((
                            prev.cached_prefix_tokens,
                            prev.request_start_ms,
                            prev.rolling_ttl_ms,
                        ));
                    }
                } else {
                    self.events.push(AgentEvent::PrefixAudit {
                        prefix_hash: static_hash.clone(),
                        stable: true,
                        note: None,
                    });
                }
                if let Some((reason, expected_hash, actual_hash)) = detected_break {
                    self.metrics.lock().await.cache_breaks += 1;
                    tracing::warn!(
                        target: "carnot::cache",
                        turn = turn_num,
                        reason = %reason,
                        expected = %expected_hash,
                        actual = %actual_hash,
                        "unexpected_cache_break_detected"
                    );
                    self.events.push(AgentEvent::CacheBreakDetected {
                        turn: turn_num,
                        reason,
                        expected_hash,
                        actual_hash,
                    });
                }
                if !updated_in_place {
                    let (msg_hasher, msg_refs) = next_hasher.unwrap_or_else(|| {
                        let mut h = blake3::Hasher::new();
                        update_messages_prefix_hasher(&mut h, persisted_slice);
                        let refs = persisted_slice.iter().map(Arc::downgrade).collect();
                        (h, refs)
                    });
                    let msg_prefix_hash = msg_hasher.finalize().to_hex().to_string();
                    *prev_guard = Some(PrefixFingerprint {
                        provider: prov_name,
                        model: req.model.clone(),
                        static_hash,
                        msg_count: persisted_slice.len(),
                        msg_prefix_hash,
                        msg_hasher,
                        msg_refs,
                        cached_params,
                        cached_prefix_tokens: 0,
                        wrote_cache: false,
                        request_start_ms,
                        rolling_ttl_ms: active_provider
                            .rolling_cache_ttl_ms(&req.model, req.cache_ttl),
                        keep_warm_request: None,
                    });
                }
            }

            let expected_uncached_tokens: u64 = req
                .ephemeral_tail_notes
                .iter()
                .map(|n| carnot_core::estimate_text_tokens(n))
                .sum();
            let message_id = reserved_message_id
                .get_or_insert_with(carnot_session::new_entry_id)
                .clone();
            self.events.push(AgentEvent::TurnStart {
                turn: turn_num,
                context_tokens_est: ctx_est,
                message_id: Some(message_id.clone()),
            });

            // Stream provider response, starting gate-verified eager read-only tools mid-stream.
            // Quota parking retries inside the same turn so `max_turns = 1` still executes after waking.
            let mut emergency_compacted = false;
            let mut rx_opt = None;
            loop {
                match active_provider.stream(req.clone(), cancel.clone()).await {
                    Ok(r) => {
                        rx_opt = Some(r);
                        break;
                    }
                    Err(CarnotError::ContextOverflow(_))
                        if self.config.modules.compaction
                            && consecutive_emergency_compactions < 1 =>
                    {
                        consecutive_emergency_compactions += 1;
                        self.compact_with_mode(CompactionMode::EmergencyOverflow, cancel.clone())
                            .await?;
                        self.active_segment.lock().await.reset();
                        emergency_compacted = true;
                        break;
                    }
                    Err(CarnotError::Provider {
                        retryable: true,
                        retry_after_ms: Some(ms),
                        provider,
                        message,
                    }) if quota_parks < MAX_QUOTA_PARKS
                        && quota_park_wait_ms(ms, eff_cfg.quota_park_max_secs).is_some() =>
                    {
                        let wait_ms =
                            quota_park_wait_ms(ms, eff_cfg.quota_park_max_secs).unwrap_or(ms);
                        quota_parks = quota_parks.saturating_add(1);
                        let wait_secs = wait_ms.div_ceil(1_000);
                        let resume_at_ms = now_unix_ms().saturating_add(wait_ms);
                        let park_start = Instant::now();
                        let _ = self.session.lock().await.append_custom(
                            "quota_park",
                            serde_json::json!({
                                "provider": provider,
                                "wait_secs": wait_secs,
                                "resume_at_ms": resume_at_ms,
                                "reason": message,
                            }),
                        );
                        self.events.push(AgentEvent::QuotaParked {
                            provider: provider.clone(),
                            wait_secs,
                            resume_at_ms,
                            reason: message,
                        });
                        tokio::select! {
                            () = cancel.cancelled() => return Err(CarnotError::Cancelled),
                            () = tokio::time::sleep(std::time::Duration::from_millis(wait_ms)) => {}
                        }
                        let waited_secs = park_start.elapsed().as_secs();
                        self.events.push(AgentEvent::QuotaResumed {
                            provider,
                            waited_secs,
                        });
                    }
                    Err(e) => return Err(e),
                }
            }
            if emergency_compacted {
                continue;
            }
            let Some(mut rx) = rx_opt else {
                continue;
            };

            let mut eager_launches: HashMap<String, EagerLaunch> = HashMap::new();
            let mut seen_stream_effects: Vec<ToolEffects> = Vec::new();
            let mut assistant_msg = Message::assistant_text("");
            let mut usage = Usage::default();
            let mut stop_reason = StopReason::EndTurn;
            let mut rate_limits = Vec::new();
            let mut stream_err: Option<(String, bool)> = None;
            let mut stream_overflow: Option<String> = None;

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::TextDelta(delta) => {
                        self.events.push(AgentEvent::TextDelta { delta });
                    }
                    StreamEvent::ThinkingDelta(delta) => {
                        self.events.push(AgentEvent::ThinkingDelta { delta });
                    }
                    StreamEvent::ToolCallReady {
                        id,
                        name,
                        input,
                        invalid_json,
                    } => {
                        let tool_opt = self.tools.get(&name);
                        let raw_eff = tool_opt
                            .as_ref()
                            .map_or_else(ToolEffects::serial, |t| t.effects(&input));

                        // Never block SSE stream draining on interactive human permission prompts;
                        // when a PermissionBroker is attached, defer gating & execution to Stage 1.
                        let has_interactive_broker = self.permission_broker.lock().await.is_some();
                        let can_eager = self.config.modules.eager_read
                            && !has_interactive_broker
                            && invalid_json.is_none()
                            && raw_eff.is_eager_safe()
                            && seen_stream_effects
                                .iter()
                                .all(|e| !e.conflicts_with(&raw_eff));

                        if can_eager {
                            if let Some(tool) = tool_opt {
                                // Run unified gate (unwrapping CallDeferredTool identically to Stage 1)
                                // BEFORE launching eager execution!
                                let (eff_input, denied) =
                                    self.gate_tool_call(&id, &name, &input).await;
                                let eff = tool.effects(&eff_input);
                                let still_safe = denied.is_none()
                                    && eff.is_eager_safe()
                                    && seen_stream_effects.iter().all(|e| !e.conflicts_with(&eff));
                                let handle = if still_safe {
                                    self.events.push(AgentEvent::ToolStart {
                                        call_id: id.clone(),
                                        tool: name.clone(),
                                        eager: true,
                                        input: eff_input.clone(),
                                    });
                                    self.metrics.lock().await.eager_tools_started += 1;
                                    let c = cancel.clone();
                                    let cid_exec = id.clone();
                                    let inp_exec = eff_input.clone();
                                    let (progress, progress_closed) =
                                        self.make_progress_sink(id.clone());
                                    Some(tokio::spawn(async move {
                                        let t0 = Instant::now();
                                        let out = tool
                                            .execute_with_progress(
                                                &cid_exec,
                                                inp_exec,
                                                c,
                                                Some(progress),
                                            )
                                            .await
                                            .unwrap_or_else(|e| {
                                                ToolOutput::err_text(e.to_string())
                                            });
                                        progress_closed
                                            .store(true, std::sync::atomic::Ordering::Release);
                                        (out, t0.elapsed().as_millis() as u64)
                                    }))
                                } else {
                                    None
                                };
                                seen_stream_effects.push(eff.clone());
                                eager_launches.insert(
                                    id,
                                    EagerLaunch {
                                        effects: eff,
                                        effective_input: eff_input,
                                        denied,
                                        handle,
                                    },
                                );
                            }
                        } else {
                            seen_stream_effects.push(raw_eff);
                        }
                    }
                    StreamEvent::Done {
                        message,
                        usage: u,
                        stop_reason: sr,
                        rate_limits: rl,
                    } => {
                        assistant_msg = message;
                        usage = u;
                        stop_reason = sr;
                        rate_limits = rl;
                    }
                    StreamEvent::Error { message, retryable } => {
                        stream_err = Some((message, retryable));
                    }
                    StreamEvent::ContextOverflow(message) => {
                        stream_overflow = Some(message);
                    }
                }
            }

            if let Some(ov_msg) = stream_overflow {
                self.discard_eager_launches(eager_launches);
                if self.config.modules.compaction && consecutive_emergency_compactions < 1 {
                    consecutive_emergency_compactions += 1;
                    self.compact_with_mode(CompactionMode::EmergencyOverflow, cancel.clone())
                        .await?;
                    self.active_segment.lock().await.reset();
                    continue;
                }
                return Err(CarnotError::ContextOverflow(ov_msg));
            }

            if let Some((err, retryable)) = stream_err {
                self.discard_eager_launches(eager_launches);
                if retryable && consecutive_stream_retries < 5 {
                    consecutive_stream_retries += 1;
                    let delay = std::time::Duration::from_secs(
                        (1u64 << (consecutive_stream_retries - 1)).min(16),
                    );
                    tracing::warn!(
                        provider = %active_provider.name(),
                        attempt = consecutive_stream_retries,
                        delay_ms = delay.as_millis() as u64,
                        error = %err,
                        "retrying transient mid-stream provider error"
                    );
                    tokio::select! {
                        () = cancel.cancelled() => return Err(CarnotError::Cancelled),
                        () = tokio::time::sleep(delay) => {}
                    }
                    continue;
                }
                return Err(CarnotError::Provider {
                    provider: active_provider.name().into(),
                    message: err,
                    retryable,
                    retry_after_ms: None,
                });
            }
            consecutive_stream_retries = 0;

            // Context window overflow reported as stop_reason OR silent overflow (empty reply with
            // usage > window or zero-output MaxTokens at >= 99% window) -> account billed usage,
            // abort eager launches, and compact at most once before retrying.
            let has_useful_output = !assistant_msg.text_concat().trim().is_empty()
                || assistant_msg
                    .content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::ToolUse { .. }));
            if (stop_reason == StopReason::ContextWindowExceeded
                || is_silent_context_overflow(
                    &usage,
                    stop_reason,
                    eff_cfg.context_window,
                    has_useful_output,
                ))
                && self.config.modules.compaction
                && consecutive_emergency_compactions < 1
            {
                self.discard_eager_launches(eager_launches);
                {
                    let mut m = self.metrics.lock().await;
                    m.total_usage.add_assign(&usage);
                    add_cost_micros(&self.total_cost_micros, usage.cost_usd);
                }
                self.events.push(AgentEvent::UsageRecorded {
                    turn: turn_num,
                    usage: usage.clone(),
                    rate_limits,
                });
                self.session.lock().await.record_usage(turn_num, usage)?;
                consecutive_emergency_compactions += 1;
                self.compact_with_mode(CompactionMode::EmergencyOverflow, cancel.clone())
                    .await?;
                self.active_segment.lock().await.reset();
                continue;
            }
            consecutive_emergency_compactions = 0;

            // Record usage, context AUC, and structured cache telemetry.
            {
                let mut prev_ctx = self.last_prompt_context_tokens.lock().await;
                let mut m = self.metrics.lock().await;
                let turn_ctx_tokens = usage.total_context_tokens();
                if let Some(prev) = *prev_ctx {
                    m.record_prefix_retention(prev, usage.cache_read_tokens);
                }
                *prev_ctx = Some(turn_ctx_tokens);
                m.context_auc_tokens += turn_ctx_tokens;
                if usage.cache_read_tokens > 0 {
                    m.prefix_cache_hits += 1;
                } else {
                    m.prefix_cache_misses += 1;
                }
                m.total_usage.add_assign(&usage);
                add_cost_micros(&self.total_cost_micros, usage.cost_usd);
                tracing::info!(
                    target: "carnot::cache",
                    turn = turn_num,
                    model = %eff_cfg.model,
                    cache_read = usage.cache_read_tokens,
                    cache_write_5m = usage.cache_write_5m_tokens,
                    cache_write_1h = usage.cache_write_1h_tokens,
                    uncached_input = usage.input_tokens,
                    output = usage.output_tokens,
                    cost_usd = usage.cost_usd,
                    cum_hit_rate = m.cache_hit_rate(),
                    prefix_retention = m.prefix_retention_rate(),
                    "turn_usage"
                );
            }
            self.check_cache_integrity(
                turn_num,
                &usage,
                cache_baseline,
                request_start_ms,
                expected_uncached_tokens,
                active_provider.uses_explicit_cache_breakpoints(&eff_cfg.model),
            )
            .await;
            if let Some(fp) = self.last_prefix_state.lock().await.as_mut() {
                fp.rolling_ttl_ms = active_provider.rolling_cache_ttl_ms_for_session(
                    &routing_session_id,
                    &eff_cfg.model,
                    eff_cfg.cache_ttl,
                );
                // Reuse the retry copy only after failover has settled. A refresh excludes
                // the sticky turn and transient notes beyond the last cache breakpoint.
                fp.keep_warm_request = if eff_cfg.keep_warm_cache && fp.cached_prefix_tokens > 0 {
                    let mut refresh = req;
                    refresh.sticky_turn_id = None;
                    refresh.ephemeral_tail_notes.clear();
                    active_provider.can_keep_warm(&refresh).then_some(refresh)
                } else {
                    None
                };
            }
            ephemeral_notes.clear();
            *self.inherited_tail.lock().await = None;
            {
                let mut s = self.session.lock().await;
                s.record_usage(turn_num, usage.clone())?;
                // Avoid persisting an empty `content: []` assistant message when a provider
                // triggers an immediate 0-token refusal classifier; usage and TurnEnd are still
                // recorded so the session remains cleanly resumable.
                if !(stop_reason == StopReason::Refusal && assistant_msg.content.is_empty()) {
                    s.push_message_with_id(assistant_msg.clone(), message_id)?;
                }
            }
            reserved_message_id = None;
            self.events.push(AgentEvent::UsageRecorded {
                turn: turn_num,
                usage,
                rate_limits,
            });

            let last_text = assistant_msg.text_concat();
            if !last_text.trim().is_empty() {
                final_text = last_text.clone();
                empty_reply_retries = 0;
            }

            // Never execute partial/truncated tool calls on MaxTokens or Refusal — AND pair any
            // truncated `tool_use` blocks with `is_error` `tool_result`s so the session stays valid.
            if matches!(stop_reason, StopReason::MaxTokens | StopReason::Refusal) {
                self.discard_eager_launches(eager_launches);
                let mut recovery_blocks: Vec<ContentBlock> = assistant_msg
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::ToolUse { id, name, .. } => Some(ContentBlock::ToolResult {
                            tool_use_id: id.clone(),
                            content: vec![ToolResultBlock::text(format!(
                                "Tool `{name}` was not executed because assistant response stopped with {stop_reason:?}."
                            ))],
                            is_error: true,
                        }),
                        _ => None,
                    })
                    .collect();

                // Enforce cost guardrails BEFORE MaxTokens continuation so caps can never be bypassed
                let spent_now = self.metrics.lock().await.total_usage.cost_usd;
                let cost_exceeded = self
                    .config
                    .max_cost_usd
                    .is_some_and(|limit| spent_now >= limit)
                    || (self.config.subagent_depth > 0
                        && spent_now >= self.config.subagent_max_cost_usd);

                if stop_reason == StopReason::MaxTokens
                    && !cost_exceeded
                    && !is_repetition_dominated(&last_text)
                    && consecutive_max_tokens < self.config.max_tokens_continuations
                {
                    consecutive_max_tokens += 1;
                    recovery_blocks.push(ContentBlock::Text {
                        text: MAX_TOKENS_NUDGE.into(),
                    });
                    self.session.lock().await.push_message(Message {
                        role: Role::User,
                        provenance: carnot_core::PromptProvenance::Directive,
                        content: recovery_blocks,
                    })?;
                    self.events.push(AgentEvent::TurnEnd {
                        turn: turn_num,
                        stop_reason,
                    });
                    continue;
                }

                if !recovery_blocks.is_empty() {
                    self.session.lock().await.push_message(Message {
                        role: Role::User,
                        provenance: carnot_core::PromptProvenance::Directive,
                        content: recovery_blocks,
                    })?;
                }
                self.events.push(AgentEvent::TurnEnd {
                    turn: turn_num,
                    stop_reason,
                });
                halted_reason = Some(format!("stopped: {stop_reason:?}"));
                break;
            }
            consecutive_max_tokens = 0;

            // Extract tool calls (preserving invalid_json flag!)
            let tool_calls: Vec<(String, String, serde_json::Value, Option<String>)> =
                assistant_msg
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            invalid_json,
                            ..
                        } => Some((
                            id.clone(),
                            name.clone(),
                            input.clone(),
                            invalid_json.clone(),
                        )),
                        _ => None,
                    })
                    .collect();

            let had_tools = !tool_calls.is_empty();
            let has_opaque_server_call = assistant_msg.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::Opaque { raw, .. }
                        if matches!(
                            raw.get("type").and_then(serde_json::Value::as_str),
                            Some("server_tool_use" | "mcp_tool_use")
                        )
                )
            });
            // A `Compact` call alone in its turn (and still registered — not excluded via
            // `excluded_tools`, nor sharing the turn with an Anthropic server tool call) is run
            // by the loop itself because it rewrites the session.
            let compact_registered = self.tools.get(crate::COMPACT_TOOL_NAME).is_some();
            let sole_compact = eff_cfg.modules.compaction
                && compact_registered
                && !has_opaque_server_call
                && matches!(
                    tool_calls.as_slice(),
                    [(_, name, input, None)]
                        if compact_call_input(name, input).is_some()
                            && (name == crate::COMPACT_TOOL_NAME
                                || self.tools.get(crate::tool_search::CALL_DEFERRED_TOOL_NAME).is_some())
                );
            let mut compacted_by_model = false;
            if sole_compact {
                self.discard_eager_launches(eager_launches);
                let (call_id, tool_name, raw_input, _) = &tool_calls[0];
                compacted_by_model = self
                    .execute_compact_call(call_id, tool_name, raw_input, &eff_cfg)
                    .await?;
            } else if had_tools {
                let (wrote, unknown_effects) = self.classify_turn_effects(&tool_calls);
                self.execute_turn_tool_calls(turn_num, tool_calls, eager_launches, &cancel)
                    .await?;
                self.active_segment
                    .lock()
                    .await
                    .sensors
                    .observe_turn(wrote, unknown_effects);
            } else {
                self.discard_eager_launches(eager_launches);
            }

            self.events.push(AgentEvent::TurnEnd {
                turn: turn_num,
                stop_reason,
            });

            // Server-side `PauseTurn` cap & idle streak tracking.
            // Note: we evaluate turn-boundary hooks BEFORE tripping the idle circuit breaker so a
            // GoalModule can still verify a passing fix (or SubagentModule deliver a ready worker
            // report) on the 3rd no-tool turn; empty-reply retries are provider glitches, not idle.
            let mut should_halt = false;
            let is_empty_reply_retry = !had_tools
                && stop_reason == StopReason::EndTurn
                && last_text.trim().is_empty()
                && empty_reply_retries < MAX_EMPTY_REPLY_RETRIES;
            if stop_reason == StopReason::PauseTurn {
                consecutive_pause_turns = consecutive_pause_turns.saturating_add(1);
                if consecutive_pause_turns > 8 {
                    halted_reason = Some(format!(
                        "server pause_turn cap reached ({consecutive_pause_turns} consecutive continuations)"
                    ));
                    should_halt = true;
                }
            } else {
                consecutive_pause_turns = 0;
                if had_tools {
                    idle_turn_streak = 0;
                } else if !is_empty_reply_retry {
                    idle_turn_streak += 1;
                }
            }

            // Reactive post-turn wake-up for yielded background `Bash` jobs: when the model
            // stops calling tools while yielded non-detached jobs are still running (or already
            // finished without being collected) and another turn remains in budget, wait
            // reactively with `KeepWarmGuard` and deliver a single batched untrusted user-role
            // `<harness_notice kind="bash-done">` before firing boundary/gate checks.
            let spent_before_wake = self.metrics.lock().await.total_usage.cost_usd;
            let budget_exhausted = self
                .cost_limit_usd()
                .is_some_and(|limit| spent_before_wake >= limit);
            if !should_halt
                && !budget_exhausted
                && step + 1 < self.config.max_turns
                && !had_tools
                && !is_empty_reply_retry
                && stop_reason != StopReason::PauseTurn
                && eff_cfg.bash_wake_wait_ms > 0
                && !self.has_pending_steers().await
                && self.tools.job_registry.has_wakeable_jobs()
            {
                // Reserve the final remaining turn for `bash-done` and honor
                // `idle_turn_circuit_breaker` on silent runs so periodic `bash-running` heartbeats
                // can never exhaust `max_turns` or spin past the idle cap before a job exits.
                let within_idle_budget = self.config.idle_turn_circuit_breaker == 0
                    || idle_turn_streak < self.config.idle_turn_circuit_breaker;
                let allow_running_checkin = step + 2 < self.config.max_turns && within_idle_budget;
                let (wake_signal, has_progress, wake_notices) = self
                    .wait_and_drain_bash_wakeups(&eff_cfg, &cancel, allow_running_checkin)
                    .await?;
                if !wake_notices.is_empty() {
                    let combined = wake_notices.join("\n\n");
                    // Deliver as `Role::User` (never `Role::System` / OpenAI `developer`) so
                    // untrusted command stdout/stderr never gains system/developer authority.
                    // `is_harness_text` still excludes `<harness_notice ...>` from Tier-0 anchors.
                    self.session
                        .lock()
                        .await
                        .push_message(Message::user_text(combined.clone()))?;
                    self.events.push(AgentEvent::ModuleAdvisory {
                        signal: wake_signal.into(),
                        message: combined,
                    });
                    let spent_after_wake = self.metrics.lock().await.total_usage.cost_usd;
                    if let Some(limit) = self.cost_limit_usd()
                        && spent_after_wake >= limit
                    {
                        let kind = if self.config.subagent_depth > 0 {
                            "subagent"
                        } else {
                            "session"
                        };
                        halted_reason = Some(format!(
                            "{kind} cost budget reached (${spent_after_wake:.4} >= ${limit:.2})"
                        ));
                        break;
                    }
                    if wake_signal == "bash_done" || has_progress {
                        idle_turn_streak = 0;
                    }
                    continue;
                }
            }

            // Evaluate turn-boundary module hooks (skip only when halted or retrying an empty reply).
            let mut boundary_resume = false;
            if !should_halt && !is_empty_reply_retry && !self.modules.is_empty() {
                let total_ctx_est = self.session.lock().await.effective_context_tokens();
                let seg_snap = self.active_segment.lock().await.clone();
                let snap = TurnBoundarySnapshot {
                    turn_index: turn_num,
                    stop_reason,
                    total_context_tokens: total_ctx_est,
                    had_edit_in_segment: seg_snap.had_edit,
                    had_tool_call_in_turn: had_tools,
                    files_read_in_segment: seg_snap.files_read,
                    files_edited_in_segment: seg_snap.files_edited,
                    handles_created_in_segment: seg_snap.handles_created,
                    last_assistant_text: last_text.clone(),
                    failed_attempts_summary: seg_snap.failed_attempts,
                };

                for m in &self.modules {
                    match m.on_turn_boundary(&snap).await? {
                        BoundaryAction::Continue => {}
                        BoundaryAction::AppendAdvisory { signal, message } => {
                            self.session
                                .lock()
                                .await
                                .push_message(Message::system_note(message.clone()))?;
                            self.events
                                .push(AgentEvent::ModuleAdvisory { signal, message });
                        }
                        BoundaryAction::AppendEphemeralAdvisory { signal, message } => {
                            ephemeral_notes.push(message.clone());
                            self.events
                                .push(AgentEvent::ModuleAdvisory { signal, message });
                        }
                        BoundaryAction::ContinueRun { signal, message } => {
                            let note = if message.trim().is_empty() {
                                "Continue working on the remaining tasks.".to_string()
                            } else {
                                message
                            };
                            self.session
                                .lock()
                                .await
                                .push_message(Message::system_note(note.clone()))?;
                            self.events.push(AgentEvent::ModuleAdvisory {
                                signal,
                                message: note,
                            });
                            boundary_resume = true;
                        }
                        BoundaryAction::Halt { reason } => {
                            halted_reason = Some(reason);
                            should_halt = true;
                            break;
                        }
                    }
                }
            }

            // Enforce cost budget guardrails (includes cache writes — root CI cap + subagent cap!)
            let spent = self.metrics.lock().await.total_usage.cost_usd;
            if let Some(limit) = self.config.max_cost_usd
                && spent >= limit
            {
                halted_reason = Some(format!(
                    "session cost budget reached (${spent:.4} >= ${limit:.2})"
                ));
                break;
            }
            if self.config.subagent_depth > 0 && spent >= self.config.subagent_max_cost_usd {
                halted_reason = Some(format!(
                    "subagent cost budget reached (${spent:.4} >= ${:.2})",
                    self.config.subagent_max_cost_usd
                ));
                break;
            }

            if should_halt {
                break;
            }

            if had_tools {
                empty_reply_retries = 0;
                // Flush any untrusted/internal system notes queued by `on_turn_boundary`
                // (e.g. worker inbox messages) so the next LLM turn sees them immediately.
                let mut notes: Vec<String> = {
                    let mut q = self.pending_system_notes.lock().await;
                    std::mem::take(&mut *q)
                };
                // Sensor notes are persisted like any other message: a note removed later
                // would change the prefix a signed thinking block was produced against.
                if eff_cfg.modules.sensors && !compacted_by_model {
                    let reading = MeterReading {
                        turn: step + 1,
                        max_turns: self.config.max_turns,
                        context_tokens: self.session.lock().await.effective_context_tokens(),
                        context_window: eff_cfg.context_window,
                        cost_usd: spent,
                        max_cost_usd: self.cost_limit_usd(),
                    };
                    let sensor_notes = {
                        let mut seg = self.active_segment.lock().await;
                        seg.sensors.observe_meter(reading);
                        seg.sensors.take_notes()
                    };
                    if !sensor_notes.is_empty() {
                        let message = sensor_notes.join("\n");
                        self.events.push(AgentEvent::ModuleAdvisory {
                            signal: "sensors".into(),
                            message: message.clone(),
                        });
                        notes.push(message);
                    }
                }
                if !notes.is_empty() {
                    self.session
                        .lock()
                        .await
                        .push_message(Message::system_note(notes.join("\n\n")))?;
                }
            } else {
                // Anthropic server-side `pause_turn` continues without counting as idle.
                if stop_reason == StopReason::PauseTurn {
                    idle_turn_streak = 0;
                    continue;
                }

                // Silent empty-reply guard: checks the CURRENT turn's `last_text` (not a prior
                // turn's `final_text`), retries up to 3 times, and compacts once before retry #2
                // on dense contexts (>= min(window/2, 200k)).
                if is_empty_reply_retry {
                    empty_reply_retries += 1;
                    if empty_reply_retries == 2 && eff_cfg.modules.compaction {
                        let ctx_now = self.session.lock().await.effective_context_tokens();
                        let dense_threshold = (eff_cfg.context_window / 2).min(200_000);
                        if dense_threshold > 0 && ctx_now >= dense_threshold {
                            self.compact_with_mode(
                                CompactionMode::EmergencyOverflow,
                                cancel.clone(),
                            )
                            .await?;
                            self.active_segment.lock().await.reset();
                        }
                    }
                    self.session
                        .lock()
                        .await
                        .push_message(Message::user_text(EMPTY_REPLY_NUDGE))?;
                    continue;
                }

                // Deliver queued human steers and/or internal system notes (e.g. SubagentModule
                // worker reports) BEFORE tripping the idle circuit breaker.
                let steers: Vec<String> = {
                    let mut q = self.pending_steers.lock().await;
                    std::mem::take(&mut *q)
                };
                let notes: Vec<String> = {
                    let mut q = self.pending_system_notes.lock().await;
                    std::mem::take(&mut *q)
                };
                if !steers.is_empty() || !notes.is_empty() {
                    idle_turn_streak = 0;
                    if !steers.is_empty() {
                        {
                            let mut followups = self.user_instructions.lock().await;
                            for st in &steers {
                                pin_followup(&mut followups, st);
                            }
                        }
                        // One block per steer so resume re-pins them exactly as captured here.
                        self.session.lock().await.push_message(Message {
                            role: Role::User,
                            provenance: carnot_core::PromptProvenance::Directive,
                            content: steers
                                .iter()
                                .map(|st| ContentBlock::Text {
                                    text: format!("{USER_STEER_TAG}\n{st}"),
                                })
                                .collect(),
                        })?;
                    }
                    if !notes.is_empty() {
                        self.session
                            .lock()
                            .await
                            .push_message(Message::system_note(notes.join("\n\n")))?;
                    }
                    continue;
                }

                // Enforce idle-turn circuit breaker before continuing an autonomous/module loop.
                if boundary_resume {
                    if self.config.idle_turn_circuit_breaker > 0
                        && idle_turn_streak >= self.config.idle_turn_circuit_breaker
                    {
                        halted_reason = Some(format!(
                            "idle circuit breaker triggered ({idle_turn_streak} consecutive turns without tool calls)"
                        ));
                        break;
                    }
                    continue;
                }

                // Check autonomous quality gates if configured (short-circuiting unchanged workspaces)
                if !self.config.autonomous_gates.is_empty() {
                    let gate_outcome = {
                        let _keep_warm = self.spawn_keep_warm_guard().await;
                        self.run_autonomous_gates(&cancel, &mut last_failed_gate_state)
                            .await?
                    };
                    match gate_outcome {
                        crate::turn_tools::AutonomousGateOutcome::Passed => {}
                        crate::turn_tools::AutonomousGateOutcome::Continue(fail_msg) => {
                            if self.config.idle_turn_circuit_breaker > 0
                                && idle_turn_streak >= self.config.idle_turn_circuit_breaker
                            {
                                halted_reason = Some(format!(
                                    "idle circuit breaker triggered ({idle_turn_streak} consecutive turns without tool calls)"
                                ));
                                break;
                            }
                            self.session
                                .lock()
                                .await
                                .push_message(Message::user_text(fail_msg))?;
                            continue;
                        }
                        crate::turn_tools::AutonomousGateOutcome::Halt(reason) => {
                            halted_reason = Some(reason);
                            break;
                        }
                    }
                }

                // One nudge per prompt when the model stops on edits its last check does not
                // cover; a second identical stop settles the run.
                let state_note = if stop_reason == StopReason::EndTurn {
                    self.active_segment.lock().await.sensors.take_state_note()
                } else {
                    None
                };
                if let Some(note) = state_note {
                    idle_turn_streak = 0;
                    self.session
                        .lock()
                        .await
                        .push_message(Message::system_note(note.clone()))?;
                    self.events.push(AgentEvent::ModuleAdvisory {
                        signal: "sensors".into(),
                        message: note,
                    });
                    continue;
                }

                // Deliver next queued post-turn follow-up prompt (FIFO) only after current turn settled
                let next_followup = self.pending_follow_ups.lock().await.pop_front();
                if let Some((followup, followup_prov)) = next_followup {
                    if !followup_prov.is_notice() {
                        pin_followup(&mut *self.user_instructions.lock().await, &followup);
                    }
                    {
                        let mut s = self.session.lock().await;
                        s.push_message(
                            Message::user_text(followup).with_provenance(followup_prov),
                        )?;
                        s.mark_checkpoint("user_followup")?;
                    }
                    self.active_segment.lock().await.sensors.begin_prompt();
                    continue;
                }

                settled_normally = true;
                break;
            }
        }

        if !settled_normally && halted_reason.is_none() {
            halted_reason = Some(format!("max_turns reached ({})", self.config.max_turns));
        }

        let metrics = self.metrics.lock().await.clone();
        self.events.push(AgentEvent::RunSettled {
            final_text: final_text.clone(),
            metrics: metrics.clone(),
        });
        Ok(RunOutcome {
            final_text,
            metrics,
            halted_reason,
        })
    }

    /// Reactively waits for yielded background `Bash` jobs (0% CPU, keeping the KV-cache warm via
    /// `KeepWarmGuard`), coalesces simultaneous completions inside `bash_wake_batch_ms`, and
    /// formats each completed job into a closed `<harness_notice kind="bash-done">` block.
    ///
    /// If `bash_wake_wait_ms` elapses while non-detached jobs are still running (and no human
    /// steer interrupted the wait), emits `<harness_notice kind="bash-running">` check-ins with
    /// any new complete-line output delta when `allow_running_checkin` is true; when only the
    /// final turn remains (`!allow_running_checkin`), continues waiting with `KeepWarmGuard` so
    /// the last turn is reserved for `bash-done`.
    async fn wait_and_drain_bash_wakeups(
        &self,
        eff_cfg: &carnot_core::CarnotConfig,
        cancel: &CancellationToken,
        allow_running_checkin: bool,
    ) -> Result<(&'static str, bool, Vec<String>)> {
        use std::time::Duration;

        let jobs = &self.tools.job_registry;
        let job_notify = jobs.notify();
        let steer_notify = self.steer_notify();
        let mut steer_interrupted = false;

        if !jobs.has_completed_unconsumed() && jobs.has_pending_wake_jobs() {
            let keep_warm = self.spawn_keep_warm_guard().await;
            let wait_deadline = allow_running_checkin
                .then(|| Instant::now() + Duration::from_millis(eff_cfg.bash_wake_wait_ms));
            while !jobs.has_completed_unconsumed() && jobs.has_pending_wake_jobs() {
                if self.has_pending_steers().await {
                    steer_interrupted = true;
                    break;
                }
                let remaining = wait_deadline.map(|d| d.saturating_duration_since(Instant::now()));
                if remaining.is_some_and(|r| r.is_zero()) {
                    break;
                }
                let job_notified = job_notify.notified();
                let steer_notified = steer_notify.notified();
                tokio::pin!(job_notified);
                tokio::pin!(steer_notified);
                // Enable waiters BEFORE re-checking conditions so fast exits cannot slip through.
                job_notified.as_mut().enable();
                steer_notified.as_mut().enable();
                if self.has_pending_steers().await {
                    steer_interrupted = true;
                    break;
                }
                if jobs.has_completed_unconsumed() || !jobs.has_pending_wake_jobs() {
                    break;
                }
                match remaining {
                    Some(rem) => {
                        tokio::select! {
                            biased;
                            () = cancel.cancelled() => {
                                if let Some(guard) = keep_warm {
                                    guard.stop().await;
                                }
                                return Err(CarnotError::Cancelled);
                            }
                            () = steer_notified => {
                                steer_interrupted = true;
                                break;
                            }
                            () = job_notified => {}
                            () = tokio::time::sleep(rem) => break,
                        }
                    }
                    None => {
                        tokio::select! {
                            biased;
                            () = cancel.cancelled() => {
                                if let Some(guard) = keep_warm {
                                    guard.stop().await;
                                }
                                return Err(CarnotError::Cancelled);
                            }
                            () = steer_notified => {
                                steer_interrupted = true;
                                break;
                            }
                            () = job_notified => {}
                        }
                    }
                }
            }
            // Wait for any in-flight keep-warm ping to finish recording its cost before the caller
            // checks `cost_limit_usd()` and decides whether to start the next turn.
            if let Some(guard) = keep_warm {
                guard.stop().await;
            }
            if steer_interrupted {
                return Ok(("bash_done", false, Vec::new()));
            }
        }

        // Short coalescing window when sibling jobs are still running so a wave of simultaneous
        // completions wakes the model once instead of burning N separate LLM turns.
        if jobs.has_completed_unconsumed()
            && jobs.has_pending_wake_jobs()
            && eff_cfg.bash_wake_batch_ms > 0
            && !self.has_pending_steers().await
        {
            let deadline = Instant::now() + Duration::from_millis(eff_cfg.bash_wake_batch_ms);
            while jobs.has_pending_wake_jobs() && !self.has_pending_steers().await {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let job_notified = job_notify.notified();
                let steer_notified = steer_notify.notified();
                tokio::pin!(job_notified);
                tokio::pin!(steer_notified);
                job_notified.as_mut().enable();
                steer_notified.as_mut().enable();
                if !jobs.has_pending_wake_jobs() || self.has_pending_steers().await {
                    break;
                }
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => return Err(CarnotError::Cancelled),
                    () = steer_notified => break,
                    () = job_notified => {}
                    () = tokio::time::sleep(remaining) => break,
                }
            }
        }

        let completed = jobs.take_completed_unconsumed();
        if !completed.is_empty() {
            let mut notices = Vec::with_capacity(completed.len());
            for done in completed {
                let formatted = self.tools.format_completed_bash_job(&done)?;
                let safe = neutralize_harness_markers(&formatted);
                notices.push(format!(
                    "<harness_notice kind=\"bash-done\" untrusted=\"true\" job=\"{}\" exit=\"{}\" duration_s=\"{:.2}\">\n{safe}\n</harness_notice>",
                    done.job_id, done.exit_code, done.elapsed_s
                ));
            }
            return Ok(("bash_done", true, notices));
        }

        if allow_running_checkin && !steer_interrupted && !self.has_pending_steers().await {
            let running = jobs.snapshot_pending_wake_jobs();
            if !running.is_empty() {
                let has_progress = running.iter().any(|j| !j.delta_raw.is_empty());
                let mut notices = Vec::with_capacity(running.len());
                for job in running {
                    let formatted = self.tools.format_running_bash_job(&job)?;
                    let safe = neutralize_harness_markers(&formatted);
                    notices.push(format!(
                        "<harness_notice kind=\"bash-running\" untrusted=\"true\" job=\"{}\" elapsed_s=\"{:.2}\">\n{safe}\n</harness_notice>",
                        job.job_id, job.elapsed_s
                    ));
                }
                return Ok(("bash_running", has_progress, notices));
            }
            // Close the microsecond race where a job exited between `take_completed_unconsumed`
            // and `snapshot_pending_wake_jobs`.
            let late_completed = jobs.take_completed_unconsumed();
            if !late_completed.is_empty() {
                let mut notices = Vec::with_capacity(late_completed.len());
                for done in late_completed {
                    let formatted = self.tools.format_completed_bash_job(&done)?;
                    let safe = neutralize_harness_markers(&formatted);
                    notices.push(format!(
                        "<harness_notice kind=\"bash-done\" untrusted=\"true\" job=\"{}\" exit=\"{}\" duration_s=\"{:.2}\">\n{safe}\n</harness_notice>",
                        done.job_id, done.exit_code, done.elapsed_s
                    ));
                }
                return Ok(("bash_done", true, notices));
            }
        }

        Ok(("bash_done", false, Vec::new()))
    }

    /// Compares the provider-reported cache usage with what the previous request left cached
    /// (arXiv:2612.11850 two-number check): a short read inside the TTL means the server lost or
    /// never matched the previous entry; uncached input beyond the ephemeral notes means part of
    /// the persisted conversation sat after the last breakpoint.
    async fn check_cache_integrity(
        &self,
        turn: u64,
        usage: &Usage,
        baseline: Option<(u64, u64, u64)>,
        request_start_ms: u64,
        expected_uncached_tokens: u64,
        uses_explicit_breakpoints: bool,
    ) {
        let wrote_cache = usage.cache_write_5m_tokens + usage.cache_write_1h_tokens > 0;
        let cached_prefix =
            usage.cache_read_tokens + usage.cache_write_5m_tokens + usage.cache_write_1h_tokens;
        if let Some(fp) = self.last_prefix_state.lock().await.as_mut() {
            fp.cached_prefix_tokens = cached_prefix;
            fp.wrote_cache = wrote_cache;
        }
        if let Some((expected, prev_start_ms, prev_ttl_ms)) = baseline
            && request_start_ms.saturating_sub(prev_start_ms) < prev_ttl_ms * 9 / 10
            && expected.saturating_sub(usage.cache_read_tokens) > (expected / 20).max(512)
        {
            self.metrics.lock().await.server_cache_shortfalls += 1;
            tracing::warn!(
                target: "carnot::cache",
                turn,
                expected_cached = expected,
                cache_read = usage.cache_read_tokens,
                "server_cache_shortfall"
            );
            self.events.push(AgentEvent::CacheShortfallDetected {
                turn,
                expected_cached_tokens: expected,
                cache_read_tokens: usage.cache_read_tokens,
            });
        }
        if uses_explicit_breakpoints
            && wrote_cache
            && usage.input_tokens > expected_uncached_tokens + 256
        {
            self.metrics.lock().await.uncached_tail_warnings += 1;
            tracing::warn!(
                target: "carnot::cache",
                turn,
                uncached_input = usage.input_tokens,
                expected_uncached = expected_uncached_tokens,
                "uncached_tail"
            );
            self.events.push(AgentEvent::UncachedTailDetected {
                turn,
                uncached_input_tokens: usage.input_tokens,
                expected_uncached_tokens,
            });
        }
    }

    async fn compact_with_mode(
        &self,
        mode: CompactionMode,
        cancel: CancellationToken,
    ) -> Result<bool> {
        let (eff_cfg, eff_provider) = self.effective_config_and_provider().await;
        let seg_snap = self.active_segment.lock().await.clone();
        let outcome = execute_compaction(
            mode,
            &eff_cfg,
            &eff_provider,
            &self.tools,
            &self.modules,
            &self.session,
            &self.metrics,
            &self.total_cost_micros,
            &self.events,
            &self.raw_user_goal,
            &self.user_instructions,
            &seg_snap,
            &self.compaction_prefetch,
            None,
            cancel,
        )
        .await?;
        if outcome.applied {
            self.note_history_rewritten().await;
        }
        Ok(outcome.applied)
    }

    /// Forgets what was measured against the history a compaction just replaced.
    pub(crate) async fn note_history_rewritten(&self) {
        *self.last_prefix_state.lock().await = None;
        self.cancel_idle_clock().await;
        self.compaction_prefetch.invalidate();
        *self.last_prompt_context_tokens.lock().await = None;
        *self.last_emitted_date.lock().await = Some(current_utc_date_ymd());
        self.active_segment.lock().await.sensors.on_compaction();
    }

    /// The spend cap this agent runs under, if any (a subagent also has its own).
    pub(crate) fn cost_limit_usd(&self) -> Option<f64> {
        let own = (self.config.subagent_depth > 0).then_some(self.config.subagent_max_cost_usd);
        match (self.config.max_cost_usd, own) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Whether a turn's tool calls declare a write, and whether any has effects the harness
    /// cannot classify (`Bash`, mutating extensions).
    fn classify_turn_effects(
        &self,
        tool_calls: &[(String, String, serde_json::Value, Option<String>)],
    ) -> (bool, bool) {
        let mut wrote = false;
        let mut unknown = false;
        for (_, name, input, _) in tool_calls {
            let effects = self
                .tools
                .get(name)
                .map_or_else(ToolEffects::serial, |t| t.effects(input));
            wrote |= !effects.writes.is_empty();
            unknown |= effects.serial_barrier;
        }
        (wrote, unknown)
    }
}
