//! Deterministic offline replay and turn-N fork wrappers around `carnot_ai::Provider` and `carnot_tools::ToolWrapper`.

use crate::format::{Cassette, RecordedToolCall, canonical_input_digest};
use carnot_ai::{BoxFuture as AiBoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_core::{
    CacheTtl, CarnotError, ContentBlock, ProviderWebCapabilities, Result, ToolEffects, ToolOutput,
    ToolSpec,
};
use carnot_tools::{BoxFuture as ToolBoxFuture, Tool, ToolProgressSink, ToolRegistry, ToolWrapper};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Configuration governing cassette replay and optional fork-at-turn behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplayConfig {
    /// If `Some(n)` (`n >= 1`), replay turns `1..n` frozen from the cassette at $0, then switch
    /// to the live provider (and live tools unless `freeze_tools_after_fork` is true) at turn `n`.
    pub fork_at_turn: Option<u64>,
    /// Optional instruction injected into `ephemeral_tail_notes` on forked live turns (`turn >= fork_at_turn`).
    pub fork_prompt: Option<String>,
    /// Fail immediately if `prefix_hash` or tool `(name, input)` diverges from the recorded cassette.
    pub strict: bool,
    /// When `fork_at_turn` is set, keep serving frozen tool outputs even on forked turns (default `false`).
    pub freeze_tools_after_fork: bool,
}

/// Recorded divergence observed while replaying frozen turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplayDrift {
    PrefixHashMismatch {
        turn: u64,
        recorded: String,
        actual: String,
    },
    ToolInputMismatch {
        turn: u64,
        call_id: String,
        tool: String,
        recorded_digest: String,
        actual_digest: String,
    },
    UnmatchedToolCall {
        turn: u64,
        call_id: String,
        tool: String,
    },
    RecordedTurnsExhausted {
        turn: u64,
    },
}

/// Live telemetry collected during a replay (or fork-replay) session.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayReport {
    pub replayed_llm_turns: u64,
    pub live_llm_turns: u64,
    pub replayed_tool_calls: u64,
    pub live_tool_calls: u64,
    pub saved_recorded_cost_usd: f64,
    pub forked: bool,
    pub drifts: Vec<ReplayDrift>,
}

#[derive(Debug)]
struct ReplayState {
    cassette: Arc<Cassette>,
    config: ReplayConfig,
    current_turn: AtomicU64,
    claimed_tool_indices: Mutex<HashSet<usize>>,
    report: Mutex<ReplayReport>,
}

impl ReplayState {
    fn next_turn(&self) -> u64 {
        self.current_turn.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn active_turn(&self) -> u64 {
        self.current_turn.load(Ordering::Acquire)
    }

    fn is_live_llm_turn(&self, turn: u64) -> bool {
        self.config.fork_at_turn.is_some_and(|f| turn >= f.max(1))
    }

    fn is_live_tool_turn(&self, turn: u64) -> bool {
        self.is_live_llm_turn(turn) && !self.config.freeze_tools_after_fork
    }

    fn push_drift(&self, drift: ReplayDrift) {
        if let Ok(mut rep) = self.report.lock() {
            rep.drifts.push(drift);
        }
    }

    fn claim_tool_call(
        &self,
        turn: u64,
        call_id: &str,
        tool_name: &str,
        input: &serde_json::Value,
    ) -> Result<Option<RecordedToolCall>> {
        let actual_digest = canonical_input_digest(input);
        let mut claimed = self
            .claimed_tool_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // 1. Exact `(turn, call_id)` match (handles parallel tool waves in any scheduling order).
        if !call_id.is_empty()
            && let Some((idx, tc)) =
                self.cassette
                    .tool_calls
                    .iter()
                    .enumerate()
                    .find(|(idx, tc)| {
                        !claimed.contains(idx) && tc.turn == turn && tc.call_id == call_id
                    })
        {
            if tc.tool != tool_name || tc.input_digest != actual_digest {
                let drift = ReplayDrift::ToolInputMismatch {
                    turn,
                    call_id: call_id.to_string(),
                    tool: tool_name.to_string(),
                    recorded_digest: tc.input_digest.clone(),
                    actual_digest,
                };
                self.push_drift(drift);
                if self.config.strict {
                    return Err(CarnotError::Session(format!(
                        "strict cassette replay mismatch at turn {turn} call `{call_id}` (`{tool_name}`): recorded tool `{}` / input differed",
                        tc.tool
                    )));
                }
            }
            claimed.insert(idx);
            return Ok(Some(tc.clone()));
        }

        // 2. Fallback: exact `(turn, tool_name, input_digest)` match.
        if let Some((idx, tc)) = self
            .cassette
            .tool_calls
            .iter()
            .enumerate()
            .find(|(idx, tc)| {
                !claimed.contains(idx)
                    && tc.turn == turn
                    && tc.tool == tool_name
                    && tc.input_digest == actual_digest
            })
        {
            claimed.insert(idx);
            return Ok(Some(tc.clone()));
        }

        // 3. Non-strict fallback: next unclaimed tool call in `turn` with the same `tool_name`.
        if !self.config.strict
            && let Some((idx, tc)) = self
                .cassette
                .tool_calls
                .iter()
                .enumerate()
                .find(|(idx, tc)| !claimed.contains(idx) && tc.turn == turn && tc.tool == tool_name)
        {
            self.push_drift(ReplayDrift::ToolInputMismatch {
                turn,
                call_id: call_id.to_string(),
                tool: tool_name.to_string(),
                recorded_digest: tc.input_digest.clone(),
                actual_digest,
            });
            claimed.insert(idx);
            return Ok(Some(tc.clone()));
        }

        self.push_drift(ReplayDrift::UnmatchedToolCall {
            turn,
            call_id: call_id.to_string(),
            tool: tool_name.to_string(),
        });
        if self.config.strict {
            return Err(CarnotError::Session(format!(
                "strict cassette replay found no recorded tool call for `{tool_name}` (call_id `{call_id}`) at turn {turn}"
            )));
        }
        Ok(None)
    }
}

/// Clonable handle coordinating [`ReplayProvider`], [`ReplayToolWrapper`], and post-run [`ReplayReport`].
#[derive(Debug, Clone)]
pub struct ReplayHandle {
    state: Arc<ReplayState>,
}

impl ReplayHandle {
    pub fn from_cassette(cassette: Arc<Cassette>, config: ReplayConfig) -> Self {
        Self {
            state: Arc::new(ReplayState {
                cassette,
                config,
                current_turn: AtomicU64::new(0),
                claimed_tool_indices: Mutex::new(HashSet::new()),
                report: Mutex::new(ReplayReport::default()),
            }),
        }
    }

    pub fn cassette(&self) -> &Arc<Cassette> {
        &self.state.cassette
    }

    pub fn config(&self) -> &ReplayConfig {
        &self.state.config
    }

    pub fn report(&self) -> ReplayReport {
        self.state
            .report
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Builds the replay `Provider`, optionally switching to `live_provider` when `fork_at_turn` is reached.
    pub fn provider(
        &self,
        live_provider: Option<Arc<dyn Provider>>,
        live_model_override: Option<String>,
    ) -> Arc<dyn Provider> {
        Arc::new(ReplayProvider {
            state: Arc::clone(&self.state),
            live_provider,
            live_model_override,
        })
    }

    /// Builds the [`ToolWrapper`] serving frozen tool results on replayed turns (and live tools after fork).
    pub fn tool_wrapper(&self) -> Arc<dyn ToolWrapper> {
        Arc::new(ReplayToolWrapper {
            state: Arc::clone(&self.state),
        })
    }

    /// Returns synthetic stub tools for any `ToolSpec` recorded in the cassette header that is not
    /// currently registered in `registry` (e.g. MCP or extension tools from the original machine)
    /// so offline replay preserves exact tool schemas and succeeds cleanly.
    pub fn missing_stub_tools(&self, registry: &ToolRegistry) -> Result<Vec<Arc<dyn Tool>>> {
        let recorded_specs = self.state.cassette.tools()?;
        let mut stubs: Vec<Arc<dyn Tool>> = Vec::new();
        for spec in recorded_specs {
            if matches!(spec.name.as_str(), "ToolSearch" | "CallDeferredTool") {
                continue;
            }
            if registry.get(&spec.name).is_none() {
                stubs.push(Arc::new(ReplayStubTool { spec }));
            }
        }
        Ok(stubs)
    }
}

/// `Provider` implementation replaying frozen LLM turns at $0 and optionally forking live at turn N.
#[derive(Debug)]
pub struct ReplayProvider {
    state: Arc<ReplayState>,
    live_provider: Option<Arc<dyn Provider>>,
    live_model_override: Option<String>,
}

impl Provider for ReplayProvider {
    fn name(&self) -> &str {
        match self.live_provider {
            Some(ref p) => p.name(),
            None => "cassette-replay",
        }
    }

    fn supports_native_tool_search(&self) -> bool {
        if let Some(ref p) = self.live_provider {
            return p.supports_native_tool_search();
        }
        self.state.cassette.tools().is_ok_and(|specs| {
            specs.iter().any(|s| s.defer_loading) && !specs.iter().any(|s| s.name == "ToolSearch")
        })
    }

    fn clear_sticky_turn(&self, turn_id: &str) {
        if let Some(ref p) = self.live_provider {
            p.clear_sticky_turn(turn_id);
        }
    }

    fn web_capabilities(&self, model: &str) -> ProviderWebCapabilities {
        self.live_provider
            .as_ref()
            .map(|p| p.web_capabilities(model))
            .unwrap_or_default()
    }

    fn effort_preserves_cache(&self, model: &str) -> bool {
        self.live_provider
            .as_ref()
            .is_some_and(|p| p.effort_preserves_cache(model))
    }

    fn max_output_affects_cache(&self, model: &str) -> bool {
        self.live_provider
            .as_ref()
            .is_some_and(|p| p.max_output_affects_cache(model))
    }

    fn rolling_cache_ttl_ms(&self, model: &str, ttl: CacheTtl) -> u64 {
        self.live_provider.as_ref().map_or_else(
            || carnot_core::default_rolling_cache_ttl_ms(ttl),
            |p| p.rolling_cache_ttl_ms(model, ttl),
        )
    }

    fn rolling_cache_ttl_ms_for_session(
        &self,
        session_id: &str,
        model: &str,
        ttl: CacheTtl,
    ) -> u64 {
        self.live_provider.as_ref().map_or_else(
            || carnot_core::default_rolling_cache_ttl_ms(ttl),
            |p| p.rolling_cache_ttl_ms_for_session(session_id, model, ttl),
        )
    }

    fn supports_concurrent_prefetch(&self) -> bool {
        false
    }

    fn stream(
        &self,
        mut request: ProviderRequest,
        cancel: CancellationToken,
    ) -> AiBoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            let turn = self.state.next_turn();

            if self.state.is_live_llm_turn(turn) {
                let Some(ref live) = self.live_provider else {
                    return Err(CarnotError::Session(format!(
                        "cassette fork requested at turn {turn} but no live provider was configured"
                    )));
                };
                if let Some(ref model_override) = self.live_model_override {
                    request.model.clone_from(model_override);
                }
                if let Some(ref fork_prompt) = self.state.config.fork_prompt {
                    let trimmed = fork_prompt.trim();
                    if !trimmed.is_empty() {
                        request
                            .ephemeral_tail_notes
                            .push(format!("[cassette-fork-instruction]\n{trimmed}"));
                    }
                }
                if let Ok(mut rep) = self.state.report.lock() {
                    rep.forked = true;
                    rep.live_llm_turns += 1;
                }
                return live.stream(request, cancel).await;
            }

            let idx = usize::try_from(turn.saturating_sub(1)).unwrap_or(usize::MAX);
            let Some(recorded) = self.state.cassette.llm_turns.get(idx).cloned() else {
                self.state
                    .push_drift(ReplayDrift::RecordedTurnsExhausted { turn });
                return Err(CarnotError::Session(format!(
                    "cassette replay exhausted at turn {turn} (cassette contains {} recorded LLM turn(s))",
                    self.state.cassette.llm_turns.len()
                )));
            };

            if request.prefix_hash != recorded.prefix_hash {
                self.state.push_drift(ReplayDrift::PrefixHashMismatch {
                    turn,
                    recorded: recorded.prefix_hash.clone(),
                    actual: request.prefix_hash.clone(),
                });
                if self.state.config.strict {
                    return Err(CarnotError::PrefixInvariantViolation {
                        byte_offset: 0,
                        reason: format!(
                            "strict cassette replay prefix_hash mismatch at turn {turn}: recorded `{}`, actual `{}`",
                            recorded.prefix_hash, request.prefix_hash
                        ),
                    });
                }
            }

            if let Ok(mut rep) = self.state.report.lock() {
                rep.replayed_llm_turns += 1;
                if recorded.usage.cost_usd.is_finite() && recorded.usage.cost_usd > 0.0 {
                    rep.saved_recorded_cost_usd += recorded.usage.cost_usd;
                }
            }

            let (tx, rx) = mpsc::channel(64);
            let cassette = Arc::clone(&self.state.cassette);

            if let Some(err) = recorded.error {
                tokio::spawn(async move {
                    if err.context_overflow {
                        let _ = tx.send(StreamEvent::ContextOverflow(err.message)).await;
                    } else {
                        let _ = tx
                            .send(StreamEvent::Error {
                                message: err.message,
                                retryable: err.retryable,
                            })
                            .await;
                    }
                });
                return Ok(rx);
            }

            let message = cassette.turn_response(&recorded)?.ok_or_else(|| {
                CarnotError::Session(format!(
                    "cassette turn {turn} has neither response_blob nor error"
                ))
            })?;

            tokio::spawn(async move {
                for b in &message.content {
                    match b {
                        ContentBlock::Text { text } => {
                            let _ = tx.send(StreamEvent::TextDelta(text.clone())).await;
                        }
                        ContentBlock::Thinking { thinking, .. } => {
                            let _ = tx.send(StreamEvent::ThinkingDelta(thinking.clone())).await;
                        }
                        ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            invalid_json,
                            ..
                        } => {
                            let _ = tx
                                .send(StreamEvent::ToolCallReady {
                                    id: id.clone(),
                                    name: name.clone(),
                                    input: input.clone(),
                                    invalid_json: invalid_json.clone(),
                                })
                                .await;
                        }
                        _ => {}
                    }
                }
                // Keep token counts intact for context/compaction fidelity while billing $0.00 offline.
                let mut usage = recorded.usage;
                usage.cost_usd = 0.0;
                let _ = tx
                    .send(StreamEvent::Done {
                        message,
                        usage,
                        stop_reason: recorded.stop_reason,
                        rate_limits: recorded.rate_limits,
                    })
                    .await;
            });

            Ok(rx)
        })
    }
}

/// [`ToolWrapper`] serving frozen tool outputs on replayed turns and live execution after fork.
#[derive(Debug)]
pub struct ReplayToolWrapper {
    state: Arc<ReplayState>,
}

impl ToolWrapper for ReplayToolWrapper {
    fn wrap(&self, tool: Arc<dyn Tool>) -> Arc<dyn Tool> {
        if tool.spec().name == "CallDeferredTool" {
            return tool;
        }
        Arc::new(ReplayTool {
            inner: tool,
            state: Arc::clone(&self.state),
        })
    }
}

#[derive(Debug)]
struct ReplayTool {
    inner: Arc<dyn Tool>,
    state: Arc<ReplayState>,
}

impl Tool for ReplayTool {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    fn effects(&self, input: &serde_json::Value) -> ToolEffects {
        self.inner.effects(input)
    }

    fn execute(
        &self,
        input: serde_json::Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'_, Result<ToolOutput>> {
        self.execute_with_progress("", input, cancel, None)
    }

    fn execute_with_id<'a>(
        &'a self,
        call_id: &'a str,
        input: serde_json::Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        self.execute_with_progress(call_id, input, cancel, None)
    }

    fn execute_with_progress<'a>(
        &'a self,
        call_id: &'a str,
        input: serde_json::Value,
        cancel: CancellationToken,
        progress: Option<ToolProgressSink>,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        let tool_name = self.inner.spec().name;
        let state = Arc::clone(&self.state);
        let cid = call_id.to_string();
        Box::pin(async move {
            let turn = state.active_turn();
            if state.is_live_tool_turn(turn) {
                if let Ok(mut rep) = state.report.lock() {
                    rep.live_tool_calls += 1;
                }
                return self
                    .inner
                    .execute_with_progress(&cid, input, cancel, progress)
                    .await;
            }

            let Some(recorded) = state.claim_tool_call(turn, &cid, &tool_name, &input)? else {
                return Ok(ToolOutput::err_text(format!(
                    "[cassette-replay] no recorded tool result for `{tool_name}` (call_id `{cid}`) at turn {turn}"
                )));
            };
            let output = state.cassette.tool_output(&recorded)?;
            if let Ok(mut rep) = state.report.lock() {
                rep.replayed_tool_calls += 1;
            }
            Ok(output)
        })
    }
}

/// Synthetic placeholder tool registered for recorded MCP/extension tools absent during offline replay.
#[derive(Debug)]
struct ReplayStubTool {
    spec: ToolSpec,
}

impl Tool for ReplayStubTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn execute(
        &self,
        _input: serde_json::Value,
        _cancel: CancellationToken,
    ) -> ToolBoxFuture<'_, Result<ToolOutput>> {
        let name = self.spec.name.clone();
        Box::pin(async move {
            Ok(ToolOutput::err_text(format!(
                "tool `{name}` is a cassette replay stub and has no live implementation after fork"
            )))
        })
    }
}
