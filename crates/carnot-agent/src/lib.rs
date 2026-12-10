//! Core asynchronous agent loop with:
//!   - Effect-Based Parallel Scheduler (gate-before-eager reads + parallel disjoint `Edit`/`Write`
//!     + strict causal ordering on overlapping paths & `Bash` barriers)
//!   - Lossless monotone-`seq` `EventLog` (immune to slow-reader `Lagged` disconnects)
//!   - Mid-turn `steer()` injection preserving `tool_result`-first ordering
//!   - Safe `StopReason` (`MaxTokens`, `Refusal`, `ContextWindowExceeded`) & malformed tool-JSON guards
//!   - Module lifecycle orchestration and live session telemetry

mod compact_tool;
pub mod compaction;
mod context;
pub mod event_log;
mod keep_warm;
mod locks;
#[cfg(test)]
mod loop_tests;
mod scheduler;
mod segment;
mod session_ops;
mod side_question;
#[cfg(test)]
mod tests;
pub mod tool_search;
mod transcript_tool;
mod turn;
mod turn_tools;

use crate::compaction::hydrate_anchors_from_session;
use crate::context::{
    PrefixFingerprint, apply_excluded_tools, effective_static_system_prompt,
    last_date_tag_in_messages,
};
use crate::locks::ToolEffectLocks;
use crate::segment::SegmentTracker;

pub use compact_tool::COMPACT_TOOL_NAME;
pub use context::{PromptInspection, PromptLayerFootprint, ToolFootprint};
pub use event_log::{EventLog, EventStream};
pub use keep_warm::KeepWarmGuard;
pub use side_question::SideQuestionOutcome;
pub use transcript_tool::READ_TRANSCRIPT_TOOL_NAME;

use carnot_ai::Provider;
use carnot_core::{
    AgentEvent, CacheTtl, CarnotConfig, Message, NativeWebConfig, ReasoningEffort, Result,
    SessionMetrics, ToolResultBlock, ToolSpec,
};
use carnot_ext::{
    Module, PermissionBroker,
    ask_user::{AskUserModule, SharedQuestionBroker},
};
use carnot_session::SessionStore;
use carnot_tools::ToolRegistry;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::{Mutex, Notify};
use tokio_util::sync::CancellationToken;

/// Registers the tools every agent constructor adds on top of the caller's registry, in one
/// order, so a parent and the children forked from it declare byte-identical tool lists.
fn register_agent_tools(
    config: &CarnotConfig,
    tools: &mut ToolRegistry,
    modules: &mut Vec<Arc<dyn Module>>,
) -> (SharedQuestionBroker, transcript_tool::SharedSessionRef) {
    let question_broker: SharedQuestionBroker = Arc::new(Mutex::new(None));
    let session_ref: transcript_tool::SharedSessionRef = Arc::new(std::sync::OnceLock::new());
    if config.enable_ask_user {
        modules.push(Arc::new(AskUserModule::new(Arc::clone(&question_broker))));
    }
    for m in modules.iter() {
        for t in m.tools() {
            tools.register(t);
        }
    }
    if config.modules.compaction {
        tools.register(Arc::new(compact_tool::CompactTool));
        tools.register(Arc::new(transcript_tool::ReadTranscriptTool::new(
            Arc::clone(&session_ref),
        )));
    }
    apply_excluded_tools(tools, &config.excluded_tools);
    // Always register universal `ToolSearch` + `CallDeferredTool` when deferred tools exist so
    // live cross-provider model switching (Anthropic <-> OpenAI/Gemini/...) always works!
    // `effective_tools_for_provider()` hides them on Anthropic's native tool-search requests.
    let deferred = tools.deferred_tools();
    if !deferred.is_empty() {
        tools.register(Arc::new(tool_search::ToolSearchTool::new(&deferred)));
        tools.register(Arc::new(tool_search::CallDeferredTool::new(&deferred)));
    }
    (question_broker, session_ref)
}

pub(crate) fn add_cost_micros(counter: &AtomicU64, cost_usd: f64) {
    if cost_usd.is_finite() && cost_usd > 0.0 {
        let micros = (cost_usd * 1_000_000.0).round() as u64;
        if micros > 0 {
            counter.fetch_add(micros, Ordering::Relaxed);
        }
    }
}

/// Snapshot captured from a parent `Agent` to construct a prompt-cache-warm forked child.
#[derive(Debug, Clone)]
pub struct ForkSnapshot {
    pub messages: Vec<Arc<Message>>,
    pub checkpoint_index: Option<usize>,
    pub cache_key_id: String,
    pub tool_specs: Vec<ToolSpec>,
    pub native_web: NativeWebConfig,
}

#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub final_text: String,
    pub metrics: SessionMetrics,
    pub halted_reason: Option<String>,
}

#[derive(Debug, Clone)]
struct ActiveRuntime {
    provider: Arc<dyn Provider>,
    model: String,
    effort: ReasoningEffort,
    cache_ttl: CacheTtl,
    context_window: u64,
    max_output_tokens: u32,
    last_request_start_ms: Option<u64>,
}

/// The Carnot Agent runtime holding one session, provider, tool registry, module chain, and `EventLog`.
#[derive(Debug)]
pub struct Agent {
    pub config: CarnotConfig,
    runtime: Mutex<ActiveRuntime>,
    tools: Arc<ToolRegistry>,
    modules: Vec<Arc<dyn Module>>,
    session: Arc<Mutex<SessionStore>>,
    metrics: Arc<Mutex<SessionMetrics>>,
    total_cost_micros: Arc<AtomicU64>,
    /// Start of the last successful cache refresh (Unix ms), `0` before the first one.
    keep_warm_last_ms: Arc<AtomicU64>,
    events: Arc<EventLog>,
    run_lock: Mutex<()>,
    /// Serializes concurrent `/btw` side questions without blocking the main turn loop.
    side_question_lock: Mutex<()>,
    cancel_current: Mutex<CancellationToken>,
    turn1_injected: Mutex<bool>,
    raw_user_goal: Mutex<Option<String>>,
    user_instructions: Mutex<Vec<String>>,
    pending_steers: Mutex<Vec<String>>,
    pending_system_notes: Mutex<Vec<String>>,
    steer_notify: Arc<Notify>,
    pending_follow_ups: Mutex<VecDeque<String>>,
    permission_broker: Mutex<Option<Arc<dyn PermissionBroker>>>,
    question_broker: SharedQuestionBroker,
    goal_controller: std::sync::RwLock<Option<Arc<dyn carnot_ext::GoalController>>>,
    deferred_server_descriptions: std::sync::Mutex<std::collections::BTreeMap<String, String>>,
    /// Live runtime prefix-freeze fingerprint checked before every provider request (< 5 µs)
    /// to detect unexpected static-prefix or reused-history cache breaks immediately.
    last_prefix_state: Mutex<Option<PrefixFingerprint>>,
    /// Last message inherited from a forked parent, where the parent's latest request wrote its
    /// cache entry; BP3 targets it until this agent completes its own first request.
    inherited_tail: Mutex<Option<usize>>,
    /// Provider-billed context tokens from the previous turn on the same unbroken prefix,
    /// used to compute `SessionMetrics::prefix_retention_rate()`.
    last_prompt_context_tokens: Mutex<Option<u64>>,
    /// Effect-based async lock coordinator for nested tool calls (`invoke_tool_gated`).
    effect_locks: ToolEffectLocks,
    /// Active segment facts shared by both direct tool waves and nested `invoke_tool_gated` calls
    /// so compaction never loses track of files mutated or CAS handles created inside `CodeMode`.
    active_segment: Mutex<SegmentTracker>,
    /// Cached UTC `YYYY-MM-DD` of the last emitted `[date: ... UTC]` note (O(1) per turn).
    last_emitted_date: Mutex<Option<String>>,
}

/// Where a constructor takes its session from.
enum SessionSource<'a> {
    /// A new, empty session.
    Fresh { persist: bool },
    /// A JSONL session on disk, continued in place or (`fork_persist`) copied into a new session.
    Disk {
        path: &'a Path,
        fork_persist: Option<bool>,
    },
    /// An in-memory snapshot of a parent agent's conversation.
    Snapshot {
        persist: bool,
        parent_messages: &'a [Arc<Message>],
        checkpoint_index: Option<usize>,
        cache_key_id: Option<String>,
    },
}

impl Agent {
    pub fn new(
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
        persist_session: bool,
    ) -> Result<Self> {
        let source = SessionSource::Fresh {
            persist: persist_session,
        };
        Self::open(config, provider, tools, modules, source)
    }

    /// Resumes an existing crash-safe JSONL v2 session from disk (`carnot --resume` & ACP `session/load`).
    pub fn resume(
        session_path: &Path,
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
    ) -> Result<Self> {
        let source = SessionSource::Disk {
            path: session_path,
            fork_persist: None,
        };
        Self::open(config, provider, tools, modules, source)
    }

    /// Forks a saved JSONL v2 session from disk into a brand-new session (`carnot --resume <id> --fork`),
    /// leaving the original session file untouched while preserving the warm prompt-cache prefix.
    pub fn resume_forked(
        session_path: &Path,
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
        persist_session: bool,
    ) -> Result<Self> {
        let source = SessionSource::Disk {
            path: session_path,
            fork_persist: Some(persist_session),
        };
        Self::open(config, provider, tools, modules, source)
    }

    /// Creates a new `Agent` initialized from a parent conversation snapshot (zero-copy `Arc<Message>`
    /// fork for prompt-cache-warm `Subagent` execution or programmatic branching).
    pub fn new_forked(
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
        persist_session: bool,
        parent_messages: &[Arc<Message>],
        checkpoint_index: Option<usize>,
    ) -> Result<Self> {
        Self::new_forked_with_cache_key(
            config,
            provider,
            tools,
            modules,
            persist_session,
            parent_messages,
            checkpoint_index,
            None,
        )
    }

    /// Creates a forked `Agent` that also inherits the parent's `cache_key_id` so `OpenAI`
    /// `prompt_cache_key` shards stay hot on the forked branch.
    #[expect(
        clippy::too_many_arguments,
        reason = "forked agent constructor preserves explicit arguments aligned with Agent::new"
    )]
    pub fn new_forked_with_cache_key(
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
        persist_session: bool,
        parent_messages: &[Arc<Message>],
        checkpoint_index: Option<usize>,
        inherited_cache_key_id: Option<String>,
    ) -> Result<Self> {
        let source = SessionSource::Snapshot {
            persist: persist_session,
            parent_messages,
            checkpoint_index,
            cache_key_id: inherited_cache_key_id,
        };
        Self::open(config, provider, tools, modules, source)
    }

    /// Shared body of every constructor: registers the agent-level tools, opens the session
    /// `source` describes and builds the agent around it.
    fn open(
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        mut tools: ToolRegistry,
        mut modules: Vec<Arc<dyn Module>>,
        source: SessionSource<'_>,
    ) -> Result<Self> {
        let (question_broker, session_ref) =
            register_agent_tools(&config, &mut tools, &mut modules);
        let session_dir = |persist: bool| persist.then_some(config.session_dir.as_path());
        // What a new session header freezes: static prompt, wire tool specs and their hash.
        let frozen_prefix = || {
            let tool_specs = tool_search::effective_tools_for_provider(
                &tools.specs(),
                provider.supports_native_tool_search(),
            );
            let static_prompt = effective_static_system_prompt(&config);
            let wire_prefix_hash = carnot_session::compute_wire_prefix_hash(
                &static_prompt,
                &tool_specs,
                &config.native_web,
            );
            (static_prompt, tool_specs, wire_prefix_hash)
        };
        let from_disk = matches!(source, SessionSource::Disk { .. });
        let from_snapshot = matches!(source, SessionSource::Snapshot { .. });

        let mut session = match source {
            SessionSource::Fresh { persist } => {
                let (static_prompt, tool_specs, wire_prefix_hash) = frozen_prefix();
                SessionStore::create_with_wire_prefix(
                    session_dir(persist),
                    Some(config.workspace_root.clone()),
                    config.model.clone(),
                    static_prompt,
                    tool_specs,
                    wire_prefix_hash,
                )?
            }
            SessionSource::Disk {
                path,
                fork_persist: None,
            } => SessionStore::load(path)?,
            SessionSource::Disk {
                path,
                fork_persist: Some(persist),
            } => SessionStore::load_readonly(path)?.fork(session_dir(persist))?,
            SessionSource::Snapshot {
                persist,
                parent_messages,
                checkpoint_index,
                cache_key_id,
            } => {
                let (static_prompt, tool_specs, wire_prefix_hash) = frozen_prefix();
                SessionStore::from_forked_snapshot_with_wire_prefix(
                    session_dir(persist),
                    Some(config.workspace_root.clone()),
                    config.model.clone(),
                    static_prompt,
                    tool_specs,
                    parent_messages,
                    checkpoint_index,
                    cache_key_id,
                    Some(wire_prefix_hash),
                )?
            }
        };
        if from_disk {
            let _ = session.repair_dangling_tool_uses()?;
        }
        let last_message = session.active_messages().len().checked_sub(1);
        let already_started = last_message.is_some();

        let mut agent = Self::from_session(
            config,
            provider,
            tools,
            modules,
            session,
            already_started,
            question_broker,
            &session_ref,
        );
        if from_disk && already_started {
            agent.active_segment.get_mut().sensors.mark_resumed();
        }
        if from_snapshot {
            *agent.inherited_tail.get_mut() = last_message;
        }
        Ok(agent)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor wires agent fields including acyclic Weak<Mutex<SessionStore>> slot"
    )]
    fn from_session(
        config: CarnotConfig,
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        modules: Vec<Arc<dyn Module>>,
        mut session: SessionStore,
        turn1_already_injected: bool,
        question_broker: SharedQuestionBroker,
        session_ref: &transcript_tool::SharedSessionRef,
    ) -> Self {
        let (hydrated_goal, hydrated_followups) =
            hydrate_anchors_from_session(session.active_messages());
        let events = Arc::new(EventLog::new());

        // Detect tool-set or native-web drift on `--resume` / `--resume --fork` (e.g. session
        // originally ran with `--web` and was resumed without it): persist a prefix-drift entry
        // so stale signed thinking blocks stay stripped across reloads and H1 -> H2 -> H1 switches.
        let live_wire_tools = tool_search::effective_tools_for_provider(
            &tools.specs(),
            provider.supports_native_tool_search(),
        );
        let live_wire_hash = carnot_session::compute_wire_prefix_hash(
            &session.static_system_prompt,
            &live_wire_tools,
            &config.native_web,
        );
        if let Ok(live_tools_hash) = carnot_session::compute_static_prefix_hash(
            &session.static_system_prompt,
            &live_wire_tools,
        ) {
            let prefix_changed = match session.wire_prefix_hash.as_deref() {
                Some(saved_wire) => saved_wire != live_wire_hash,
                None => live_tools_hash != session.prefix_hash,
            };
            // Legacy JSONL headers written before `wire_prefix_hash` existed cannot prove whether
            // provider-native web tools were enabled when old signed thinking blocks were created;
            // strip unknown-origin signed thinking once and record the current wire prefix hash.
            let legacy_untracked_thinking = session.wire_prefix_hash.is_none()
                && session
                    .active_messages()
                    .iter()
                    .any(|m| m.has_signed_thinking());
            if prefix_changed || legacy_untracked_thinking {
                let old_hash = session.prefix_hash.clone();
                if session
                    .record_prefix_drift(&live_tools_hash, &live_wire_hash)
                    .is_err()
                {
                    session.prefix_hash.clone_from(&live_tools_hash);
                    session.strip_active_thinking();
                }
                if prefix_changed {
                    events.push(AgentEvent::PrefixAudit {
                        prefix_hash: live_tools_hash,
                        stable: false,
                        note: Some(format!(
                            "session resumed with a different tool set or native_web config than saved header ({old_hash}); provider prompt cache will cold-start"
                        )),
                    });
                }
            }
        }

        events.push(AgentEvent::SessionStarted {
            session_id: session.session_id.clone(),
            model: config.model.clone(),
            prefix_hash: session.prefix_hash.clone(),
        });

        let runtime = ActiveRuntime {
            provider,
            model: config.model.clone(),
            effort: config.effort,
            cache_ttl: config.cache_ttl,
            context_window: config.context_window,
            max_output_tokens: config.max_output_tokens,
            last_request_start_ms: None,
        };

        let initial_date = last_date_tag_in_messages(session.active_messages());
        let mut segment = SegmentTracker::default();
        segment.sensors.set_enabled(config.modules.sensors);
        if turn1_already_injected {
            tools.rehydrate_read_tracker(
                &config.workspace_root,
                &config.deny_workspace_paths,
                session.active_messages(),
            );
        }

        let session = Arc::new(Mutex::new(session));
        let _ = session_ref.set(Arc::downgrade(&session));

        Self {
            config,
            runtime: Mutex::new(runtime),
            tools: Arc::new(tools),
            modules,
            session,
            metrics: Arc::new(Mutex::new(SessionMetrics::default())),
            total_cost_micros: Arc::new(AtomicU64::new(0)),
            keep_warm_last_ms: Arc::new(AtomicU64::new(0)),
            events,
            run_lock: Mutex::new(()),
            side_question_lock: Mutex::new(()),
            cancel_current: Mutex::new(CancellationToken::new()),
            turn1_injected: Mutex::new(turn1_already_injected),
            raw_user_goal: Mutex::new(hydrated_goal),
            user_instructions: Mutex::new(hydrated_followups),
            pending_steers: Mutex::new(Vec::new()),
            pending_system_notes: Mutex::new(Vec::new()),
            steer_notify: Arc::new(Notify::new()),
            pending_follow_ups: Mutex::new(VecDeque::new()),
            permission_broker: Mutex::new(None),
            question_broker,
            goal_controller: std::sync::RwLock::new(None),
            deferred_server_descriptions: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            last_prefix_state: Mutex::new(None),
            inherited_tail: Mutex::new(None),
            last_prompt_context_tokens: Mutex::new(None),
            effect_locks: ToolEffectLocks::default(),
            active_segment: Mutex::new(segment),
            last_emitted_date: Mutex::new(initial_date),
        }
    }
}

/// Convenience helper returning a `ToolResultBlock` vector for external callers.
pub fn text_result(s: impl Into<String>) -> Vec<ToolResultBlock> {
    vec![ToolResultBlock::text(s)]
}
