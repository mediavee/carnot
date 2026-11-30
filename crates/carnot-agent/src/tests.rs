use super::*;
use crate::context::{
    current_utc_date_ymd, estimate_context_breakdown, format_utc_date_ymd, is_repetition_dominated,
};
use carnot_ai::faux::{FauxProvider, ScriptedTurn};
use carnot_cas::CasStore;
use carnot_core::{ContentBlock, Role};
use serde_json::json;
use std::fmt::Write as _;

#[tokio::test]
async fn follow_up_waits_for_turn_settle_and_runs_in_fifo_order() {
    let dir = std::env::temp_dir().join(format!("carnot-followup-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join("note.txt"), "hello").expect("write");
    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
    let faux = Arc::new(FauxProvider::new(vec![
        ScriptedTurn::tool_calls(vec![("c1", "Read", json!({"file_path": "note.txt"}))]),
        ScriptedTurn::text("first done"),
        ScriptedTurn::text("second done"),
    ]));
    let agent = Agent::new(cfg, faux, tools, Vec::new(), false).expect("agent");

    agent.follow_up("now do follow-up task").await;
    let out = agent.prompt("start main task").await.expect("prompt");
    assert_eq!(out.final_text, "second done");
    assert_eq!(out.metrics.turns, 3);

    // Verify follow-up was NOT injected into the tool_result message (index 2),
    // and instead arrived as its own User message AFTER "first done" (index 4)!
    let msgs = agent.active_messages().await;
    assert_eq!(msgs.len(), 6);
    assert!(msgs[2].has_tool_result());
    assert!(!msgs[2].text_concat().contains("now do follow-up task"));
    assert_eq!(msgs[3].text_concat(), "first done");
    assert_eq!(msgs[4].text_concat(), "now do follow-up task");
    assert_eq!(msgs[5].text_concat(), "second done");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn repetition_guard_catches_degenerate_loops_only() {
    let loop_text = "This is a stuck repeated line in output.\n".repeat(20);
    assert!(is_repetition_dominated(&loop_text));
    let mut normal_text = String::with_capacity(30 * 64);
    for i in 0..30 {
        let _ = writeln!(
            normal_text,
            "Unique diagnostic line number {i} with distinct payload {i:#x}"
        );
    }
    assert!(!is_repetition_dominated(&normal_text));
}

#[tokio::test]
async fn context_breakdown_tracks_categories_scales_to_total_and_clears_after_compaction() {
    let dir = std::env::temp_dir().join(format!("carnot-breakdown-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join("note.txt"), "hello from tool result\n").expect("write");
    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
    let faux = Arc::new(FauxProvider::new(vec![
        ScriptedTurn::tool_calls(vec![("c1", "Read", json!({"file_path": "note.txt"}))]),
        ScriptedTurn::text("all done"),
        ScriptedTurn::text("compacted summary"),
        ScriptedTurn::text("after compaction"),
    ]));
    let agent = Agent::new(cfg, faux, tools, Vec::new(), false).expect("agent");

    // Before the first provider turn, no provider anchor exists -> breakdown is None.
    assert!(agent.context_breakdown().await.is_none());

    agent.prompt("inspect note.txt").await.expect("prompt");
    let (total, breakdown) = agent.current_context_with_breakdown().await;
    let b = breakdown.expect("breakdown after provider turn");
    assert!(total > 0);
    assert_eq!(
        b.total(),
        total,
        "breakdown must sum to exact context total"
    );
    assert!(b.estimated);
    assert!(b.system > 0);
    assert!(b.tools > 0);
    assert!(b.messages > 0);
    assert!(b.tool_results > 0);

    // Immediately after compaction, provider anchor is invalidated -> breakdown is None.
    agent.compact_now().await.expect("compact");
    assert!(agent.context_breakdown().await.is_none());

    // On the next provider turn, breakdown resumes and matches the new exact total.
    agent.prompt("continue").await.expect("post-compact prompt");
    let (total2, breakdown2) = agent.current_context_with_breakdown().await;
    let b2 = breakdown2.expect("breakdown restored after next turn");
    assert_eq!(b2.total(), total2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn estimate_context_breakdown_skips_deferred_tools_and_classifies_memory_markers() {
    let active_tool = ToolSpec {
        name: "Read".into(),
        description: "Read a file from disk.".into(),
        input_schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        defer_loading: false,
    };
    let deferred_tool = ToolSpec {
        name: "mcp__huge__tool".into(),
        description: "x".repeat(4000),
        input_schema: json!({"type": "object", "description": "y".repeat(4000)}),
        defer_loading: true,
    };
    let msg = Arc::new(Message::user_text(
        "[project-instructions:AGENTS.md]\nFollow repo rules.\n\nHello user prompt",
    ));
    let raw = estimate_context_breakdown(
        "Static system prompt text.",
        &[active_tool, deferred_tool],
        &[msg],
    );
    assert!(raw.system > 0);
    // Deferred tool with 8 KiB description must contribute 0 tokens!
    assert!(raw.tools < 100);
    assert!(raw.memory > 0);
    assert!(raw.messages > 0);
    assert_eq!(raw.tool_results, 0);
}

#[test]
fn utc_date_formatting_matches_known_gregorian_dates() {
    assert_eq!(format_utc_date_ymd(0), "1970-01-01");
    assert_eq!(format_utc_date_ymd(11_016 * 86_400), "2000-02-29");
    assert_eq!(format_utc_date_ymd(19_782 * 86_400), "2024-02-29");
    assert_eq!(format_utc_date_ymd(19_783 * 86_400), "2024-03-01");
    assert_eq!(format_utc_date_ymd(20_782 * 86_400), "2026-11-25");
}

#[tokio::test]
async fn sparse_date_note_emitted_once_preserved_across_compaction_and_absent_from_static_prefix() {
    let dir = std::env::temp_dir().join(format!("carnot-date-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
    let faux = Arc::new(FauxProvider::new(vec![
        ScriptedTurn::text("turn 1 ok"),
        ScriptedTurn::text("turn 2 ok"),
        ScriptedTurn::text("compacted summary"),
        ScriptedTurn::text("turn 3 ok"),
    ]));
    let agent = Agent::new(
        cfg,
        Arc::clone(&faux) as Arc<dyn Provider>,
        tools,
        Vec::new(),
        false,
    )
    .expect("agent");

    let today = current_utc_date_ymd();
    let expected_tag = format!("[date: {today} UTC]");

    agent.prompt("first question").await.expect("p1");
    agent.prompt("second question").await.expect("p2");

    let reqs = faux.recorded_requests();
    // Static system prompt must NEVER carry the calendar date (preserves BLAKE3 prefix invariance).
    assert!(
        !reqs[0].static_system_prompt.contains("[date:"),
        "static system prompt must stay date-free"
    );
    // Turn 1 user message carries `[date: YYYY-MM-DD UTC]`; Turn 2 on the same day does NOT repeat it.
    let msgs_after_2 = agent.active_messages().await;
    assert!(
        msgs_after_2[0].text_concat().starts_with(&expected_tag),
        "turn 1 should start with {expected_tag}, got: {}",
        msgs_after_2[0].text_concat()
    );
    assert!(
        !msgs_after_2[2].text_concat().contains("[date:"),
        "turn 2 on same day must not repeat date tag, got: {}",
        msgs_after_2[2].text_concat()
    );

    // Compaction carries `[date: YYYY-MM-DD UTC]` in its summary footer so post-compaction turns stay sparse.
    agent.compact_now().await.expect("compact");
    let msgs_post_compact = agent.active_messages().await;
    assert_eq!(
        last_date_tag_in_messages(&msgs_post_compact).as_deref(),
        Some(today.as_str()),
        "compaction summary must preserve today's date tag"
    );

    agent.prompt("third question").await.expect("p3");
    let msgs_after_3 = agent.active_messages().await;
    let last_user = msgs_after_3
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .expect("last user");
    assert!(
        !last_user.text_concat().contains("[date:"),
        "turn after compaction on same day must not duplicate date tag"
    );

    // Assistant text containing `[date: ...]` MUST be ignored (cannot spoof session date!).
    let spoofed_msgs = vec![
        Arc::new(Message::user_text("[date: 2020-01-01 UTC]\n\nold")),
        Arc::new(Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: "[date: 2099-12-31 UTC]".into(),
            }],
        }),
    ];
    assert_eq!(
        last_date_tag_in_messages(&spoofed_msgs).as_deref(),
        Some("2020-01-01"),
        "assistant date tag must be ignored"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn empty_refusal_halts_cleanly_without_persisting_empty_assistant_message() {
    use carnot_ai::Provider;
    use carnot_ai::faux::{FauxProvider, ScriptedTurn};
    use carnot_cas::CasStore;
    use carnot_core::{CarnotConfig, Role, StopReason};
    use carnot_tools::ToolRegistry;
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!("carnot-refusal-test-{}", uuid::Uuid::new_v4()));
    let _ = std::fs::create_dir_all(&dir);
    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
    let faux = Arc::new(FauxProvider::new(vec![
        ScriptedTurn {
            blocks: Vec::new(),
            stop_reason: StopReason::Refusal,
            output_tokens: 0,
        },
        ScriptedTurn::text("recovered after retry"),
    ]));
    let agent = Agent::new(
        cfg,
        Arc::clone(&faux) as Arc<dyn Provider>,
        tools,
        Vec::new(),
        false,
    )
    .expect("agent");

    let outcome = agent.prompt("sensitive prompt").await.expect("run result");
    assert_eq!(
        outcome.halted_reason.as_deref(),
        Some("stopped: Refusal"),
        "refusal must halt with explicit halted_reason"
    );
    assert!(
        outcome.final_text.is_empty(),
        "empty refusal must not synthesize final_text"
    );
    let msgs = agent.active_messages().await;
    assert_eq!(
        msgs.len(),
        1,
        "empty refusal must not persist an empty assistant message into SessionStore"
    );
    assert_eq!(
        msgs[0].role,
        Role::User,
        "only the user prompt should remain in active messages"
    );

    // Follow-up prompt or continue_run must still work cleanly after an empty refusal.
    let continued = agent
        .continue_run()
        .await
        .expect("continue_run")
        .expect("resumable after empty refusal");
    assert_eq!(
        continued.final_text, "recovered after retry",
        "continue_run should cleanly re-run from the unanswered user prompt"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn semantic_compaction_preserves_effort_and_skips_conv_cache_writes_when_cold() {
    use carnot_ai::Provider;
    use carnot_ai::faux::{FauxProvider, ScriptedTurn};
    use carnot_cas::CasStore;
    use carnot_core::{CacheTtl, CarnotConfig, Message, ReasoningEffort, Usage};
    use carnot_session::{SessionEntry, SessionStore};
    use carnot_tools::ToolRegistry;
    use std::io::Write as _;
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!("carnot-compact-cache-{}", uuid::Uuid::new_v4()));
    let _ = std::fs::create_dir_all(&dir);
    let mut cfg = CarnotConfig::new(dir.clone());
    cfg.modules.sandbox = false;
    cfg.model = "claude-opus-5-5".into();
    cfg.effort = ReasoningEffort::High;
    cfg.cache_ttl = CacheTtl::Long;
    cfg.session_dir = dir.join("sessions");

    let cas = Arc::new(CasStore::open(&dir).expect("cas"));
    let tools = ToolRegistry::with_canonical_lid_tools(&cfg, Arc::clone(&cas));
    let faux = Arc::new(FauxProvider::new(vec![
        ScriptedTurn::text("step 1 done"),
        ScriptedTurn::text("step 2 done"),
        ScriptedTurn::text(
            "## 1. Exact Constraints & Edge Cases\n- Keep everything verbatim.\n## 6. Immediate Next Step\n- Continue.",
        ),
    ]));
    let agent = Agent::new(
        cfg.clone(),
        Arc::clone(&faux) as Arc<dyn Provider>,
        tools,
        Vec::new(),
        true,
    )
    .expect("agent");

    agent.prompt("first task").await.expect("p1");
    agent.prompt("second task").await.expect("p2");

    // Warm compaction: effort must stay High verbatim, and skip_conv_cache_writes must be false.
    let (_, _, used_llm) = agent.compact_now().await.expect("warm compact");
    assert!(used_llm, "expected semantic LLM handoff");
    let reqs = faux.recorded_requests();
    let warm_compact_req = reqs.last().expect("warm compact req");
    assert_eq!(warm_compact_req.effort, ReasoningEffort::High);
    assert!(warm_compact_req.skip_tail_cache_write);
    assert!(
        !warm_compact_req.skip_conv_cache_writes,
        "warm compaction must keep BP3/BP4 so it hits the warm prefix cache"
    );

    // Cold compaction: build a persisted session whose last Usage timestamp is 2 hours old (>1h Long TTL),
    // even if a fresh local Message was appended afterwards!
    let cold_dir = dir.join("cold-sessions");
    let mut store = SessionStore::create_with_runtime(
        Some(&cold_dir),
        Some(dir.clone()),
        "claude-opus-5-5".into(),
        ReasoningEffort::High,
        CacheTtl::Long,
        "STATIC".into(),
        Vec::new(),
    )
    .expect("create cold store");
    let cold_path = store.path.clone().expect("cold path");
    store.push_message(Message::user_text("u0")).expect("u0");
    store
        .push_message(Message::assistant_text("a0"))
        .expect("a0");
    store.push_message(Message::user_text("u1")).expect("u1");
    store
        .push_message(Message::assistant_text("a1"))
        .expect("a1");
    drop(store);

    // Append an old Usage entry (2 hours ago) directly to the JSONL so last_usage_unix_ms is cold.
    let two_hours_ago_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_millis() as u64
        - 7_200_000;
    let old_usage = SessionEntry::Usage {
        turn: 2,
        usage: Usage {
            input_tokens: 1000,
            cache_read_tokens: 50_000,
            ..Default::default()
        },
        timestamp_unix_ms: two_hours_ago_ms,
    };
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&cold_path)
        .expect("open cold");
    writeln!(f, "{}", serde_json::to_string(&old_usage).expect("ser")).expect("write");
    drop(f);

    let faux_cold = Arc::new(FauxProvider::new(vec![ScriptedTurn::text(
        "## 1. Exact Constraints & Edge Cases\n- Cold handoff summary.\n## 6. Immediate Next Step\n- Resume.",
    )]));
    let tools_cold = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
    let cold_agent = Agent::resume(
        &cold_path,
        cfg,
        Arc::clone(&faux_cold) as Arc<dyn Provider>,
        tools_cold,
        Vec::new(),
    )
    .expect("resume cold");

    let (_, _, used_cold_llm) = cold_agent.compact_now().await.expect("cold compact");
    assert!(used_cold_llm);
    let cold_reqs = faux_cold.recorded_requests();
    let cold_req = cold_reqs.last().expect("cold compact req");
    assert_eq!(cold_req.effort, ReasoningEffort::High);
    assert!(cold_req.skip_tail_cache_write);
    assert!(
        cold_req.skip_conv_cache_writes,
        "cold compaction must suppress conversation cache writes to avoid 2.0x 1h writes on dead context"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn session_save_reload_produces_identical_anthropic_wire_prefix_and_runtime_config() {
    use carnot_ai::ProviderRequest;
    use carnot_ai::anthropic::AnthropicProvider;
    use carnot_core::{
        CacheTtl, ContentBlock, ContentOrigin, Message, NativeWebConfig, ReasoningEffort, Role,
        ToolResultBlock, ToolSpec, Usage,
    };
    use carnot_session::{SessionStore, read_session_runtime_snapshot};
    use serde_json::json;
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!("carnot-resume-prefix-{}", uuid::Uuid::new_v4()));
    let _ = std::fs::create_dir_all(&dir);

    let provider = AnthropicProvider::new("test-key".into());
    let tools = vec![
        ToolSpec {
            name: "Bash".into(),
            description: "Run bash".into(),
            input_schema: carnot_core::canonicalize_json(&json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"]
            })),
            defer_loading: false,
        },
        ToolSpec {
            name: "Read".into(),
            description: "Read file".into(),
            input_schema: carnot_core::canonicalize_json(&json!({
                "type": "object",
                "properties": { "file_path": { "type": "string" } },
                "required": ["file_path"]
            })),
            defer_loading: false,
        },
    ];
    let origin = Some(ContentOrigin::new(
        "anthropic-messages",
        "anthropic",
        "claude-opus-5-5",
    ));

    let mut store = SessionStore::create_with_runtime(
        Some(&dir),
        Some(dir.clone()),
        "claude-opus-5-5".into(),
        ReasoningEffort::High,
        CacheTtl::Long,
        "STATIC SYSTEM PROMPT".into(),
        tools.clone(),
    )
    .expect("create");
    let path = store.path.clone().expect("path");

    store
        .push_message(Message::user_text("Turn 1: fix production bugs"))
        .expect("u0");
    store.mark_checkpoint("user_turn").expect("cp0");
    store
        .push_message(Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "Deep reasoning about the prefix cache.".into(),
                    signature: Some("sig_abc123".into()),
                    origin: origin.clone(),
                },
                ContentBlock::Opaque {
                    raw: json!({"type": "redacted_thinking", "data": "opaque_blob_1"}),
                    origin: origin.clone(),
                },
                ContentBlock::Opaque {
                    raw: json!({"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "test"}}),
                    origin: origin.clone(),
                },
                ContentBlock::Opaque {
                    raw: json!({"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": []}),
                    origin: origin.clone(),
                },
                ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "Read".into(),
                    input: json!({"file_path": "src/lib.rs", "limit": 50}),
                    invalid_json: None,
                    provider_meta: None,
                    origin,
                },
            ],
        })
        .expect("a0");
    store
        .push_message(Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "toolu_1".into(),
                content: vec![ToolResultBlock::text("fn main() {}")],
                is_error: false,
            }],
        })
        .expect("tr0");
    store
        .push_message(Message::system_note(
            "[host-note] mid-conversation system note",
        ))
        .expect("sys0");
    store
        .record_usage(
            1,
            Usage {
                input_tokens: 100,
                cache_read_tokens: 10_000,
                cache_write_1h_tokens: 2_000,
                ..Default::default()
            },
        )
        .expect("usage");
    store
        .record_runtime_config(None, Some(ReasoningEffort::Xhigh), Some(CacheTtl::Long))
        .expect("rt cfg");

    let build_from = |s: &SessionStore, extra_user: Option<Message>| {
        let proj = s.project_context();
        let mut msgs = proj.messages;
        if let Some(m) = extra_user {
            msgs.push(Arc::new(m));
        }
        let req = ProviderRequest {
            model: s.model.clone(),
            static_system_prompt: proj.static_system_prompt,
            tools: tools.clone(),
            prefix_hash: proj.prefix_hash,
            session_id: proj.cache_key_id,
            messages: msgs,
            checkpoint_index: proj.checkpoint_index,
            cache_ttl: s.cache_ttl.expect("cache_ttl"),
            effort: s.effort.expect("effort"),
            max_output_tokens: 64_000,
            skip_tail_cache_write: false,
            skip_conv_cache_writes: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: Vec::new(),
        };
        provider.build_body(&req)
    };

    let body_before = build_from(&store, None);
    let last_usage_before = store.last_usage_unix_ms();
    drop(store);

    // Verify fast snapshot scan restores runtime config accurately
    let snap = read_session_runtime_snapshot(&path).expect("snapshot");
    assert_eq!(snap.model, "claude-opus-5-5");
    assert_eq!(snap.effort, Some(ReasoningEffort::Xhigh));
    assert_eq!(snap.cache_ttl, Some(CacheTtl::Long));

    // Full JSONL reload -> build_body MUST be byte-for-byte identical!
    let reloaded = SessionStore::load(&path).expect("reload");
    assert_eq!(reloaded.last_usage_unix_ms(), last_usage_before);
    let body_after = build_from(&reloaded, None);
    assert_eq!(
        serde_json::to_string(&body_before).expect("ser before"),
        serde_json::to_string(&body_after).expect("ser after"),
        "build_body before and after JSONL save+reload must be byte-for-byte identical"
    );

    // Appending a next-turn user message after reload must preserve the earlier prefix identically.
    let body_next_before_msgs = body_before["messages"].as_array().expect("msgs");
    let body_next_after = build_from(
        &reloaded,
        Some(Message::user_text("follow-up after restart")),
    );
    let after_msgs = body_next_after["messages"].as_array().expect("after msgs");
    assert_eq!(
        body_before["system"], body_next_after["system"],
        "system blocks must remain byte-identical"
    );
    assert_eq!(
        body_before["tools"], body_next_after["tools"],
        "tools must remain byte-identical"
    );
    assert_eq!(
        body_before["output_config"], body_next_after["output_config"],
        "output_config.effort must remain byte-identical"
    );
    assert_eq!(
        body_next_before_msgs[0], after_msgs[0],
        "messages[0] (BP2) must remain byte-identical"
    );
    assert_eq!(
        body_next_before_msgs[1], after_msgs[1],
        "assistant thinking + opaque + tool_use blocks must remain byte-identical after reload"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
