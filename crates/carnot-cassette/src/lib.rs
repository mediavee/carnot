//! Portable deterministic Record / Replay cassettes for Carnot.
//!
//! Implemented strictly as thin wrappers around `carnot_ai::Provider` and
//! `carnot_tools::ToolWrapper` — zero coupling or bloat inside `carnot-agent`.
//!
//! - **Record:** captures every LLM request/response exchange and every `tool_use`/`tool_result`
//!   into a single portable `.cassette.jsonl` file with BLAKE3 content-addressed blob deduplication
//!   (linking `.carnot/h/<hash>.log` `carnot-cas` spills directly without duplicating payloads) and
//!   default secret redaction.
//! - **Replay:** re-runs the frozen world completely offline at `$0.00` (zero network, zero disk
//!   writes, zero shell execution), or forks live at turn `N` (`ReplayConfig::fork_at_turn`)
//!   keeping turns `1..N-1` frozen while switching to a live provider/model/prompt and live tools.

pub mod format;
pub mod recorder;
pub mod replayer;

pub use format::{
    BlobEncoding, CASSETTE_VERSION, Cassette, CassetteEntry, CassetteHeader, CassetteSummary,
    CassetteTurnOverview, RecordedLlmTurn, RecordedProviderError, RecordedToolCall,
};
pub use recorder::{CassetteRecorder, RecordConfig, RecordingProvider, RecordingToolWrapper};
pub use replayer::{
    ReplayConfig, ReplayDrift, ReplayHandle, ReplayProvider, ReplayReport, ReplayToolWrapper,
};

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_ai::{
        Provider, ProviderRequest, StreamEvent,
        faux::{FauxProvider, ScriptedTurn},
    };
    use carnot_cas::CasStore;
    use carnot_core::{CacheTtl, Message, NativeWebConfig, ReasoningEffort, ToolOutput, ToolSpec};
    use carnot_tools::{BoxFuture, Tool, ToolRegistry};
    use serde_json::json;
    use std::fs;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio_util::sync::CancellationToken;

    #[derive(Debug)]
    struct CountingEchoTool {
        calls: Arc<AtomicUsize>,
        cas: Arc<CasStore>,
    }

    impl Tool for CountingEchoTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "Echo".into(),
                description: "Echoes text and optionally spills to CAS".into(),
                input_schema: json!({"type": "object", "properties": {"text": {"type": "string"}}}),
                defer_loading: false,
            }
        }

        fn execute(
            &self,
            input: serde_json::Value,
            _cancel: CancellationToken,
        ) -> BoxFuture<'_, carnot_core::Result<ToolOutput>> {
            let calls = Arc::clone(&self.calls);
            let cas = Arc::clone(&self.cas);
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                let txt = input
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let handle = cas.put_text(&format!("spilled:{txt}\n"))?;
                Ok(
                    ToolOutput::ok_text(format!("echo:{txt} handle={}", handle.rel_path))
                        .with_details(json!({"handle": handle.rel_path})),
                )
            })
        }
    }

    fn sample_request(model: &str, prefix_hash: &str, messages: Vec<Message>) -> ProviderRequest {
        ProviderRequest {
            model: model.to_string(),
            static_system_prompt: "Static system prompt.".to_string(),
            tools: vec![ToolSpec {
                name: "Echo".into(),
                description: "Echoes text".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
            }],
            prefix_hash: prefix_hash.to_string(),
            session_id: "sess-1".to_string(),
            messages: messages.into_iter().map(Arc::new).collect(),
            checkpoint_index: None,
            cache_ttl: CacheTtl::Hybrid,
            effort: ReasoningEffort::High,
            max_output_tokens: 1024,
            skip_tail_cache_write: false,
            native_web: NativeWebConfig::default(),
            ephemeral_tail_notes: Vec::new(),
            diagnosis_session_id: None,
        }
    }

    async fn drain_done(
        mut rx: tokio::sync::mpsc::Receiver<StreamEvent>,
    ) -> (Message, carnot_core::Usage) {
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::Done { message, usage, .. } = ev {
                return (message, usage);
            }
        }
        panic!("stream ended without Done");
    }

    #[tokio::test]
    async fn record_deduplicates_blake3_blobs_links_cas_redacts_secrets_and_replays_offline() {
        let dir = std::env::temp_dir().join(format!("carnot-cassette-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let cassette_path = dir.join("run.cassette.jsonl");
        let cas = Arc::new(CasStore::open(&dir).expect("cas"));

        let faux = Arc::new(FauxProvider::new(vec![
            ScriptedTurn::tool_calls(vec![
                ("c1", "Echo", json!({"text": "hello"})),
                ("c2", "Echo", json!({"text": "hello"})),
            ]),
            ScriptedTurn::text("Final reply with sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456"),
        ]));

        let recorder = CassetteRecorder::create(
            cassette_path.clone(),
            Some(Arc::clone(&cas)),
            RecordConfig::default(),
        )
        .expect("create recorder");
        let rec_provider = recorder.wrap_provider(Arc::clone(&faux) as Arc<dyn Provider>);

        let live_calls = Arc::new(AtomicUsize::new(0));
        let mut reg = ToolRegistry::with_canonical_lid_tools(
            &carnot_core::CarnotConfig::new(dir.clone()),
            Arc::clone(&cas),
        );
        reg.set_wrapper(recorder.tool_wrapper());
        reg.register(Arc::new(CountingEchoTool {
            calls: Arc::clone(&live_calls),
            cas: Arc::clone(&cas),
        }));

        // Turn 1: LLM calls Echo twice with identical payload -> CAS blob + tool output deduplicated!
        let req1 = sample_request(
            "claude-sonnet-5-5",
            "pfx-abc",
            vec![Message::user_text("Run echo")],
        );
        let rx1 = rec_provider
            .stream(req1, CancellationToken::new())
            .await
            .expect("t1");
        let (m1, _) = drain_done(rx1).await;
        assert!(m1.has_tool_use());

        let echo = reg.get("Echo").expect("Echo");
        let out1 = echo
            .execute_with_id("c1", json!({"text": "hello"}), CancellationToken::new())
            .await
            .expect("c1");
        let out2 = echo
            .execute_with_id("c2", json!({"text": "hello"}), CancellationToken::new())
            .await
            .expect("c2");
        assert_eq!(out1.text_only(), out2.text_only());
        assert_eq!(live_calls.load(Ordering::SeqCst), 2);

        // Turn 2: Final response containing a secret (must be redacted in cassette).
        let req2 = sample_request(
            "claude-sonnet-5-5",
            "pfx-abc",
            vec![Message::user_text("Run echo"), m1],
        );
        let rx2 = rec_provider
            .stream(req2, CancellationToken::new())
            .await
            .expect("t2");
        let _ = drain_done(rx2).await;

        // Verify cassette file on disk: secrets redacted, BLAKE3 blobs deduplicated, CAS linked!
        let raw_file = fs::read_to_string(&cassette_path).expect("read cassette");
        assert!(
            !raw_file.contains("sk-ant-api03-"),
            "secret must be redacted from recorded cassette"
        );
        assert!(raw_file.contains("[REDACTED:ANTHROPIC_KEY]"));

        let loaded = Arc::new(Cassette::load(&cassette_path).expect("load cassette"));
        assert_eq!(loaded.llm_turns.len(), 2);
        assert_eq!(loaded.tool_calls.len(), 2);
        assert_eq!(
            loaded.tool_calls[0].output_blob, loaded.tool_calls[1].output_blob,
            "identical tool outputs must share a single BLAKE3 blob hash"
        );
        assert_eq!(
            loaded.cas_blob_paths.len(),
            1,
            "identical CAS spills must be linked once by BLAKE3 hash"
        );
        assert_eq!(
            loaded.extract_user_prompts().expect("prompts"),
            vec!["Run echo".to_string()]
        );

        // Replay offline at $0: live tool counter MUST stay 0!
        let replay_calls = Arc::new(AtomicUsize::new(0));
        let handle = ReplayHandle::from_cassette(
            Arc::clone(&loaded),
            ReplayConfig {
                strict: true,
                ..ReplayConfig::default()
            },
        );
        let rep_provider = handle.provider(None, None);
        let mut rep_reg = ToolRegistry::with_canonical_lid_tools(
            &carnot_core::CarnotConfig::new(dir.clone()),
            Arc::clone(&cas),
        );
        rep_reg.set_wrapper(handle.tool_wrapper());
        rep_reg.register(Arc::new(CountingEchoTool {
            calls: Arc::clone(&replay_calls),
            cas: Arc::clone(&cas),
        }));

        let r1 = rep_provider
            .stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-abc",
                    vec![Message::user_text("Run echo")],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("rep t1");
        let (rm1, u1) = drain_done(r1).await;
        assert_eq!(u1.cost_usd, 0.0, "offline replay must bill $0.00");
        assert!(rm1.has_tool_use());

        // Execute tool calls in REVERSE order (c2 then c1) to prove parallel-order determinism!
        let rep_echo = rep_reg.get("Echo").expect("Echo");
        let ro2 = rep_echo
            .execute_with_id("c2", json!({"text": "hello"}), CancellationToken::new())
            .await
            .expect("rep c2");
        let ro1 = rep_echo
            .execute_with_id("c1", json!({"text": "hello"}), CancellationToken::new())
            .await
            .expect("rep c1");
        assert_eq!(ro1.text_only(), out1.text_only());
        assert_eq!(ro2.text_only(), out2.text_only());
        assert_eq!(
            replay_calls.load(Ordering::SeqCst),
            0,
            "offline replay must NOT execute live tool"
        );

        let r2 = rep_provider
            .stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-abc",
                    vec![Message::user_text("Run echo"), rm1],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("rep t2");
        let (rm2, u2) = drain_done(r2).await;
        assert_eq!(u2.cost_usd, 0.0);
        assert!(rm2.text_concat().contains("[REDACTED:ANTHROPIC_KEY]"));

        let report = handle.report();
        assert_eq!(report.replayed_llm_turns, 2);
        assert_eq!(report.live_llm_turns, 0);
        assert_eq!(report.replayed_tool_calls, 2);
        assert_eq!(report.live_tool_calls, 0);
        assert!(
            report.drifts.is_empty(),
            "unexpected replay drifts: {:?}",
            report.drifts
        );

        // Tamper with cassette file -> BLAKE3 integrity check MUST fail closed!
        let tampered = raw_file.replace("Static system prompt.", "Tampered system prompt.");
        let tampered_path = dir.join("tampered.cassette.jsonl");
        fs::write(&tampered_path, tampered).expect("write tampered");
        assert!(
            Cassette::load(&tampered_path).is_err(),
            "corrupted blob must fail BLAKE3 verification"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn fork_at_turn_2_keeps_turn_1_frozen_and_switches_to_live_provider_and_tools() {
        let dir =
            std::env::temp_dir().join(format!("carnot-cassette-fork-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let cassette_path = dir.join("fork.cassette.jsonl");
        let cas = Arc::new(CasStore::open(&dir).expect("cas"));

        // Record a 2-turn cassette
        let orig_faux = Arc::new(FauxProvider::new(vec![
            ScriptedTurn::tool_calls(vec![("c1", "Echo", json!({"text": "turn1"}))]),
            ScriptedTurn::text("Original turn 2 reply"),
        ]));
        let recorder = CassetteRecorder::create(
            cassette_path.clone(),
            Some(Arc::clone(&cas)),
            RecordConfig::default(),
        )
        .expect("recorder");
        let rp = recorder.wrap_provider(orig_faux);
        let rec_calls = Arc::new(AtomicUsize::new(0));
        let mut reg = ToolRegistry::with_canonical_lid_tools(
            &carnot_core::CarnotConfig::new(dir.clone()),
            Arc::clone(&cas),
        );
        reg.set_wrapper(recorder.tool_wrapper());
        reg.register(Arc::new(CountingEchoTool {
            calls: Arc::clone(&rec_calls),
            cas: Arc::clone(&cas),
        }));

        let _ = drain_done(
            rp.stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-1",
                    vec![Message::user_text("Start")],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("t1"),
        )
        .await;
        let _ = reg
            .get("Echo")
            .expect("Echo")
            .execute_with_id("c1", json!({"text": "turn1"}), CancellationToken::new())
            .await
            .expect("c1");
        let _ = drain_done(
            rp.stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-1",
                    vec![Message::user_text("Start")],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("t2"),
        )
        .await;

        // Now fork at turn 2 with a NEW live provider + model override + fork_prompt!
        let loaded = Arc::new(Cassette::load(&cassette_path).expect("load"));
        let live_faux = Arc::new(FauxProvider::new(vec![ScriptedTurn::text(
            "Forked live reply from opus",
        )]));
        let fork_calls = Arc::new(AtomicUsize::new(0));
        let handle = ReplayHandle::from_cassette(
            loaded,
            ReplayConfig {
                fork_at_turn: Some(2),
                fork_prompt: Some("Switch to alternative plan B".into()),
                strict: false,
                freeze_tools_after_fork: false,
            },
        );
        let fp = handle.provider(
            Some(Arc::clone(&live_faux) as Arc<dyn Provider>),
            Some("claude-opus-5-5".into()),
        );
        let mut fork_reg = ToolRegistry::with_canonical_lid_tools(
            &carnot_core::CarnotConfig::new(dir.clone()),
            Arc::clone(&cas),
        );
        fork_reg.set_wrapper(handle.tool_wrapper());
        fork_reg.register(Arc::new(CountingEchoTool {
            calls: Arc::clone(&fork_calls),
            cas: Arc::clone(&cas),
        }));

        // Turn 1: FROZEN (live provider NOT called, live tool NOT called!)
        let _ = drain_done(
            fp.stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-1",
                    vec![Message::user_text("Start")],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("fork t1"),
        )
        .await;
        let t1_tool = fork_reg
            .get("Echo")
            .expect("Echo")
            .execute_with_id("c1", json!({"text": "turn1"}), CancellationToken::new())
            .await
            .expect("fork t1 tool");
        assert!(t1_tool.text_only().contains("echo:turn1"));
        assert_eq!(fork_calls.load(Ordering::SeqCst), 0);
        assert!(
            live_faux.recorded_requests().is_empty(),
            "frozen turn 1 must not invoke live provider"
        );

        // Turn 2: LIVE! Uses live provider with model override & fork_prompt, and live tools!
        let (m2, _) = drain_done(
            fp.stream(
                sample_request(
                    "claude-sonnet-5-5",
                    "pfx-1",
                    vec![Message::user_text("Start")],
                ),
                CancellationToken::new(),
            )
            .await
            .expect("fork t2"),
        )
        .await;
        assert_eq!(m2.text_concat(), "Forked live reply from opus");
        let live_reqs = live_faux.recorded_requests();
        assert_eq!(live_reqs.len(), 1);
        assert_eq!(live_reqs[0].model, "claude-opus-5-5");
        assert!(
            live_reqs[0]
                .ephemeral_tail_notes
                .iter()
                .any(|n| n.contains("Switch to alternative plan B")),
            "fork_prompt must be injected on live forked turn"
        );

        let _ = fork_reg
            .get("Echo")
            .expect("Echo")
            .execute_with_id("c2", json!({"text": "live_call"}), CancellationToken::new())
            .await
            .expect("fork t2 live tool");
        assert_eq!(fork_calls.load(Ordering::SeqCst), 1);

        let report = handle.report();
        assert!(report.forked);
        assert_eq!(report.replayed_llm_turns, 1);
        assert_eq!(report.live_llm_turns, 1);
        assert_eq!(report.replayed_tool_calls, 1);
        assert_eq!(report.live_tool_calls, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
