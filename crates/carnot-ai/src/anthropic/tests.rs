use super::*;
use carnot_core::{
    CacheTtl, ContentBlock, Message, ReasoningEffort, Role, ToolResultBlock, ToolSpec,
};
use serde_json::{Value, json};

#[test]
fn places_four_cache_breakpoints_and_skips_thinking_blocks() {
    let p = AnthropicProvider::new("test-key".into());
    let mut req = cache_request(vec![
        Message::user_text("turn 1 workspace facts"),
        Message::assistant_text("step 1"),
        Message::user_text("checkpoint"),
        Message::system_note("receipt"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Thinking {
                thinking: "plan".into(),
                signature: Some("sig-1".into()),
                origin: Some(ContentOrigin::new(
                    "anthropic-messages",
                    "anthropic",
                    "claude-opus-5-5",
                )),
            }],
        },
    ]);
    req.checkpoint_index = Some(2);
    for (mode, expected) in [
        (CacheTtl::Long, ["1h"; 4]),
        (CacheTtl::Hybrid, ["1h", "1h", "5m", "5m"]),
    ] {
        req.cache_ttl = mode;
        let has_thinking = mode == CacheTtl::Long;
        if !has_thinking {
            req.model = "claude-sonnet-5-5".into();
            req.messages[3] = Arc::new(Message::assistant_text("step 2"));
            req.messages[4] = Arc::new(Message::user_text("rolling tail"));
        }
        let body = p.build_body(&req);
        let tail = if has_thinking {
            // The signed thinking-only tail is sent, and BP4 falls back to the system note.
            assert_eq!(body["messages"][3]["role"], "system");
            assert_eq!(body["messages"][4]["content"][0]["type"], "thinking");
            assert_eq!(body["messages"][4]["content"][0]["signature"], "sig-1");
            assert!(
                body.pointer("/messages/4/content/0/cache_control")
                    .is_none()
            );
            "/messages/3/content/0/cache_control/ttl"
        } else {
            "/messages/4/content/0/cache_control/ttl"
        };
        assert!(body.pointer("/tools/0/cache_control").is_none());
        for (path, ttl) in [
            "/system/0/cache_control/ttl",
            "/messages/0/content/0/cache_control/ttl",
            "/messages/2/content/0/cache_control/ttl",
            tail,
        ]
        .into_iter()
        .zip(expected)
        {
            assert_eq!(
                body.pointer(path).and_then(Value::as_str),
                Some(ttl),
                "{mode:?} at {path}"
            );
        }
        assert_eq!(body.to_string().matches("\"cache_control\"").count(), 4);
    }
}

#[test]
fn skip_tail_cache_write_keeps_warm_prefix_without_writing_dead_tail() {
    let p = AnthropicProvider::new("test-key".into());
    let mut req = server_call_request(vec![
        Message::user_text("u0"),
        Message::assistant_text("a0"),
        Message::user_text("u1_warm"),
        Message::assistant_text("a1_new"),
        Message::user_text("u2_compact_prompt"),
    ]);
    req.model = "claude-sonnet-5-5".into();
    req.checkpoint_index = Some(0);
    req.cache_ttl = CacheTtl::Hybrid;
    req.effort = ReasoningEffort::Low;
    req.max_output_tokens = 64_000;
    req.skip_tail_cache_write = true;
    let body = p.build_body(&req);
    assert_eq!(cache_marks(&body), [(0, 0), (2, 0)]);
}

#[test]
fn exhaustive_cache_control_invariants_never_violate_anthropic_rules() {
    let p = AnthropicProvider::new("test-key".into());
    let tool_sets: Vec<(Vec<ToolSpec>, carnot_core::NativeWebConfig)> = vec![
        (vec![], carnot_core::NativeWebConfig::default()),
        (
            vec![
                ToolSpec {
                    name: "Read".into(),
                    description: "Read".into(),
                    input_schema: json!({"type": "object"}),
                    defer_loading: false,
                },
                ToolSpec {
                    name: "mcp__srv__tool".into(),
                    description: "Deferred".into(),
                    input_schema: json!({"type": "object"}),
                    defer_loading: true,
                },
            ],
            carnot_core::NativeWebConfig {
                search: true,
                fetch: true,
                ..Default::default()
            },
        ),
    ];

    // Diverse message shapes: plain user, thinking+tool_use assistant, tool_result user,
    // mid-conversation Role::System notes, and redacted_thinking-only assistant edge cases.
    let sample_pool: Vec<Arc<Message>> = vec![
        Arc::new(Message::user_text("turn 1 AGENTS.md + workspace facts")),
        Arc::new(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "plan".into(),
                    signature: Some("sig1".into()),
                    origin: Some(ContentOrigin::new(
                        "anthropic-messages",
                        "anthropic",
                        "claude-sonnet-5-5",
                    )),
                },
                ContentBlock::ToolUse {
                    id: "tu_1".into(),
                    name: "Read".into(),
                    input: json!({"file_path": "a.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                },
            ],
        }),
        Arc::new(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tu_1".into(),
                content: vec![ToolResultBlock::text("fn main() {}")],
                is_error: false,
            }],
        }),
        Arc::new(Message::system_note("[worker-update untrusted]\nping")),
        Arc::new(Message::assistant_text("step 2 answer")),
        Arc::new(Message::user_text("follow-up user turn")),
        Arc::new(Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Opaque {
                    raw: json!({"type": "redacted_thinking", "data": "abc"}),
                    origin: Some(ContentOrigin::new(
                        "anthropic-messages",
                        "anthropic",
                        "claude-sonnet-5-5",
                    )),
                },
                ContentBlock::Text {
                    text: "visible reply".into(),
                },
            ],
        }),
        Arc::new(Message::user_text("final compaction prompt")),
    ];

    let mut checked_cases = 0usize;
    for (tools, native_web) in &tool_sets {
        for ttl in [CacheTtl::Short, CacheTtl::Long, CacheTtl::Hybrid] {
            for skip_tail in [false, true] {
                for len in 0..=sample_pool.len() {
                    let msgs = sample_pool[..len].to_vec();
                    let mut cps: Vec<Option<usize>> = vec![None];
                    for cp in 0..=len {
                        cps.push(Some(cp));
                    }
                    for cp in cps {
                        let req = ProviderRequest {
                            model: "claude-sonnet-5-5".into(),
                            static_system_prompt: "STATIC".into(),
                            tools: tools.clone(),
                            prefix_hash: "ph".into(),
                            session_id: "sess".into(),
                            messages: msgs.clone(),
                            checkpoint_index: cp,
                            cache_ttl: ttl,
                            effort: ReasoningEffort::High,
                            max_output_tokens: 32_768,
                            skip_tail_cache_write: skip_tail,
                            disable_tool_use: false,
                            native_web: native_web.clone(),
                            ephemeral_tail_notes: Vec::new(),
                            diagnosis_session_id: None,
                            sticky_turn_id: None,
                        };
                        let body = p.build_body(&req);

                        // Collect every cache_control in Anthropic wire evaluation order:
                        // tools -> system -> messages
                        let mut seen_ttls: Vec<String> = Vec::new();
                        if let Some(t_arr) = body.get("tools").and_then(Value::as_array) {
                            for t in t_arr {
                                assert!(
                                    t.get("cache_control").is_none(),
                                    "no tool (server or custom) should carry cache_control"
                                );
                            }
                        }
                        if let Some(s_arr) = body.get("system").and_then(Value::as_array) {
                            for sb in s_arr {
                                if let Some(cc) = sb.get("cache_control") {
                                    seen_ttls.push(
                                        cc.get("ttl")
                                            .and_then(Value::as_str)
                                            .unwrap_or("5m")
                                            .to_string(),
                                    );
                                }
                            }
                        }
                        if let Some(m_arr) = body.get("messages").and_then(Value::as_array) {
                            for m in m_arr {
                                if let Some(c_arr) = m.get("content").and_then(Value::as_array) {
                                    for blk in c_arr {
                                        if let Some(cc) = blk.get("cache_control") {
                                            let btype = blk
                                                .get("type")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            assert!(
                                                !matches!(
                                                    btype,
                                                    "thinking"
                                                        | "redacted_thinking"
                                                        | "server_tool_use"
                                                ),
                                                "cache_control must NEVER land on {btype}"
                                            );
                                            seen_ttls.push(
                                                cc.get("ttl")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or("5m")
                                                    .to_string(),
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        // Invariant 1: Anthropic hard maximum of 4 cache_control blocks
                        assert!(
                            seen_ttls.len() <= 4,
                            "exceeded 4 cache_control blocks ({seen_ttls:?}) for ttl={ttl:?} skip={skip_tail} len={len} cp={cp:?}"
                        );
                        // Invariant 2: strictly non-increasing TTL order (1h NEVER after 5m!)
                        let mut saw_5m = false;
                        for t in &seen_ttls {
                            if t == "5m" {
                                saw_5m = true;
                            } else if t == "1h" {
                                assert!(
                                    !saw_5m,
                                    "INVALID Anthropic TTL order (1h after 5m): {seen_ttls:?} for ttl={ttl:?} skip={skip_tail} len={len} cp={cp:?}"
                                );
                            }
                        }
                        checked_cases += 1;
                    }
                }
            }
        }
    }
    assert!(checked_cases >= 500, "checked {checked_cases} combinations");
}

#[test]
fn effort_never_preserves_cache_because_it_is_rendered_into_the_prompt() {
    let p = AnthropicProvider::new("test-key".into());
    for model in [
        "claude-fable-5-2",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-4-5",
        "unknown-budget-model",
    ] {
        assert!(
            !p.effort_preserves_cache(model),
            "a mid-session effort change must count as a cache break on {model}"
        );
    }
    // The effort does reach the request, so two efforts are two different prompts.
    let mut req = warm_request("claude-opus-5-5");
    let high = p.build_body(&req);
    req.effort = ReasoningEffort::Low;
    let low = p.build_body(&req);
    assert_eq!(high["output_config"]["effort"], "high");
    assert_eq!(low["output_config"]["effort"], "low");
}

fn cache_request(messages: Vec<Message>) -> ProviderRequest {
    ProviderRequest {
        tools: vec![ToolSpec {
            name: "Read".into(),
            description: "Read file".into(),
            input_schema: json!({"type": "object"}),
            defer_loading: false,
        }],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        ..server_call_request(messages)
    }
}

fn warm_request(model: &str) -> ProviderRequest {
    let [call, result] = tool_turn("t1");
    ProviderRequest {
        model: model.into(),
        static_system_prompt: "STATIC SYSTEM PROMPT".into(),
        session_id: "sess-warm".into(),
        ..cache_request(vec![Message::user_text("turn 1 task"), call, result])
    }
}

#[test]
fn keep_warm_body_is_the_live_request_asking_for_no_output() {
    let p = AnthropicProvider::new("test-key".into());
    let req = warm_request("claude-fable-5-2");
    let live = p.build_body(&req);
    let warm = p.keep_warm_body(&req).expect("adaptive-thinking model");

    assert_eq!(warm["max_tokens"], 0);
    assert_eq!(warm["stream"], false);
    assert!(warm.get("stop_sequences").is_none());
    // Everything rendered into the prompt, breakpoints included, is byte-identical.
    for key in [
        "model",
        "system",
        "tools",
        "messages",
        "thinking",
        "output_config",
    ] {
        assert_eq!(
            serde_json::to_string(&warm[key]).expect("json"),
            serde_json::to_string(&live[key]).expect("json"),
            "`{key}` must match the request being refreshed"
        );
    }
    assert_eq!(cache_marks(&warm), cache_marks(&live));
    assert!(
        !cache_marks(&warm).is_empty(),
        "the refresh must read at the breakpoints"
    );

    // Extended thinking rejects a zero-token budget: no refresh on budget-thinking models.
    assert!(p.max_output_affects_cache("claude-haiku-4-5"));
    assert!(
        p.keep_warm_body(&warm_request("claude-haiku-4-5"))
            .is_none()
    );
}

type RawRequests = Arc<std::sync::Mutex<Vec<String>>>;

/// A local HTTP/1.1 server answering each request with the next `(status, body)`; `None`
/// holds the connection open without answering.
async fn spawn_json_mock(responses: Vec<Option<(u16, String)>>) -> (String, RawRequests) {
    use tokio::io::AsyncWriteExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let base_url = format!("http://{}", listener.local_addr().expect("addr"));
    let captured: RawRequests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&captured);
    tokio::spawn(async move {
        let mut queue = std::collections::VecDeque::from(responses);
        while let Ok((mut stream, _)) = listener.accept().await {
            let (_, headers, body) = crate::test_support::read_http_request(&mut stream).await;
            sink.lock()
                .expect("captured")
                .push(format!("{headers}{body}"));
            match queue.pop_front().flatten() {
                Some((status, body)) => {
                    let raw = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(raw.as_bytes()).await;
                }
                None => {
                    tokio::spawn(async move {
                        let _keep_open = stream;
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    });
                }
            }
        }
    });
    (base_url, captured)
}

#[tokio::test]
async fn keep_warm_bills_one_cache_read_and_touches_no_stream_state() {
    let refreshed = json!({
        "id": "msg_refresh",
        "type": "message",
        "role": "assistant",
        "content": [],
        "stop_reason": "max_tokens",
        "usage": {
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 40_000,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens": 0
        }
    })
    .to_string();
    let (base_url, captured) = spawn_json_mock(vec![
        Some((200, refreshed)),
        Some((
            529,
            r#"{"type":"error","error":{"type":"overloaded_error"}}"#.into(),
        )),
    ])
    .await;
    let p =
        AnthropicProvider::with_base_url("test-key".into(), base_url).with_cache_diagnosis(true);
    p.last_message_id
        .lock()
        .expect("ids")
        .insert("sess-warm".into(), "msg_previous_turn".into());
    let req = warm_request("claude-fable-5-2");

    let usage = p
        .keep_warm(&req, CancellationToken::new())
        .await
        .expect("refresh")
        .expect("usage");
    assert_eq!(usage.cache_read_tokens, 40_000);
    assert_eq!(usage.output_tokens, 0);
    assert_eq!(usage.cache_write_5m_tokens + usage.cache_write_1h_tokens, 0);
    // 40K tokens read at $8/MTok x 0.025.
    assert!(
        (usage.cost_usd - 0.008).abs() < 1e-9,
        "cost {}",
        usage.cost_usd
    );

    let raw = captured.lock().expect("captured")[0].clone();
    assert!(raw.starts_with("POST /v1/messages "), "{raw}");
    assert!(raw.to_ascii_lowercase().contains("x-api-key: test-key"));
    let body: Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").expect("body").1).expect("json body");
    assert_eq!(body["max_tokens"], 0);
    assert_eq!(body["stream"], false);
    assert!(body.get("diagnostics").is_none());
    assert_eq!(
        p.last_message_id
            .lock()
            .expect("ids")
            .get("sess-warm")
            .map(String::as_str),
        Some("msg_previous_turn"),
        "a refresh must not replace the reply id cache diagnosis compares against"
    );

    // A provider error is returned, never swallowed as a successful refresh.
    let err = p
        .keep_warm(&req, CancellationToken::new())
        .await
        .expect_err("overloaded");
    assert!(err.to_string().contains("529"), "{err}");

    // Budget-thinking models send nothing at all.
    let skipped = p
        .keep_warm(&warm_request("claude-haiku-4-5"), CancellationToken::new())
        .await
        .expect("skip");
    assert_eq!(skipped, None);
    assert_eq!(captured.lock().expect("captured").len(), 2);
}

#[tokio::test]
async fn keep_warm_stops_as_soon_as_it_is_cancelled() {
    let (base_url, captured) = spawn_json_mock(vec![None]).await;
    let p = AnthropicProvider::with_base_url("test-key".into(), base_url);
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        stop.cancel();
    });
    let started = std::time::Instant::now();
    let res = p.keep_warm(&warm_request("claude-fable-5-2"), cancel).await;
    assert!(matches!(res, Err(CarnotError::Cancelled)), "got {res:?}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "cancellation must not wait for the 15 s timeout"
    );
    assert_eq!(captured.lock().expect("captured").len(), 1);
}

#[test]
fn sse_frame_finder_handles_crlf_and_lf() {
    assert_eq!(find_sse_frame_end(b"data: {}\n\nrest"), Some((8, 2)));
    assert_eq!(find_sse_frame_end(b"data: {}\r\n\r\nrest"), Some((8, 4)));
}

#[test]
fn ephemeral_tail_notes_never_capture_cache_breakpoints_on_turn1_or_multiturn() {
    let p = AnthropicProvider::new("test-key".into());
    // Turn 1: BP2 (1h) must stay on persisted user prompt, ephemeral note uncached after it!
    let req_t1 = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        messages: vec![Arc::new(Message::user_text("persisted turn 1 goal"))],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        max_output_tokens: 4096,
        ephemeral_tail_notes: vec!["[ephemeral] unattended turn".into()],
        ..server_call_request(Vec::new())
    };
    let b1 = p.build_body(&req_t1);
    assert!(b1.pointer("/messages/0/content/0/cache_control").is_some());
    assert_eq!(
        b1.pointer("/messages/0/content/1/text")
            .and_then(Value::as_str),
        Some("[ephemeral] unattended turn")
    );
    assert!(
        b1.pointer("/messages/0/content/1/cache_control").is_none(),
        "ephemeral tail note must NEVER receive cache_control on Turn 1"
    );

    // Multi-turn: BP4 (5m) must sit on persisted tool result / user turn, NOT ephemeral note!
    let req_t2 = ProviderRequest {
        messages: vec![
            Arc::new(Message::user_text("persisted turn 1 goal")),
            Arc::new(Message::assistant_text("step 1")),
            Arc::new(Message::user_text("persisted turn 2")),
        ],
        ..req_t1
    };
    let b2 = p.build_body(&req_t2);
    // Persisted Turn-1 block is byte-identical between Turn 1 and Turn 2!
    assert_eq!(
        b1.pointer("/messages/0/content/0"),
        b2.pointer("/messages/0/content/0")
    );
    assert!(b2.pointer("/messages/2/content/0/cache_control").is_some());
    assert!(
        b2.pointer("/messages/2/content/1/cache_control").is_none(),
        "ephemeral tail note must NEVER capture rolling BP4 on multi-turn runs"
    );
}

#[test]
fn ephemeral_tail_notes_join_a_trailing_system_turn() {
    let p = AnthropicProvider::new("test-key".into());
    let req = ProviderRequest {
        messages: vec![
            Arc::new(Message::user_text("goal")),
            Arc::new(Message {
                role: Role::Assistant,
                provenance: carnot_core::PromptProvenance::Directive,
                content: vec![ContentBlock::ToolUse {
                    id: "tu_1".into(),
                    name: "Read".into(),
                    input: json!({}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                }],
            }),
            Arc::new(Message {
                role: Role::User,
                provenance: carnot_core::PromptProvenance::Directive,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "tu_1".into(),
                    content: vec![ToolResultBlock::text("ok")],
                    is_error: false,
                }],
            }),
            Arc::new(Message::system_note("message queued while the turn ran")),
        ],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        max_output_tokens: 4096,
        ephemeral_tail_notes: vec!["[ephemeral] unattended turn".into()],
        ..server_call_request(Vec::new())
    };
    let body = p.build_body(&req);
    let messages = body["messages"].as_array().expect("messages array");
    let last = messages.last().expect("last message");
    assert_eq!(
        last["role"], "system",
        "no user turn may follow the system turn"
    );
    assert_eq!(
        last["content"][0]["text"],
        "message queued while the turn ran"
    );
    assert!(last["content"][0].get("cache_control").is_some());
    assert_eq!(last["content"][1]["text"], "[ephemeral] unattended turn");
    assert!(last["content"][1].get("cache_control").is_none());
}

#[test]
fn unanswered_server_tool_use_is_not_replayed() {
    let p = AnthropicProvider::new("test-key".into());
    let origin = Some(carnot_core::ContentOrigin {
        api: API_ID.into(),
        provider: "anthropic".into(),
        model: "claude-opus-5-5".into(),
    });
    let server_use = |id: &str| ContentBlock::Opaque {
        raw: json!({"type": "server_tool_use", "id": id, "name": "web_search", "input": {}}),
        origin: origin.clone(),
    };
    let req = ProviderRequest {
        messages: vec![
            Arc::new(Message::user_text("go")),
            Arc::new(Message {
                role: Role::Assistant,
                provenance: carnot_core::PromptProvenance::Directive,
                content: vec![
                    server_use("srvtoolu_answered"),
                    ContentBlock::Opaque {
                        raw: json!({
                            "type": "web_search_tool_result",
                            "tool_use_id": "srvtoolu_answered",
                            "content": [],
                        }),
                        origin: origin.clone(),
                    },
                    ContentBlock::ToolUse {
                        id: "toolu_1".into(),
                        name: "Bash".into(),
                        input: json!({}),
                        invalid_json: None,
                        provider_meta: None,
                        origin: origin.clone(),
                    },
                    server_use("srvtoolu_orphan"),
                ],
            }),
            Arc::new(Message {
                role: Role::User,
                provenance: carnot_core::PromptProvenance::Directive,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "toolu_1".into(),
                    content: vec![ToolResultBlock::text("ok")],
                    is_error: false,
                }],
            }),
        ],
        ..server_call_request(Vec::new())
    };
    let body = p.build_body(&req);
    let ids: Vec<&str> = body
        .pointer("/messages/1/content")
        .and_then(Value::as_array)
        .expect("assistant content")
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("server_tool_use"))
        .filter_map(|b| b.get("id").and_then(Value::as_str))
        .collect();
    assert_eq!(
        ids,
        ["srvtoolu_answered"],
        "only the answered server call is replayed"
    );
}

fn server_call_request(messages: Vec<Message>) -> ProviderRequest {
    ProviderRequest {
        model: "claude-opus-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: Vec::new(),
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: messages.into_iter().map(Arc::new).collect(),
        checkpoint_index: None,
        cache_ttl: CacheTtl::Short,
        effort: ReasoningEffort::Medium,
        max_output_tokens: 32_768,
        skip_tail_cache_write: false,
        disable_tool_use: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
        diagnosis_session_id: None,
        sticky_turn_id: None,
    }
}

fn opaque(raw: Value) -> ContentBlock {
    ContentBlock::Opaque {
        raw,
        origin: Some(carnot_core::ContentOrigin {
            api: API_ID.into(),
            provider: "anthropic".into(),
            model: "claude-opus-5-5".into(),
        }),
    }
}

fn server_tool_use_ids(body: &Value) -> Vec<String> {
    body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
        .filter(|b| b["type"] == "server_tool_use")
        .filter_map(|b| b["id"].as_str().map(str::to_owned))
        .collect()
}

#[test]
fn server_call_answered_in_a_later_assistant_message_is_kept() {
    let p = AnthropicProvider::new("test-key".into());
    let req = server_call_request(vec![
        Message::user_text("go"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![opaque(
                json!({"type": "server_tool_use", "id": "srvtoolu_paused", "name": "web_search", "input": {}}),
            )],
        },
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                opaque(
                    json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_paused", "content": []}),
                ),
                ContentBlock::Text {
                    text: "done".into(),
                },
            ],
        },
    ]);
    assert_eq!(
        server_tool_use_ids(&p.build_body(&req)),
        ["srvtoolu_paused"],
        "a result in a later message answers the call"
    );
}

#[test]
fn pending_server_call_in_the_last_message_is_kept() {
    let p = AnthropicProvider::new("test-key".into());
    let req = server_call_request(vec![
        Message::user_text("go"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Text {
                    text: "searching".into(),
                },
                opaque(
                    json!({"type": "server_tool_use", "id": "srvtoolu_pending", "name": "web_search", "input": {}}),
                ),
            ],
        },
    ]);
    assert_eq!(
        server_tool_use_ids(&p.build_body(&req)),
        ["srvtoolu_pending"],
        "after pause_turn the API resumes the pending call"
    );
}

#[derive(Debug)]
struct MockWireHook;

impl super::AnthropicWireHook for MockWireHook {
    fn map_outgoing_tool_name<'a>(&self, name: &'a str) -> &'a str {
        if name == "read" { "Read" } else { name }
    }

    fn override_system_blocks(&self, first_user_text: &str) -> Option<Vec<Value>> {
        Some(vec![
            json!({"type": "text", "text": format!("hook-hdr:{first_user_text}")}),
            json!({"type": "text", "text": "hook-identity"}),
        ])
    }
}

#[test]
fn wire_hook_relocates_static_prompt_and_preserves_4slot_cache_ladder() {
    let p =
        AnthropicProvider::new("sk-ant-api03-test".into()).with_wire_hook(Arc::new(MockWireHook));
    let req = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        static_system_prompt: "Carnot static prompt.".into(),
        tools: vec![ToolSpec {
            name: "read".into(),
            description: "Read file".into(),
            input_schema: json!({"type": "object"}),
            defer_loading: false,
        }],
        prefix_hash: "p".into(),
        session_id: "s".into(),
        messages: vec![
            Arc::new(Message::user_text("hello hook")),
            Arc::new(Message {
                role: Role::Assistant,
                provenance: carnot_core::PromptProvenance::Directive,
                content: vec![ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "read".into(),
                    input: json!({"path": "a.rs"}),
                    invalid_json: None,
                    origin: None,
                    provider_meta: None,
                }],
            }),
            Arc::new(Message::user_text("follow up")),
        ],
        checkpoint_index: Some(1),
        cache_ttl: CacheTtl::Hybrid,
        max_output_tokens: 1024,
        ..server_call_request(Vec::new())
    };

    let body = p.build_body(&req);
    let sys = body["system"].as_array().expect("system array");
    assert_eq!(sys.len(), 2, "wire hook supplies 2 system blocks");
    assert_eq!(
        sys[0]["text"], "hook-hdr:hello hook",
        "first_user_text forwarded"
    );
    assert_eq!(sys[1]["text"], "hook-identity", "identity block preserved");
    assert_eq!(
        body["tools"][0]["name"], "Read",
        "wire hook maps outgoing tool declaration"
    );
    assert_eq!(
        body["messages"][0]["content"][0]["text"], "Carnot static prompt.",
        "static prompt relocated to first user message with BP1"
    );
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_some(),
        "relocated static prompt retains cache_control"
    );
    assert_eq!(
        body["messages"][1]["content"][0]["name"], "Read",
        "historical tool_use name mapped through wire hook"
    );
    // Count total cache_control breakpoints across the serialized body: must stay <= 4.
    let cc_count = body.to_string().matches("\"cache_control\"").count();
    assert!(
        cc_count <= 4,
        "must respect Anthropic 4-breakpoint limit (got {cc_count})"
    );
}

fn cache_marks(body: &Value) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (mi, m) in body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .enumerate()
    {
        for (bi, b) in m["content"].as_array().expect("content").iter().enumerate() {
            if b.get("cache_control").is_some() {
                out.push((mi, bi));
            }
        }
    }
    out
}

fn tool_turn(id: &str) -> [Message; 2] {
    [
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolUse {
                id: id.into(),
                name: "Read".into(),
                input: json!({"file_path": "a.rs"}),
                invalid_json: None,
                provider_meta: None,
                origin: None,
            }],
        },
        Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: id.into(),
                content: vec![ToolResultBlock::text("ok")],
                is_error: false,
            }],
        },
    ]
}

#[test]
fn bp3_lands_on_the_previous_request_tail() {
    let p = AnthropicProvider::new("test-key".into());
    let mut messages = vec![Message::user_text("turn 1")];
    for i in 0..3 {
        messages.extend(tool_turn(&format!("tu_{i}")));
    }
    let mut req = server_call_request(messages);
    // The previous request ended at message 4 (`tu_1` result); this one adds `tu_2`.
    req.checkpoint_index = Some(4);
    let body = p.build_body(&req);
    assert_eq!(cache_marks(&body), vec![(0, 0), (4, 0), (6, 0)]);
}

#[test]
fn bp3_marks_the_inherited_tail_inside_a_merged_fork_prompt() {
    let p = AnthropicProvider::new("test-key".into());
    let mut messages = vec![Message::user_text("turn 1")];
    messages.extend(tool_turn("tu_parent"));
    // Forked child: its prompt merges into the parent's last tool-result message.
    messages.push(Message::user_text("child task"));
    let mut req = server_call_request(messages);
    req.checkpoint_index = Some(2);
    let body = p.build_body(&req);
    assert_eq!(body["messages"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        cache_marks(&body),
        vec![(0, 0), (2, 0), (2, 1)],
        "BP3 on the parent's tail block, BP4 on the child prompt"
    );
}

#[test]
fn cache_diagnosis_previous_id_never_crosses_sessions() {
    let mut p = AnthropicProvider::new("test-key".into());
    p.cache_diagnosis = true;
    p.last_message_id
        .lock()
        .expect("lock")
        .insert("parent-sid".into(), "msg_parent".into());
    // A forked worker shares the parent's `session_id` (inherited cache key) but carries its own
    // `diagnosis_session_id`, so it must never send the parent's `previous_message_id`.
    let mut req = server_call_request(vec![Message::user_text("hi")]);
    req.session_id = "shared-cache-key".into();
    req.diagnosis_session_id = Some("fork-sid".into());
    assert!(p.build_body(&req).get("diagnostics").is_none());
    req.diagnosis_session_id = Some("parent-sid".into());
    assert_eq!(
        p.build_body(&req)["diagnostics"]["previous_message_id"],
        "msg_parent"
    );
}

#[test]
fn bp3_and_bp4_fall_back_when_target_has_no_cacheable_blocks() {
    let p = AnthropicProvider::new("test-key".into());
    // Checkpoint message encodes to empty (unsigned thinking stripped), and the rolling tail is
    // thinking-only; both BP3 and BP4 must fall back to earlier cacheable blocks instead of
    // disappearing.
    let messages = vec![
        Message::user_text("turn 1"),
        Message::assistant_text("step 1"),
        Message::user_text("step 1 user"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Thinking {
                thinking: "unsigned".into(),
                signature: None,
                origin: None,
            }],
        },
        Message::user_text("step 2 user"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::Thinking {
                thinking: "signed only".into(),
                signature: Some("sig-1".into()),
                origin: Some(ContentOrigin::new(
                    "anthropic-messages",
                    "anthropic",
                    "claude-opus-5-5",
                )),
            }],
        },
    ];
    let mut req = server_call_request(messages);
    req.checkpoint_index = Some(3);
    let body = p.build_body(&req);
    assert_eq!(
        cache_marks(&body),
        vec![(0, 0), (2, 0), (2, 1)],
        "empty checkpoint falls back to preceding user block, thinking-only tail falls back to merged user block"
    );
}

#[test]
fn gateway_session_affinity_header_only_sent_on_custom_base_url() {
    let direct_spec = crate::catalog::ResolvedProviderSpec::from_catalog(
        "anthropic",
        "anthropic-messages",
        "https://api.anthropic.com",
        crate::catalog::ResolvedAuth::None,
    );
    let direct = AnthropicProvider::from_spec(direct_spec);
    let req = server_call_request(vec![Message::user_text("hi")]);
    assert!(
        !direct
            .request_headers(&req)
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("x-session-affinity"))
    );

    let gateway_spec = crate::catalog::ResolvedProviderSpec::from_catalog(
        "anthropic",
        "anthropic-messages",
        "https://gateway.example.internal",
        crate::catalog::ResolvedAuth::None,
    );
    let gateway = AnthropicProvider::from_spec(gateway_spec);
    assert!(
        gateway
            .request_headers(&req)
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("x-session-affinity") && v.starts_with("carnot-"))
    );
}

#[test]
fn blank_text_blocks_are_not_replayed() {
    let p = AnthropicProvider::new("test-key".into());
    let text = |t: &str| ContentBlock::Text { text: t.into() };
    let req = server_call_request(vec![
        Message::user_text("go"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![text("before "), text(""), text(" \n"), text("after")],
        },
        Message::user_text("next"),
    ]);
    let body = p.build_body(&req);
    let texts: Vec<&str> = body["messages"][1]["content"]
        .as_array()
        .expect("assistant content")
        .iter()
        .filter_map(|b| b["text"].as_str())
        .collect();
    assert_eq!(texts, ["before ", "after"]);
}

const UNREADABLE_SEARCH: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.1: Invalid `encrypted_content` in `search_result` block"}}"#;

fn searched_request(checkpoint_index: Option<usize>) -> ProviderRequest {
    let mut request = server_call_request(vec![
        Message::user_text("go"),
        Message {
            role: Role::Assistant,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                opaque(json!({
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "paper release"},
                })),
                opaque(json!({
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [{
                        "type": "web_search_result",
                        "title": "PaperMC",
                        "url": "https://papermc.io",
                        "encrypted_content": "blob",
                    }],
                })),
                ContentBlock::Text {
                    text: "Paper is out.".into(),
                },
            ],
        },
        Message::user_text("thanks"),
    ]);
    request.checkpoint_index = checkpoint_index;
    request
}

async fn drain(mut events: tokio::sync::mpsc::Receiver<crate::StreamEvent>) {
    while events.recv().await.is_some() {}
}

fn sent_body(captured: &crate::test_support::CapturedRequests, index: usize) -> Value {
    serde_json::from_str(&captured.lock().expect("captured")[index].2).expect("JSON body")
}

#[tokio::test]
async fn search_results_the_api_cannot_decrypt_are_replayed_as_text() {
    let stop = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let sse = || {
        (
            200,
            vec![("content-type", "text/event-stream")],
            stop.into(),
        )
    };
    let (url, captured) = crate::test_support::spawn_mock_http(vec![
        (400, Vec::new(), UNREADABLE_SEARCH.into()),
        sse(),
        sse(),
    ])
    .await;
    let provider = AnthropicProvider::with_base_url("test-key".into(), url);
    for _ in 0..2 {
        let events = provider
            .stream(searched_request(Some(1)), CancellationToken::new())
            .await
            .expect("the turn recovers");
        drain(events).await;
    }

    assert_eq!(
        captured.lock().expect("captured").len(),
        3,
        "one retry only"
    );
    assert_eq!(
        sent_body(&captured, 0)["messages"][1]["content"][1]["type"],
        "web_search_tool_result"
    );
    for index in [1, 2] {
        let body = sent_body(&captured, index);
        let content = body["messages"][1]["content"].as_array().expect("content");
        assert_eq!(content.len(), 2);
        let search = content[0]["text"].as_str().expect("search as text");
        assert!(search.contains("paper release"));
        assert!(search.contains("PaperMC https://papermc.io"));
        assert_eq!(content[1]["text"], "Paper is out.");
        assert!(
            content[1].get("cache_control").is_some(),
            "the checkpoint breakpoint follows its block"
        );
    }
}

#[tokio::test]
async fn rejections_unrelated_to_searches_are_not_retried() {
    let unrelated = r#"{"error":{"message":"max_tokens: too large"}}"#;
    for (body, request) in [
        (unrelated.to_owned(), searched_request(None)),
        (
            UNREADABLE_SEARCH.into(),
            server_call_request(vec![Message::user_text("no search here")]),
        ),
    ] {
        let (url, captured) =
            crate::test_support::spawn_mock_http(vec![(400, Vec::new(), body)]).await;
        let provider = AnthropicProvider::with_base_url("test-key".into(), url);
        assert!(
            provider
                .stream(request, CancellationToken::new())
                .await
                .is_err()
        );
        assert_eq!(captured.lock().expect("captured").len(), 1);
    }
}

#[test]
fn bp2_stays_pinned_on_turn1_head_when_compaction_summary_merges_into_messages_zero() {
    let p = AnthropicProvider::new("test-key".into());
    let mut req = server_call_request(vec![
        Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![
                ContentBlock::Text {
                    text: "[project-instructions]\nlarge CLAUDE.md".into(),
                },
                ContentBlock::Text {
                    text: "initial goal".into(),
                },
            ],
        },
        Message::user_text("[carnot:compaction mode=soft]\nsummary text"),
        Message::assistant_text("continuing work"),
        Message::user_text("next step"),
    ]);
    req.cache_ttl = CacheTtl::Hybrid;
    req.checkpoint_index = Some(1);

    let body = p.build_body(&req);
    let msgs = body["messages"].as_array().expect("messages");
    assert_eq!(msgs.len(), 3, "Turn-1 and summary merge into messages[0]");

    let m0 = msgs[0]["content"].as_array().expect("m0 blocks");
    assert_eq!(m0.len(), 3);
    assert!(m0[0].get("cache_control").is_none());
    assert_eq!(
        m0[1]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"}),
        "BP2 must stay pinned on Turn-1 head's last block with 1h TTL"
    );
    assert_eq!(
        m0[2]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"}),
        "BP3 must land on the merged compaction summary with 5m TTL"
    );
    assert_eq!(
        msgs[2]["content"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"}),
        "BP4 must land on the rolling tail with 5m TTL"
    );

    let total_bps: usize = body["system"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(
            msgs.iter()
                .flat_map(|m| m["content"].as_array().into_iter().flatten()),
        )
        .filter(|b| b.get("cache_control").is_some())
        .count();
    assert_eq!(total_bps, 4, "must stay within Anthropic's 4-BP limit");
}

#[test]
fn merged_messages_zero_handles_empty_tail_user_tail_and_skip_tail_write() {
    let p = AnthropicProvider::new("test-key".into());

    // Case A: kept_tail_count == 0 (Turn-1 + Summary only)
    let mut empty_tail = server_call_request(vec![
        Message::user_text("turn 1 head"),
        Message::user_text("[carnot:compaction mode=soft]\nsummary"),
    ]);
    empty_tail.cache_ttl = CacheTtl::Hybrid;
    empty_tail.checkpoint_index = Some(1);
    let body_a = p.build_body(&empty_tail);
    let m0_a = body_a["messages"][0]["content"].as_array().expect("m0_a");
    assert_eq!(m0_a.len(), 2);
    assert_eq!(
        m0_a[0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(
        m0_a[1]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );

    // Case B: Turn-1 + Summary + UserTail all merged into messages[0] -> BP2 + BP3 + BP4
    let mut user_tail = server_call_request(vec![
        Message::user_text("turn 1 head"),
        Message::user_text("[carnot:compaction mode=soft]\nsummary"),
        Message::user_text("fresh user follow-up"),
    ]);
    user_tail.cache_ttl = CacheTtl::Hybrid;
    user_tail.checkpoint_index = Some(1);
    let body_b = p.build_body(&user_tail);
    let m0_b = body_b["messages"][0]["content"].as_array().expect("m0_b");
    assert_eq!(m0_b.len(), 3);
    assert_eq!(
        m0_b[0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(
        m0_b[1]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );
    assert_eq!(
        m0_b[2]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );

    // Case C: skip_tail_cache_write on merged [Turn-1, SideQuestion] keeps BP2 on Turn-1 only
    let mut skip_tail = server_call_request(vec![
        Message::user_text("turn 1 head"),
        Message::user_text("ephemeral side question"),
    ]);
    skip_tail.cache_ttl = CacheTtl::Hybrid;
    skip_tail.skip_tail_cache_write = true;
    let body_c = p.build_body(&skip_tail);
    let m0_c = body_c["messages"][0]["content"].as_array().expect("m0_c");
    assert_eq!(m0_c.len(), 2);
    assert_eq!(
        m0_c[0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"}),
        "BP2 should still read the cached Turn-1 head"
    );
    assert!(
        m0_c[1].get("cache_control").is_none(),
        "uncached tail block must not get cache_control when skip_tail_cache_write is set"
    );
}
