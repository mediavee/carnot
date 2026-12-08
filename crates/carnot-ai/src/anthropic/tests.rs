use super::*;
use carnot_core::{CacheTtl, ContentBlock, ReasoningEffort, ToolResultBlock, ToolSpec};
use serde_json::{Value, json};

#[test]
fn places_four_cache_breakpoints_and_skips_thinking_blocks() {
    let p = AnthropicProvider::new("test-key".into());
    let req = ProviderRequest {
        model: "claude-opus-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: vec![ToolSpec {
            name: "Read".into(),
            description: "Read file".into(),
            input_schema: json!({"type": "object"}),
            defer_loading: false,
        }],
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![
            Arc::new(Message::user_text("cp")),
            Arc::new(Message::system_note("receipt")),
        ],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Long,
        effort: ReasoningEffort::High,
        max_output_tokens: 32_768,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
    };
    let body = p.build_body(&req);
    // BP1 on system[0] covers tools + static system prompt; BP2 on messages[0] covers Turn-1;
    // BP3/4 on rolling messages. Never attach cache_control onto tools directly.
    assert!(body.pointer("/tools/0/cache_control").is_none());
    assert!(body.pointer("/system/0/cache_control").is_some());
    assert!(
        body.pointer("/messages/0/content/0/cache_control")
            .is_some()
    );
    assert!(
        body.pointer("/messages/1/content/0/cache_control")
            .is_some()
    );
    assert_eq!(
        body.pointer("/messages/1/role").and_then(Value::as_str),
        Some("system")
    );
}

#[test]
fn hybrid_4slot_ladder_promotes_turn1_to_1h_with_monotonic_ttls() {
    let p = AnthropicProvider::new("test-key".into());
    let req = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: vec![ToolSpec {
            name: "Read".into(),
            description: "Read file".into(),
            input_schema: json!({"type": "object"}),
            defer_loading: false,
        }],
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![
            Arc::new(Message::user_text("turn1 workspace facts + AGENTS.md")),
            Arc::new(Message::assistant_text("a0")),
            Arc::new(Message::user_text("u1_checkpoint")),
            Arc::new(Message::assistant_text("a1")),
            Arc::new(Message::user_text("u2_tail")),
        ],
        checkpoint_index: Some(2),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        max_output_tokens: 32_768,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
    };
    let body = p.build_body(&req);
    // Exactly 4 breakpoints with strictly monotonic TTLs: 1h -> 1h -> 5m -> 5m
    assert_eq!(
        body.pointer("/system/0/cache_control/ttl")
            .and_then(Value::as_str),
        Some("1h")
    );
    assert_eq!(
        body.pointer("/messages/0/content/0/cache_control/ttl")
            .and_then(Value::as_str),
        Some("1h")
    );
    assert_eq!(
        body.pointer("/messages/2/content/0/cache_control/ttl")
            .and_then(Value::as_str),
        Some("5m")
    );
    assert_eq!(
        body.pointer("/messages/4/content/0/cache_control/ttl")
            .and_then(Value::as_str),
        Some("5m")
    );
    // Count total cache_control blocks across entire payload (Anthropic hard max = 4)
    let s = serde_json::to_string(&body).expect("json");
    assert_eq!(s.matches("\"cache_control\"").count(), 4);
}

#[test]
fn skip_tail_cache_write_keeps_warm_prefix_without_writing_dead_tail() {
    let p = AnthropicProvider::new("test-key".into());
    let req = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: vec![],
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![
            Arc::new(Message::user_text("u0")),
            Arc::new(Message::assistant_text("a0")),
            Arc::new(Message::user_text("u1_warm")),
            Arc::new(Message::assistant_text("a1_new")),
            Arc::new(Message::user_text("u2_compact_prompt")),
        ],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::Low,
        max_output_tokens: 64_000,
        skip_tail_cache_write: true,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
    };
    let body = p.build_body(&req);
    assert!(
        body.pointer("/messages/0/content/0/cache_control")
            .is_some()
    );
    assert!(
        body.pointer("/messages/2/content/0/cache_control")
            .is_some()
    );
    assert!(
        body.pointer("/messages/4/content/0/cache_control")
            .is_none()
    );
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
                            native_web: native_web.clone(),
                            ephemeral_tail_notes: Vec::new(),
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
fn effort_preserves_cache_follows_catalog_thinking_mode() {
    let p = AnthropicProvider::new("test-key".into());
    assert!(p.effort_preserves_cache("claude-opus-5-5"));
    assert!(p.effort_preserves_cache("claude-sonnet-5-5"));
    assert!(!p.effort_preserves_cache("unknown-budget-model"));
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
        static_system_prompt: "STATIC".into(),
        tools: Vec::new(),
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![Arc::new(Message::user_text("persisted turn 1 goal"))],
        checkpoint_index: Some(0),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        max_output_tokens: 4096,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: vec!["[ephemeral] unattended turn".into()],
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
        model: "claude-opus-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: Vec::new(),
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![
            Arc::new(Message::user_text("goal")),
            Arc::new(Message {
                role: Role::Assistant,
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
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: vec!["[ephemeral] unattended turn".into()],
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
        model: "claude-opus-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: Vec::new(),
        prefix_hash: "abc".into(),
        session_id: "sess-1".into(),
        messages: vec![
            Arc::new(Message::user_text("go")),
            Arc::new(Message {
                role: Role::Assistant,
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
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "toolu_1".into(),
                    content: vec![ToolResultBlock::text("ok")],
                    is_error: false,
                }],
            }),
        ],
        checkpoint_index: None,
        cache_ttl: CacheTtl::Short,
        effort: ReasoningEffort::Medium,
        max_output_tokens: 32_768,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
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
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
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
            content: vec![opaque(
                json!({"type": "server_tool_use", "id": "srvtoolu_paused", "name": "web_search", "input": {}}),
            )],
        },
        Message {
            role: Role::Assistant,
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

#[test]
fn subscription_cloaks_system_billing_header_tools_and_preserves_4slot_cache_ladder() {
    let catalog = ProviderCatalog::embedded().expect("embedded catalog");
    let (_, entry) = catalog.find_provider("anthropic").expect("anthropic entry");
    assert_eq!(
        entry.compat.claude_subscription_oauth,
        Some(true),
        "embedded anthropic catalog enables subscription cloaking for OAuth"
    );
    assert!(
        catalog
            .secret_env_vars()
            .contains(&"ANTHROPIC_OAUTH_TOKEN".to_string()),
        "ANTHROPIC_OAUTH_TOKEN must be scrubbed from child environments"
    );

    let mut headers = BTreeMap::new();
    headers.insert("anthropic-version".into(), "2023-06-01".into());
    let spec = ResolvedProviderSpec {
        provider_id: "anthropic".into(),
        api: API_ID.into(),
        base_url: "https://api.anthropic.com".into(),
        fallback_base_urls: Vec::new(),
        project_id: None,
        // Even if supplied via x-api-key header, sk-ant-oat must normalize to Bearer & cloak.
        auth: ResolvedAuth::Header {
            name: "x-api-key".into(),
            value: "sk-ant-oat01-test-token".into(),
            source: "env:TEST_API_KEY".into(),
        },
        headers,
        query_params: BTreeMap::new(),
        betas: Vec::new(),
        cache_diagnosis_beta: None,
        native_tool_search: true,
        compat: entry.compat.clone(),
        usage_map: crate::catalog::UsageMap::default(),
        body_patch: None,
        subprocess: None,
        catalog_models: catalog.models.clone(),
    };
    let p = AnthropicProvider::from_spec(spec);
    assert!(
        matches!(p.spec.auth, ResolvedAuth::Bearer { .. }),
        "sk-ant-oat token must normalize to Bearer auth"
    );
    assert!(
        p.is_subscription(),
        "sk-ant-oat activates subscription mode"
    );

    let req = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        static_system_prompt: "CARNOT_STATIC_PROMPT".into(),
        tools: vec![
            ToolSpec {
                name: "read".into(),
                description: "Read file".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
            },
            ToolSpec {
                name: "edit".into(),
                description: "Edit file".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
            },
        ],
        prefix_hash: "abc".into(),
        session_id: "sess-sub".into(),
        messages: vec![
            Arc::new(Message::user_text("hello there, friend of carnot")),
            Arc::new(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "read".into(),
                    input: json!({"path": "a.rs"}),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                }],
            }),
            Arc::new(Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "toolu_1".into(),
                    content: vec![ToolResultBlock::text("ok")],
                    is_error: false,
                }],
            }),
            Arc::new(Message::assistant_text("done")),
            Arc::new(Message::user_text("next step")),
        ],
        checkpoint_index: Some(2),
        cache_ttl: CacheTtl::Hybrid,
        effort: ReasoningEffort::High,
        max_output_tokens: 32_768,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
    };

    let body = p.build_body(&req);
    let system = body["system"].as_array().expect("system array");
    assert_eq!(system.len(), 2, "system has only billing header + identity");
    assert_eq!(
        system[0]["text"].as_str(),
        Some(subscription::billing_header("hello there, friend of carnot").as_str()),
        "billing header computed from original first user text before prompt relocation"
    );
    assert!(
        system[0]["text"]
            .as_str()
            .is_some_and(|t| t.starts_with(&format!(
                "x-anthropic-billing-header: cc_version={}.",
                subscription::CLAUDE_CODE_VERSION
            ))),
        "billing header carries current Claude Code version"
    );
    assert_eq!(
        system[1]["text"],
        subscription::CLAUDE_CODE_IDENTITY,
        "identity block"
    );
    assert!(
        system[0].get("cache_control").is_none() && system[1].get("cache_control").is_none(),
        "system blocks carry no cache_control when static prompt moved"
    );

    // Moved static prompt at messages[0].content[0] (BP1 = 1h), original Turn-1 at [1] (BP2 = 1h).
    assert_eq!(
        body["messages"][0]["content"][0]["text"], "CARNOT_STATIC_PROMPT",
        "static prompt relocated to messages[0].content[0]"
    );
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["ttl"], "1h",
        "BP1 on moved static prompt"
    );
    assert_eq!(
        body["messages"][0]["content"][1]["text"], "hello there, friend of carnot",
        "original turn-1 user text preserved"
    );
    assert_eq!(
        body["messages"][0]["content"][1]["cache_control"]["ttl"], "1h",
        "BP2 on Turn-1 user text"
    );
    assert_eq!(
        body["messages"][2]["content"][0]["cache_control"]["ttl"], "5m",
        "BP3 on checkpoint"
    );
    assert_eq!(
        body["messages"][4]["content"][0]["cache_control"]["ttl"], "5m",
        "BP4 on rolling tail"
    );
    let encoded = serde_json::to_string(&body).expect("json");
    assert_eq!(
        encoded.matches("\"cache_control\"").count(),
        4,
        "subscription mode must respect Anthropic 4-breakpoint max"
    );

    // Tool names mapped to Claude Code casing in tools[] and assistant tool_use history.
    assert_eq!(body["tools"][0]["name"], "Read", "tool 0 mapped to Read");
    assert_eq!(body["tools"][1]["name"], "Edit", "tool 1 mapped to Edit");
    assert_eq!(
        body["tools"][1]["eager_input_streaming"], true,
        "eager_input_streaming still enabled on Edit"
    );
    assert_eq!(
        body["messages"][1]["content"][0]["name"], "Read",
        "historical tool_use name mapped to Read"
    );

    // Non-subscription Bearer gateway token must NOT cloak.
    let mut gw_spec = p.spec;
    gw_spec.auth = ResolvedAuth::Bearer {
        token: "gw-regular-bearer-token".into(),
        source: "env:ANTHROPIC_AUTH_TOKEN".into(),
    };
    let gw = AnthropicProvider::from_spec(gw_spec.clone());
    assert!(
        !gw.is_subscription(),
        "non-oat Bearer gateway token must not trigger subscription cloaking"
    );

    // Explicit `compat.claude_subscription = Some(true)` forces subscription framing even behind
    // a secret-hiding key proxy that issues an opaque Bearer token.
    gw_spec.compat.claude_subscription = Some(true);
    let proxied = AnthropicProvider::from_spec(gw_spec);
    assert!(
        proxied.is_subscription(),
        "compat.claude_subscription=true must activate subscription framing for proxy tokens"
    );
}

#[tokio::test]
async fn subscription_stream_sends_claude_code_headers_and_remaps_tool_names_back() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_sub1\",\"usage\":{\"input_tokens\":5}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_sub1\",\"name\":\"Read\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":10}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    let captured = Arc::new(std::sync::Mutex::new(String::new()));
    let cap_clone = Arc::clone(&captured);
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = [0u8; 8192];
        let n = stream.read(&mut buf).await.expect("read");
        *cap_clone.lock().expect("lock") = String::from_utf8_lossy(&buf[..n]).into_owned();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
            sse.len()
        );
        stream.write_all(resp.as_bytes()).await.expect("write");
    });

    let dir = std::env::temp_dir().join(format!("carnot-anth-cc-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let creds_path = dir.join(".credentials.json");
    let far_future = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_millis() as i64
        + 3_600_000;
    std::fs::write(
        &creds_path,
        json!({
            "claudeAiOauth": {
                "accessToken": "sk-ant-oat01-live",
                "refreshToken": "R1",
                "expiresAt": far_future
            }
        })
        .to_string(),
    )
    .expect("write creds");

    let cc = Arc::new(crate::oauth::ClaudeCodeSource::from_credentials_file(
        &creds_path,
    ));
    let mut catalog = ProviderCatalog::embedded()
        .expect("catalog")
        .with_claude_code(cc);
    // Point anthropic base_url at our mock server and restrict auth_chain to claude-code so
    // ambient env vars on the developer machine do not interfere.
    let ant = catalog.providers.get_mut("anthropic").expect("anthropic");
    ant.base_url = format!("http://{addr}");
    ant.base_url_envs.clear();
    ant.auth_chain = vec![crate::catalog::AuthEntry {
        scheme: crate::catalog::AuthScheme::ClaudeCode,
        env: None,
        header_name: None,
        query_param: None,
        profile: None,
        cmd: None,
    }];

    let spec = catalog
        .resolve_spec("anthropic", Some("claude-sonnet-5-5"))
        .expect("resolve claude-code spec");
    assert_eq!(
        spec.auth.source_label(),
        "claude-code:file",
        "resolved from opt-in ClaudeCodeSource"
    );

    let provider = AnthropicProvider::from_spec(spec);
    let req = ProviderRequest {
        model: "claude-sonnet-5-5".into(),
        static_system_prompt: "STATIC".into(),
        tools: vec![ToolSpec {
            name: "read".into(),
            description: "Read file".into(),
            input_schema: json!({"type": "object"}),
            defer_loading: false,
        }],
        prefix_hash: "p".into(),
        session_id: "s".into(),
        messages: vec![Arc::new(Message::user_text("read Cargo.toml"))],
        checkpoint_index: None,
        cache_ttl: CacheTtl::Short,
        effort: ReasoningEffort::High,
        max_output_tokens: 4096,
        skip_tail_cache_write: false,
        native_web: carnot_core::NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
    };

    let mut rx = provider
        .stream(req, CancellationToken::new())
        .await
        .expect("stream");
    let mut ready_name = None;
    let mut done_tool_name = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::ToolCallReady { name, .. } => ready_name = Some(name),
            StreamEvent::Done { message, .. } => {
                done_tool_name = message.content.into_iter().find_map(|b| match b {
                    ContentBlock::ToolUse { name, .. } => Some(name),
                    _ => None,
                });
            }
            _ => {}
        }
    }
    server.await.expect("server");

    let raw_req = captured.lock().expect("lock").to_ascii_lowercase();
    assert!(
        raw_req.contains("authorization: bearer sk-ant-oat01-live"),
        "must send Bearer token from ClaudeCodeSource: {raw_req}"
    );
    assert!(
        !raw_req.contains("x-api-key:"),
        "must never send x-api-key in subscription mode"
    );
    assert!(
        raw_req.contains(&format!(
            "user-agent: claude-cli/{} (external, sdk-cli)",
            subscription::CLAUDE_CODE_VERSION
        )),
        "must send claude-cli user-agent: {raw_req}"
    );
    assert!(raw_req.contains("x-app: cli"), "must send x-app: cli");
    assert!(
        raw_req.contains("anthropic-dangerous-direct-browser-access: true"),
        "must send anthropic-dangerous-direct-browser-access"
    );
    assert!(
        raw_req.contains("claude-code-20250219") && raw_req.contains("oauth-2025-04-20"),
        "must send subscription betas: {raw_req}"
    );
    assert_eq!(
        ready_name.as_deref(),
        Some("read"),
        "ToolCallReady remaps Read back to declared lowercase tool name"
    );
    assert_eq!(
        done_tool_name.as_deref(),
        Some("read"),
        "Done message ToolUse remaps Read back to declared lowercase tool name"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
