//! Cache-warm ephemeral `/btw` side-question execution.
//!
//! Clones the parent session's exact `static_system_prompt`, wire `tools`, `prefix_hash`,
//! `cache_key_id`, `effort`, `checkpoint_index`, and committed `Arc<Message>` prefix so the
//! single-turn answer hits the parent's warm prompt cache (~99% cache read), sets
//! `skip_tail_cache_write: true` (no write surcharge on the throwaway turn) and
//! `diagnosis_session_id: None` (never perturbs parent Anthropic cache diagnostics), forbids tool
//! execution, and leaves `SessionStore`, `active_messages`, and `last_prefix_state` untouched.

use crate::{Agent, add_cost_micros, tool_search};
use carnot_ai::{ProviderRequest, StreamEvent};
use carnot_core::{
    AgentEvent, CarnotError, ContentBlock, Message, Result, Role, StopReason, Usage,
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Output of a single-turn cache-warm `/btw` side question.
#[derive(Debug, Clone)]
pub struct SideQuestionOutcome {
    pub answer: String,
    pub usage: Usage,
    pub stop_reason: StopReason,
}

/// Cancels the child stream token automatically if the caller drops the side-question future.
struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

fn format_side_question_prompt(question: &str) -> String {
    format!(
        "[carnot:side-question]\n\
         Answer the following quick side question from the current conversation context only.\n\
         Do NOT call any tools, do NOT edit files, and keep your response concise.\n\n\
         Question:\n{question}"
    )
}

fn ends_with_unanswered_tool_use(msg: &Message) -> bool {
    msg.role == Role::Assistant
        && msg
            .content
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolUse { .. }))
}

impl Agent {
    /// Answers an ephemeral `/btw` side question against the current warm prompt-cache prefix
    /// without executing tools or mutating conversation history.
    pub async fn ask_side_question(&self, question: &str) -> Result<SideQuestionOutcome> {
        self.ask_side_question_with_cancel(question, CancellationToken::new())
            .await
    }

    /// Cancellable variant of [`Agent::ask_side_question`].
    pub async fn ask_side_question_with_cancel(
        &self,
        question: &str,
        cancel: CancellationToken,
    ) -> Result<SideQuestionOutcome> {
        let trimmed = question.trim();
        if trimmed.is_empty() {
            return Err(CarnotError::Session(
                "side question must not be empty".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(CarnotError::Cancelled);
        }
        // Serialize concurrent `/btw` calls so `max_cost_usd` checks never race, without blocking
        // `run_lock` (allowing `/btw` while a long main turn is executing).
        let _side_guard = tokio::select! {
            g = self.side_question_lock.lock() => g,
            () = cancel.cancelled() => return Err(CarnotError::Cancelled),
        };
        let stream_cancel = cancel.child_token();
        let _cancel_on_drop = CancelOnDrop(stream_cancel.clone());

        let (eff_cfg, active_provider) = self.effective_config_and_provider().await;
        if let Some(limit) = eff_cfg.max_cost_usd {
            let spent = self.metrics.lock().await.total_usage.cost_usd;
            if spent >= limit {
                return Err(CarnotError::Session(format!(
                    "session cost limit reached (${spent:.4} >= ${limit:.2})"
                )));
            }
        }
        let previous_tail = self
            .last_prefix_state
            .lock()
            .await
            .as_ref()
            .filter(|p| p.provider == active_provider.name() && p.model == eff_cfg.model)
            .and_then(|p| p.msg_count.checked_sub(1))
            .or(*self.inherited_tail.lock().await);

        let wire_tools = tool_search::effective_tools_for_provider(
            self.tools.specs_ref(),
            active_provider.supports_native_tool_search(),
        );
        let proj = self
            .session
            .lock()
            .await
            .project_context_with_tools(wire_tools);
        let mut messages = proj.messages;
        // If invoked while a tool wave is still executing, trim any trailing Assistant tool_use
        // message that does not yet have its matching ToolResult so providers never reject the
        // ephemeral request with HTTP 400.
        while messages
            .last()
            .is_some_and(|m| ends_with_unanswered_tool_use(m))
        {
            messages.pop();
        }
        let checkpoint_index = previous_tail
            .filter(|&i| i < messages.len())
            .or_else(|| proj.checkpoint_index.filter(|&i| i < messages.len()));
        messages.push(Arc::new(Message::user_text(format_side_question_prompt(
            trimmed,
        ))));

        let req = ProviderRequest {
            model: eff_cfg.model.clone(),
            static_system_prompt: proj.static_system_prompt,
            tools: proj.tools,
            prefix_hash: proj.prefix_hash,
            session_id: proj.cache_key_id,
            diagnosis_session_id: Some(format!("btw-{}", uuid::Uuid::now_v7())),
            sticky_turn_id: None,
            checkpoint_index,
            messages,
            cache_ttl: eff_cfg.cache_ttl,
            effort: eff_cfg.effort,
            max_output_tokens: eff_cfg.max_output_tokens,
            skip_tail_cache_write: true,
            disable_tool_use: true,
            native_web: eff_cfg.native_web.clone(),
            ephemeral_tail_notes: Vec::new(),
        };

        let mut rx = active_provider.stream(req, stream_cancel.clone()).await?;
        let mut streamed_text = String::new();
        let mut final_answer: Option<String> = None;
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::EndTurn;
        let mut rate_limits = Vec::new();
        let mut stream_err: Option<CarnotError> = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::TextDelta(delta) => streamed_text.push_str(&delta),
                StreamEvent::Done {
                    message,
                    usage: u,
                    stop_reason: sr,
                    rate_limits: rl,
                } => {
                    let msg_text = message.text_concat();
                    final_answer = Some(if msg_text.is_empty() {
                        streamed_text.clone()
                    } else {
                        msg_text
                    });
                    usage = u;
                    stop_reason = sr;
                    rate_limits = rl;
                    break;
                }
                StreamEvent::ContextOverflow(message) => {
                    stream_err = Some(CarnotError::ContextOverflow(message));
                    break;
                }
                StreamEvent::Error { message, retryable } => {
                    stream_err = Some(CarnotError::Provider {
                        provider: active_provider.name().to_string(),
                        message,
                        retryable,
                        retry_after_ms: None,
                    });
                    break;
                }
                StreamEvent::ThinkingDelta(_) | StreamEvent::ToolCallReady { .. } => {}
            }
        }

        if cancel.is_cancelled() && final_answer.is_none() {
            return Err(CarnotError::Cancelled);
        }
        if let Some(err) = stream_err {
            return Err(err);
        }

        let turn_num = {
            let mut m = self.metrics.lock().await;
            m.requests += 1;
            m.total_usage.add_assign(&usage);
            add_cost_micros(&self.total_cost_micros, usage.cost_usd);
            m.turns
        };
        self.events.push(AgentEvent::UsageRecorded {
            turn: turn_num,
            usage: usage.clone(),
            rate_limits,
        });

        let mut answer = final_answer.unwrap_or(streamed_text).trim().to_string();
        if answer.is_empty() && stop_reason == StopReason::ToolUse {
            answer =
                "(model attempted a tool call instead of answering directly; side questions cannot run tools)".into();
        }
        Ok(SideQuestionOutcome {
            answer,
            usage,
            stop_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use carnot_ai::faux::{FauxProvider, ScriptedTurn};
    use carnot_core::{CarnotConfig, ContentBlock, ToolOutput};
    use carnot_tools::{Tool, ToolRegistry};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingTool(Arc<AtomicUsize>);

    impl Tool for CountingTool {
        fn spec(&self) -> carnot_core::ToolSpec {
            carnot_core::ToolSpec {
                name: "SideProbe".into(),
                description: "must never run during /btw".into(),
                input_schema: json!({"type": "object"}),
                defer_loading: false,
            }
        }

        fn execute(
            &self,
            _input: serde_json::Value,
            _cancel: CancellationToken,
        ) -> carnot_tools::BoxFuture<'_, Result<ToolOutput>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(ToolOutput::ok_text("ran")) })
        }
    }

    #[tokio::test]
    async fn side_question_preserves_cache_prefix_skips_tools_and_leaves_session_untouched() {
        let calls = Arc::new(AtomicUsize::new(0));
        let faux = Arc::new(FauxProvider::new(vec![
            ScriptedTurn::text("Working on module X."),
            ScriptedTurn {
                blocks: vec![
                    ContentBlock::Text {
                        text: "Module X lives in src/x.rs.".into(),
                    },
                    ContentBlock::ToolUse {
                        id: "tc_ignored".into(),
                        name: "SideProbe".into(),
                        input: json!({}),
                        invalid_json: None,
                        provider_meta: None,
                        origin: None,
                    },
                ],
                stop_reason: StopReason::ToolUse,
                output_tokens: 15,
            },
        ]));

        let tmp = std::env::temp_dir().join(format!("carnot-btw-test-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let mut cfg = CarnotConfig::new(tmp.clone());
        cfg.modules.compaction = false;
        let cas = Arc::new(carnot_cas::CasStore::open(&tmp.join("cas")).expect("cas"));
        let mut tools = ToolRegistry::with_canonical_lid_tools(&cfg, cas);
        tools.register(Arc::new(CountingTool(Arc::clone(&calls))));
        let agent = Agent::new(
            cfg,
            Arc::clone(&faux) as Arc<dyn carnot_ai::Provider>,
            tools,
            vec![],
            false,
        )
        .expect("agent");

        let _ = agent.prompt("Inspect module X").await.expect("turn 1");
        let before_msgs = agent.active_messages().await.len();
        let before_entries = agent.session_entries().await.len();
        let before_turns = agent.metrics().await.turns;

        let side = agent
            .ask_side_question("Where does module X live?")
            .await
            .expect("btw");
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(side.answer, "Module X lives in src/x.rs.");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "/btw must never execute tools even if the model emits a tool_use"
        );
        assert_eq!(
            agent.active_messages().await.len(),
            before_msgs,
            "/btw must never append to active_messages"
        );
        assert_eq!(
            agent.session_entries().await.len(),
            before_entries,
            "/btw must never write to SessionStore"
        );
        assert_eq!(agent.metrics().await.turns, before_turns);
        assert_eq!(agent.metrics().await.requests, before_turns + 1);

        let recorded = faux.recorded_requests();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].prefix_hash, recorded[1].prefix_hash);
        assert_eq!(recorded[0].session_id, recorded[1].session_id);
        assert_eq!(recorded[0].tools.len(), recorded[1].tools.len());
        assert!(recorded[1].skip_tail_cache_write);
        assert!(recorded[1].disable_tool_use);
        assert_eq!(recorded[1].sticky_turn_id, None);
        assert!(
            recorded[1]
                .diagnosis_session_id
                .as_deref()
                .is_some_and(|id| id.starts_with("btw-")),
            "side question must use an isolated diagnosis id"
        );
    }

    #[tokio::test]
    async fn side_question_rejects_blank_input() {
        let tmp = std::env::temp_dir().join(format!("carnot-btw-blank-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let cfg = CarnotConfig::new(tmp.clone());
        let cas = Arc::new(carnot_cas::CasStore::open(&tmp.join("cas")).expect("cas"));
        let faux = Arc::new(FauxProvider::new(vec![]));
        let agent = Agent::new(
            cfg.clone(),
            faux as Arc<dyn carnot_ai::Provider>,
            ToolRegistry::with_canonical_lid_tools(&cfg, cas),
            vec![],
            false,
        )
        .expect("agent");
        assert!(agent.ask_side_question("   \n\t ").await.is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
