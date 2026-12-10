//! The deferred `Compact` tool: the model folds its own context into a handoff it writes.
//!
//! The agent loop runs it, since it rewrites the session: [`CompactTool`] only carries the
//! schema, and answers any call the loop did not intercept (one sharing its turn with other
//! tools, or one nested inside another tool).

use crate::tool_search::CALL_DEFERRED_TOOL_NAME;
use carnot_core::{CacheTtl, ModelPricing, Result, ToolEffects, ToolOutput, ToolSpec};
use carnot_tools::{BoxFuture, Tool};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

pub const COMPACT_TOOL_NAME: &str = "Compact";
pub(crate) const MAX_KEEP_FILES: usize = 5;
pub(crate) const COMPACT_ALONE_ERROR: &str = "Compact must be called alone in its turn: nothing was compacted. Call it again as the only tool call once the other results are in.";

const MAX_HANDOFF_CHARS: usize = 24_000;
const MAX_NEXT_STEP_CHARS: usize = 2_000;
/// Below this context fill, a compaction has to pay for the cache it throws away.
const ECONOMIC_FILL_PCT: f64 = 75.0;
const MAX_BREAK_EVEN_TURNS: f64 = 15.0;
const MIN_TOKENS_SAVED: u64 = 4_000;

#[derive(Debug)]
pub(crate) struct CompactTool;

impl Tool for CompactTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: COMPACT_TOOL_NAME.into(),
            description: "Fold the conversation so far into your own handoff and continue from it. Must be the only tool call of its turn. Refused while the warm prompt cache is worth more than the tokens saved, unless `force`.".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["handoff", "next_step"],
                "properties": {
                    "handoff": { "type": "string", "description": "Structured engineering handoff: constraints, verified state, decisions, dead ends, open questions" },
                    "next_step": { "type": "string", "description": "Concrete next action" },
                    "keep_files": { "type": "array", "items": { "type": "string" }, "maxItems": MAX_KEEP_FILES, "description": "Workspace paths to show again as numbered snippets" },
                    "force": { "type": "boolean", "description": "Compact even when it costs more than it saves" }
                }
            }),
            defer_loading: true,
        }
    }

    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::serial()
    }

    fn execute(
        &self,
        _input: Value,
        _cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        Box::pin(async { Ok(ToolOutput::err_text(COMPACT_ALONE_ERROR)) })
    }
}

/// Arguments of a `Compact` call, as text the model wrote: never trusted as harness markup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompactArgs {
    pub(crate) handoff: String,
    pub(crate) next_step: String,
    pub(crate) keep_files: Vec<String>,
    pub(crate) force: bool,
}

impl CompactArgs {
    pub(crate) fn parse(input: &Value) -> std::result::Result<Self, String> {
        let text = |key: &str, max_chars: usize| -> std::result::Result<String, String> {
            let raw = input
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("Compact requires a non-empty `{key}` string"))?;
            Ok(crate::compaction::clip_anchor_text(raw, max_chars))
        };
        let keep_files = match input.get("keep_files") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out: Vec<String> = Vec::new();
                for item in items {
                    let path = item
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("Compact `keep_files` must be an array of workspace paths")?;
                    if !out.iter().any(|p| p == path) {
                        out.push(path.to_string());
                    }
                }
                if out.len() > MAX_KEEP_FILES {
                    return Err(format!(
                        "Compact `keep_files` takes at most {MAX_KEEP_FILES} paths (got {})",
                        out.len()
                    ));
                }
                out
            }
            Some(_) => {
                return Err("Compact `keep_files` must be an array of workspace paths".into());
            }
        };
        Ok(Self {
            handoff: text("handoff", MAX_HANDOFF_CHARS)?,
            next_step: text("next_step", MAX_NEXT_STEP_CHARS)?,
            keep_files,
            force: input.get("force").and_then(Value::as_bool).unwrap_or(false),
        })
    }
}

/// The `Compact` arguments of a tool call, whether the model called the tool directly or
/// through the `CallDeferredTool` wrapper used on providers without native tool search.
pub(crate) fn compact_call_input<'a>(tool_name: &str, input: &'a Value) -> Option<&'a Value> {
    if tool_name == COMPACT_TOOL_NAME {
        return Some(input);
    }
    (tool_name == CALL_DEFERRED_TOOL_NAME
        && input.get("name").and_then(Value::as_str) == Some(COMPACT_TOOL_NAME))
    .then(|| input.get("arguments").unwrap_or(&Value::Null))
}

/// Price of writing a token to the conversation cache relative to reading it back.
pub(crate) fn write_read_ratio(model: &str, ttl: CacheTtl) -> f64 {
    ModelPricing::for_model(model)
        .write_read_ratio(ttl)
        .unwrap_or_else(|| {
            let m = model.to_ascii_lowercase();
            if m.contains("fable-5-2") || m.contains("fable-5.2") {
                50.0
            } else if m.contains("sonnet") {
                12.5
            } else {
                25.0
            }
        })
}

/// What a compaction would cost and save, in cache-read token units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CompactEconomics {
    pub(crate) current_ctx: u64,
    pub(crate) estimated_post_ctx: u64,
    pub(crate) context_window: u64,
    pub(crate) write_read_ratio: f64,
}

impl CompactEconomics {
    pub(crate) fn tokens_saved(&self) -> u64 {
        self.current_ctx.saturating_sub(self.estimated_post_ctx)
    }

    /// Turns after which the smaller context has repaid rewriting it to the cache: the rewrite
    /// costs `estimated_post_ctx * write_read_ratio` reads, each later turn saves `tokens_saved`.
    pub(crate) fn break_even_turns(&self) -> f64 {
        let saved = self.tokens_saved();
        if saved == 0 {
            return f64::INFINITY;
        }
        self.estimated_post_ctx as f64 * self.write_read_ratio / saved as f64
    }

    pub(crate) fn fill_pct(&self) -> f64 {
        if self.context_window == 0 {
            return 100.0;
        }
        self.current_ctx as f64 / self.context_window as f64 * 100.0
    }

    /// `Some(message)` when the compaction is refused: the window is not under pressure and
    /// the warm cache is worth more than the tokens folded away.
    pub(crate) fn refusal(&self, force: bool) -> Option<String> {
        let break_even = self.break_even_turns();
        let saved = self.tokens_saved();
        if force
            || self.fill_pct() >= ECONOMIC_FILL_PCT
            || (break_even <= MAX_BREAK_EVEN_TURNS && saved >= MIN_TOKENS_SAVED)
        {
            return None;
        }
        Some(format!(
            "Compact refused: current_ctx={} estimated_post_ctx={} tokens_saved={saved} write_read_ratio={:.1} break_even_turns={} context_fill={:.0}%. Below {ECONOMIC_FILL_PCT:.0}% fill a compaction must save at least {MIN_TOKENS_SAVED} tokens and repay its cache rewrite within {MAX_BREAK_EVEN_TURNS:.0} turns. Keep working, or call Compact again with `force: true`.",
            self.current_ctx,
            self.estimated_post_ctx,
            self.write_read_ratio,
            if break_even.is_finite() {
                format!("{break_even:.1}")
            } else {
                "inf".to_string()
            },
            self.fill_pct(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_spec_is_deferred_and_requires_handoff_and_next_step() {
        let spec = CompactTool.spec();
        assert_eq!(spec.name, "Compact");
        assert!(spec.defer_loading, "Compact must cost no static tokens");
        assert_eq!(
            spec.input_schema["required"],
            json!(["handoff", "next_step"])
        );
        for key in ["handoff", "next_step", "keep_files", "force"] {
            assert!(
                spec.input_schema["properties"].get(key).is_some(),
                "missing `{key}`"
            );
        }
        assert_eq!(spec.input_schema["properties"]["keep_files"]["maxItems"], 5);
    }

    #[test]
    fn args_reject_missing_text_and_more_than_five_files() {
        let ok = CompactArgs::parse(&json!({
            "handoff": " state ", "next_step": "run tests",
            "keep_files": ["a.rs", "a.rs", "b.rs"], "force": true,
        }))
        .expect("valid args");
        assert_eq!(ok.handoff, "state");
        assert_eq!(ok.keep_files, vec!["a.rs", "b.rs"]);
        assert!(ok.force);

        assert!(CompactArgs::parse(&json!({"handoff": "x"})).is_err());
        assert!(CompactArgs::parse(&json!({"handoff": "  ", "next_step": "y"})).is_err());
        let six: Vec<String> = (0..6).map(|i| format!("f{i}.rs")).collect();
        let err = CompactArgs::parse(&json!({"handoff": "x", "next_step": "y", "keep_files": six}))
            .expect_err("six files");
        assert!(err.contains("at most 5"), "{err}");
    }

    #[test]
    fn compact_is_recognized_directly_and_through_the_deferred_wrapper() {
        let args = json!({"handoff": "h", "next_step": "n"});
        assert_eq!(compact_call_input("Compact", &args), Some(&args));
        let wrapped = json!({"name": "Compact", "arguments": args});
        assert_eq!(
            compact_call_input("CallDeferredTool", &wrapped),
            Some(&args)
        );
        assert!(
            compact_call_input(
                "CallDeferredTool",
                &json!({"name": "WebFetch", "arguments": {}})
            )
            .is_none()
        );
        assert!(compact_call_input("Bash", &args).is_none());
    }

    #[test]
    fn write_read_ratio_follows_model_pricing() {
        assert!((write_read_ratio("claude-fable-5-2", CacheTtl::Hybrid) - 50.0).abs() < 1e-9);
        assert!((write_read_ratio("claude-opus-5-5", CacheTtl::Short) - 25.0).abs() < 1e-9);
        assert!((write_read_ratio("claude-opus-5-5", CacheTtl::Long) - 40.0).abs() < 1e-9);
        assert!((write_read_ratio("claude-sonnet-4-6", CacheTtl::Short) - 12.5).abs() < 1e-9);
    }

    #[test]
    fn break_even_barrier_refuses_cheap_contexts_and_yields_to_pressure_or_force() {
        // 60K -> 10K on a 50x model: 500K read units to rewrite, 50K saved per turn.
        let worth_it = CompactEconomics {
            current_ctx: 60_000,
            estimated_post_ctx: 10_000,
            context_window: 200_000,
            write_read_ratio: 50.0,
        };
        assert!((worth_it.break_even_turns() - 10.0).abs() < 1e-9);
        assert_eq!(worth_it.refusal(false), None);

        // 30K -> 12K: 600K units against 18K saved per turn never pays back in 15 turns.
        let too_early = CompactEconomics {
            current_ctx: 30_000,
            estimated_post_ctx: 12_000,
            ..worth_it
        };
        let msg = too_early.refusal(false).expect("refused");
        for fact in [
            "current_ctx=30000",
            "estimated_post_ctx=12000",
            "write_read_ratio=50.0",
            "break_even_turns=33.3",
        ] {
            assert!(msg.contains(fact), "missing `{fact}` in: {msg}");
        }
        assert_eq!(too_early.refusal(true), None, "force overrides the barrier");

        // Saving under 4K tokens is refused even when the ratio is favourable.
        let tiny = CompactEconomics {
            current_ctx: 5_000,
            estimated_post_ctx: 2_000,
            write_read_ratio: 10.0,
            ..worth_it
        };
        assert!(tiny.break_even_turns() < 15.0);
        assert!(tiny.refusal(false).is_some());

        // At 75% fill the window matters more than the cache.
        let pressured = CompactEconomics {
            current_ctx: 150_000,
            estimated_post_ctx: 149_000,
            ..worth_it
        };
        assert_eq!(pressured.refusal(false), None);

        let nothing_saved = CompactEconomics {
            current_ctx: 9_000,
            estimated_post_ctx: 9_500,
            ..worth_it
        };
        assert!(
            nothing_saved
                .refusal(false)
                .expect("refused")
                .contains("break_even_turns=inf")
        );
    }
}
