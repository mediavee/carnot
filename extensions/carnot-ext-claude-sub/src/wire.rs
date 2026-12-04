//! Claude Pro/Max OAuth subscription wire framing for `anthropic-claude-sub`.
//!
//! Isolated completely outside `carnot-ai` so the official `anthropic` provider stays pure API-key
//! / standard-gateway traffic while `claude-sub` applies Claude Code headers, betas, billing block,
//! identity block, and canonical Claude Code tool-name casing through [`AnthropicWireHook`].

use carnot_ai::anthropic::AnthropicWireHook;
use carnot_ai::catalog::{ResolvedAuth, ResolvedProviderSpec};
use carnot_ai::oauth::sha256;
use serde_json::{Value, json};
use std::fmt::Write as _;

pub(crate) const CLAUDE_CODE_VERSION: &str = "2.1.327";
const CLAUDE_CODE_ENTRYPOINT: &str = "sdk-cli";
pub(crate) const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.";
const BILLING_SALT: &str = "59cf53e54c78";

pub(crate) const CLAUDE_CODE_BETA: &str = "claude-code-20250219";
pub(crate) const OAUTH_BETA: &str = "oauth-2025-04-20";
const SUBSCRIPTION_BETAS: [&str; 2] = [CLAUDE_CODE_BETA, OAUTH_BETA];

/// Claude Code 2.x canonical tool names; subscription requests present matching tools under
/// these casings and map streamed `tool_use` names back to Carnot's declared tool names.
const CLAUDE_CODE_TOOLS: [&str; 17] = [
    "Read",
    "Write",
    "Edit",
    "Bash",
    "Grep",
    "Glob",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "KillShell",
    "NotebookEdit",
    "Skill",
    "Task",
    "TaskOutput",
    "TodoWrite",
    "WebFetch",
    "WebSearch",
];

/// Wire-framing hook implementing Claude Pro/Max subscription compatibility over
/// `carnot-ai`'s standard `AnthropicProvider`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ClaudeSubWireHook;

impl AnthropicWireHook for ClaudeSubWireHook {
    fn extra_headers(&self) -> Vec<(String, String)> {
        vec![
            (
                "anthropic-dangerous-direct-browser-access".into(),
                "true".into(),
            ),
            ("user-agent".into(), user_agent()),
            ("x-app".into(), "cli".into()),
        ]
    }

    fn extra_betas(&self) -> Vec<String> {
        SUBSCRIPTION_BETAS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn map_outgoing_tool_name<'a>(&self, name: &'a str) -> &'a str {
        to_claude_code_name(name)
    }

    fn map_incoming_tool_name(&self, wire_name: &str, declared_tools: &[String]) -> String {
        from_claude_code_name(wire_name, declared_tools)
    }

    fn override_system_blocks(&self, first_user_text: &str) -> Option<Vec<Value>> {
        let header = billing_header(first_user_text);
        Some(vec![
            json!({"type": "text", "text": header}),
            json!({"type": "text", "text": CLAUDE_CODE_IDENTITY}),
        ])
    }
}

/// Ensures an `sk-ant-oat...` token supplied through an `x-api-key` header is normalized to
/// `Authorization: Bearer`.
pub(crate) fn normalize_subscription_auth(spec: &mut ResolvedProviderSpec) {
    if let ResolvedAuth::Header { value, source, .. } = &spec.auth
        && value.contains("sk-ant-oat")
    {
        spec.auth = ResolvedAuth::Bearer {
            token: value.clone(),
            source: source.clone(),
        };
    }
}

pub(crate) fn user_agent() -> String {
    format!("claude-cli/{CLAUDE_CODE_VERSION} (external, {CLAUDE_CODE_ENTRYPOINT})")
}

pub(crate) fn to_claude_code_name(name: &str) -> &str {
    CLAUDE_CODE_TOOLS
        .iter()
        .find(|cc| cc.eq_ignore_ascii_case(name))
        .copied()
        .unwrap_or(name)
}

pub(crate) fn from_claude_code_name(name: &str, declared_tools: &[String]) -> String {
    declared_tools
        .iter()
        .find(|t| t.eq_ignore_ascii_case(name))
        .cloned()
        .unwrap_or_else(|| name.to_owned())
}

fn sha256_hex(input: &str) -> String {
    let digest = sha256(input.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Computes the `x-anthropic-billing-header` system block required to route subscription traffic
/// onto the user's Claude Pro/Max plan rather than extra usage.
pub(crate) fn billing_header(first_user_text: &str) -> String {
    let mut c4 = '0';
    let mut c7 = '0';
    let mut c20 = '0';
    for (i, ch) in first_user_text.chars().enumerate().take(21) {
        match i {
            4 => c4 = ch,
            7 => c7 = ch,
            20 => c20 = ch,
            _ => {}
        }
    }
    let sampled: String = [c4, c7, c20].into_iter().collect();
    let suffix = &sha256_hex(&format!("{BILLING_SALT}{sampled}{CLAUDE_CODE_VERSION}"))[..3];
    let cch = &sha256_hex(first_user_text)[..5];
    format!(
        "x-anthropic-billing-header: cc_version={CLAUDE_CODE_VERSION}.{suffix}; cc_entrypoint={CLAUDE_CODE_ENTRYPOINT}; cch={cch};"
    )
}
