//! Claude Pro/Max OAuth subscription wire adaptation for `anthropic-messages`.
//!
//! Anthropic requires OAuth subscription tokens (`sk-ant-oat...`, `carnot auth login anthropic`,
//! or opt-in Claude Code sign-in reuse) to present Claude Code headers, betas, billing header,
//! identity block, and canonical Claude Code tool-name casing. API keys and standard gateways
//! bypass this module completely.

use crate::catalog::{ResolvedAuth, ResolvedProviderSpec};
use crate::oauth::sha256;
use std::fmt::Write as _;

pub(super) const CLAUDE_CODE_VERSION: &str = "2.1.327";
const CLAUDE_CODE_ENTRYPOINT: &str = "sdk-cli";
pub(super) const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.";
const BILLING_SALT: &str = "59cf53e54c78";

pub(super) const CLAUDE_CODE_BETA: &str = "claude-code-20250219";
pub(super) const OAUTH_BETA: &str = "oauth-2025-04-20";
pub(super) const SUBSCRIPTION_BETAS: [&str; 2] = [CLAUDE_CODE_BETA, OAUTH_BETA];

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

/// Returns `true` when `spec` authenticates with a Claude subscription OAuth credential
/// (or explicitly enables subscription framing via `compat.claude_subscription`).
pub(super) fn is_claude_subscription(spec: &ResolvedProviderSpec) -> bool {
    if let Some(explicit) = spec.compat.claude_subscription {
        return explicit;
    }
    match &spec.auth {
        ResolvedAuth::ClaudeCode { .. } => true,
        ResolvedAuth::OAuth { .. } => spec.compat.claude_subscription_oauth == Some(true),
        ResolvedAuth::Bearer { token, .. } => token.contains("sk-ant-oat"),
        ResolvedAuth::Header { value, .. } => value.contains("sk-ant-oat"),
        ResolvedAuth::None | ResolvedAuth::Query { .. } => false,
    }
}

/// Ensures an `sk-ant-oat...` token accidentally supplied through an `x-api-key` env var is sent
/// via `Authorization: Bearer` instead of `x-api-key`.
pub(super) fn normalize_subscription_auth(spec: &mut ResolvedProviderSpec) {
    if let ResolvedAuth::Header { value, source, .. } = &spec.auth
        && value.contains("sk-ant-oat")
    {
        spec.auth = ResolvedAuth::Bearer {
            token: value.clone(),
            source: source.clone(),
        };
    }
}

pub(super) fn user_agent() -> String {
    format!("claude-cli/{CLAUDE_CODE_VERSION} (external, {CLAUDE_CODE_ENTRYPOINT})")
}

pub(super) fn to_claude_code_name(name: &str) -> &str {
    CLAUDE_CODE_TOOLS
        .iter()
        .find(|cc| cc.eq_ignore_ascii_case(name))
        .copied()
        .unwrap_or(name)
}

pub(super) fn from_claude_code_name(name: &str, declared_tools: &[String]) -> String {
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
pub(super) fn billing_header(first_user_text: &str) -> String {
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
