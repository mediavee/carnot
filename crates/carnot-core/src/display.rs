//! One-line display formatting shared by the plain REPL, the TUI and the protocol hosts.

use serde_json::Value;
use std::path::{Path, PathBuf};

/// Renders `p` with the home directory collapsed to `~`.
pub fn shorten_path(p: &Path) -> String {
    let full = p.display().to_string();
    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home).display().to_string();
        if let Some(rest) = full.strip_prefix(&h) {
            return format!("~{rest}");
        }
    }
    full
}

/// First non-blank line of `s`, trimmed and cut to `max_chars` characters with a trailing `…`.
pub fn clip_one_line(s: &str, max_chars: usize) -> String {
    let first = s
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let count = first.chars().count();
    if count <= max_chars {
        first.to_string()
    } else {
        let head: String = first.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// `[worker:<name>] ` when a fleet worker issued the call, empty otherwise.
pub fn worker_prefix(input: &Value) -> String {
    input
        .get("_carnot_worker")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|w| format!("[worker:{w}] "))
        .unwrap_or_default()
}

/// One-line summary of a tool call (`Read src/lib.rs`, `Grep /pattern/`), unwrapping
/// `CallDeferredTool` to the tool it invokes.
pub fn summarize_tool_call(tool: &str, input: &Value) -> String {
    let (effective_tool, effective_input) = if tool == "CallDeferredTool" {
        let inner_name = input
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("CallDeferredTool");
        let inner_args = input.get("arguments").unwrap_or(input);
        (inner_name, inner_args)
    } else {
        (tool, input)
    };

    let detail = match effective_tool {
        "Read" | "Edit" | "Write" => effective_input
            .get("file_path")
            .or_else(|| effective_input.get("path"))
            .and_then(Value::as_str)
            .map(|s| clip_one_line(s, 72)),
        "Bash" => effective_input
            .get("command")
            .and_then(Value::as_str)
            .map(|s| clip_one_line(s, 72)),
        "CodeMode" => effective_input
            .get("code")
            .and_then(Value::as_str)
            .map(|s| {
                let first = s
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty() && !l.starts_with("```"))
                    .unwrap_or("js");
                clip_one_line(first, 64)
            }),
        "Grep" => effective_input
            .get("pattern")
            .and_then(Value::as_str)
            .map(|s| format!("/{}/", clip_one_line(s, 56))),
        "WebFetch" => effective_input
            .get("url")
            .and_then(Value::as_str)
            .map(|s| clip_one_line(s, 72)),
        "WebSearch" | "ToolSearch" | "MemorySearch" => effective_input
            .get("query")
            .and_then(Value::as_str)
            .map(|s| clip_one_line(s, 64)),
        "MemorySave" => effective_input
            .get("title")
            .or_else(|| effective_input.get("id"))
            .and_then(Value::as_str)
            .map(|s| clip_one_line(s, 64)),
        "LspQuery" => {
            let op = effective_input
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("query");
            let fp = effective_input
                .get("file_path")
                .and_then(Value::as_str)
                .unwrap_or("");
            Some(clip_one_line(&format!("{op} {fp}"), 72))
        }
        "Subagent" => {
            let mut tags = Vec::new();
            if let Some(n) = effective_input
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                tags.push(n.to_string());
            }
            if effective_input
                .get("land")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                tags.push("land".to_string());
            }
            if effective_input
                .get("fork")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                tags.push("fork".to_string());
            }
            if let Some(m) = effective_input
                .get("model")
                .or_else(|| effective_input.get("provider"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                tags.push(m.to_string());
            }
            let body = effective_input
                .get("task")
                .or_else(|| effective_input.get("job"))
                .and_then(Value::as_str)
                .map(|s| clip_one_line(s, 56))
                .unwrap_or_default();
            if tags.is_empty() {
                (!body.is_empty()).then_some(body)
            } else if body.is_empty() {
                Some(format!("[{}]", tags.join(" · ")))
            } else {
                Some(format!("[{}] {body}", tags.join(" · ")))
            }
        }
        "SendMessage" => {
            let to = effective_input
                .get("to")
                .and_then(Value::as_str)
                .unwrap_or("?");
            let msg = effective_input
                .get("message")
                .and_then(Value::as_str)
                .map(|s| clip_one_line(s, 52))
                .unwrap_or_default();
            Some(format!("→ {to}: {msg}"))
        }
        _ => None,
    };

    let worker_prefix = worker_prefix(input);
    match detail {
        Some(d) if !d.is_empty() => format!("{worker_prefix}{effective_tool} {d}"),
        _ => format!("{worker_prefix}{effective_tool}"),
    }
}

/// Compact token count (`950`, `12.3k`, `1.2M`).
pub fn fmt_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}
