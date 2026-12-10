//! Deferred `ReadTranscript` tool for lossless post-compaction history retrieval.
//!
//! `SessionStore` keeps every append-only `SessionEntry::Message` in chronological order even after
//! compaction folds older turns out of `active_messages`. `ReadTranscript` is registered with
//! `defer_loading: true` (0 eager prefix tokens) and holds only a `Weak<Mutex<SessionStore>>` so
//! `Agent` ownership stays strictly acyclic and `SessionLease` drops deterministically.

use carnot_cas::redact_secrets;
use carnot_core::{
    ContentBlock, Message, Result, Role, ToolEffects, ToolOutput, ToolResultBlock, ToolSpec,
};
use carnot_session::{SessionEntry, SessionStore};
use carnot_tools::{BoxFuture, Tool};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock, Weak};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

pub const READ_TRANSCRIPT_TOOL_NAME: &str = "ReadTranscript";

pub(crate) type SharedSessionRef = Arc<OnceLock<Weak<Mutex<SessionStore>>>>;

const DEFAULT_LIMIT: usize = 10;
const MAX_LIMIT: usize = 50;
const MAX_ENTRY_CHARS: usize = 3_000;
const MAX_OUTPUT_BYTES: usize = 24_000;

#[derive(Debug)]
pub(crate) struct ReadTranscriptTool {
    session: SharedSessionRef,
}

impl ReadTranscriptTool {
    pub(crate) fn new(session: SharedSessionRef) -> Self {
        Self { session }
    }
}

impl Tool for ReadTranscriptTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: READ_TRANSCRIPT_TOOL_NAME.into(),
            description: "Read persisted session messages (including compacted turns).".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "start_index": { "type": "integer" },
                    "limit": { "type": "integer" },
                    "tail": { "type": "boolean" },
                    "role": { "type": "string", "enum": ["user", "assistant", "system"] },
                    "query": { "type": "string" },
                    "include_tool_outputs": { "type": "boolean" }
                }
            }),
            defer_loading: true,
        }
    }

    fn effects(&self, _input: &Value) -> ToolEffects {
        ToolEffects::global_read_no_eager()
    }

    fn execute(
        &self,
        input: Value,
        _cancel: CancellationToken,
    ) -> BoxFuture<'_, Result<ToolOutput>> {
        let session_ref = Arc::clone(&self.session);
        Box::pin(async move {
            let Some(session_arc) = session_ref.get().and_then(Weak::upgrade) else {
                return Ok(ToolOutput::err_text(
                    "ReadTranscript error: session store is not attached.",
                ));
            };

            let start_index = match input.get("start_index") {
                None | Some(Value::Null) => 0usize,
                Some(v) => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(idx) => idx,
                    None => {
                        return Ok(ToolOutput::err_text(
                            "ReadTranscript `start_index` must be a non-negative integer",
                        ));
                    }
                },
            };
            let limit = match input.get("limit") {
                None | Some(Value::Null) => DEFAULT_LIMIT,
                Some(v) => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(n) if (1..=MAX_LIMIT).contains(&n) => n,
                    _ => {
                        return Ok(ToolOutput::err_text(format!(
                            "ReadTranscript `limit` must be an integer between 1 and {MAX_LIMIT}"
                        )));
                    }
                },
            };
            let tail = input.get("tail").and_then(Value::as_bool).unwrap_or(false);
            let role_filter = match input.get("role") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_str() {
                    Some("user") => Some(Role::User),
                    Some("assistant") => Some(Role::Assistant),
                    Some("system") => Some(Role::System),
                    _ => {
                        return Ok(ToolOutput::err_text(
                            "ReadTranscript `role` must be one of: user, assistant, system",
                        ));
                    }
                },
            };
            let query = input
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
            let include_tool_outputs = input
                .get("include_tool_outputs")
                .and_then(Value::as_bool)
                .unwrap_or(true);

            let rendered = {
                let store = session_arc.lock().await;
                render_transcript_slice(
                    store.entries(),
                    store.active_messages().len(),
                    start_index,
                    limit,
                    tail,
                    role_filter,
                    query.as_deref(),
                    include_tool_outputs,
                )
            };

            Ok(ToolOutput::ok_text(redact_secrets(&rendered)))
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "pure transcript slice formatter mirrors the six schema parameters plus active count"
)]
fn render_transcript_slice(
    entries: &[SessionEntry],
    active_messages: usize,
    start_index: usize,
    limit: usize,
    tail: bool,
    role_filter: Option<Role>,
    query_lower: Option<&str>,
    include_tool_outputs: bool,
) -> String {
    let mut compactions = 0usize;
    let mut messages: Vec<(usize, &Message)> = Vec::new();
    for entry in entries {
        match entry {
            SessionEntry::Message { message, .. } => {
                let idx = messages.len();
                messages.push((idx, message));
            }
            SessionEntry::Compaction { .. } => {
                compactions += 1;
            }
            _ => {}
        }
    }
    let total_messages = messages.len();

    let mut matched: Vec<(usize, String)> = Vec::new();
    for (idx, msg) in messages {
        if !tail && idx < start_index {
            continue;
        }
        if role_filter.is_some_and(|r| msg.role != r) {
            continue;
        }
        // Redact secrets on the FULL unclipped message BEFORE query matching or clipping so a
        // multi-KB PEM private key can never lose its footer before redaction and `query` matches
        // content past `MAX_ENTRY_CHARS` without revealing redacted secrets.
        let full_redacted =
            redact_secrets(&format_message_body_unclipped(msg, include_tool_outputs));
        if let Some(q) = query_lower
            && !full_redacted.to_ascii_lowercase().contains(q)
        {
            continue;
        }
        let body = clip_entry_for_query(&full_redacted, query_lower, MAX_ENTRY_CHARS);
        matched.push((idx, body));
    }

    let matched_count = matched.len();
    let selected: &[(usize, String)] = if tail && matched_count > limit {
        &matched[matched_count - limit..]
    } else if matched_count > limit {
        &matched[..limit]
    } else {
        &matched[..]
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "[transcript persisted_messages={total_messages} active_messages={active_messages} compactions={compactions} matched={matched_count} returned={}]",
        selected.len()
    );
    if selected.is_empty() {
        out.push_str("(no matching persisted messages)");
        return out;
    }

    let mut truncated_bytes = false;
    let mut shown = 0usize;
    let mut last_idx = 0usize;
    for (idx, body) in selected {
        let block = format!("\n--- #{idx} ---\n{body}\n");
        if shown > 0 && out.len() + block.len() > MAX_OUTPUT_BYTES {
            truncated_bytes = true;
            break;
        }
        if out.len() + block.len() > MAX_OUTPUT_BYTES {
            let avail = MAX_OUTPUT_BYTES.saturating_sub(out.len());
            out.push_str(carnot_core::clip_utf8(&block, avail));
            out.push_str("\n...[output byte cap reached]");
            truncated_bytes = true;
            shown += 1;
            last_idx = *idx;
            break;
        }
        out.push_str(&block);
        shown += 1;
        last_idx = *idx;
    }

    if truncated_bytes || (!tail && matched_count > shown) {
        let _ = write!(
            out,
            "\n[more matches available: pass start_index={} to continue]",
            last_idx + 1
        );
    }
    out
}

fn format_message_body_unclipped(msg: &Message, include_tool_outputs: bool) -> String {
    let role_str = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    let mut parts: Vec<String> = Vec::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text } => {
                if !text.is_empty() {
                    parts.push(text.clone());
                }
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                parts.push(format!("[tool_use {name} id={id} input={input}]"));
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                if include_tool_outputs {
                    let mut text_buf = String::new();
                    for tb in content {
                        match tb {
                            ToolResultBlock::Text { text } => {
                                if !text_buf.is_empty() {
                                    text_buf.push('\n');
                                }
                                text_buf.push_str(text);
                            }
                            ToolResultBlock::Image { media_type, .. } => {
                                if !text_buf.is_empty() {
                                    text_buf.push('\n');
                                }
                                let _ = write!(text_buf, "[image {media_type}]");
                            }
                        }
                    }
                    parts.push(format!(
                        "[tool_result id={tool_use_id} is_error={is_error}]\n{text_buf}"
                    ));
                } else {
                    parts.push(format!(
                        "[tool_result id={tool_use_id} is_error={is_error} output_omitted=true]"
                    ));
                }
            }
            ContentBlock::Image { media_type, .. } => {
                parts.push(format!("[image {media_type}]"));
            }
            ContentBlock::Thinking { .. } | ContentBlock::Opaque { .. } => {}
        }
    }
    if parts.is_empty() {
        format!("[{role_str}] (empty)")
    } else {
        format!("[{role_str}]\n{}", parts.join("\n"))
    }
}

/// Clips an already-redacted entry to `max_chars`; when `query_lower` matches past the leading
/// window, centers the returned window around the match so deep matches remain visible.
fn clip_entry_for_query(redacted: &str, query_lower: Option<&str>, max_chars: usize) -> String {
    if redacted.chars().count() <= max_chars {
        return redacted.to_string();
    }
    if let Some(q) = query_lower
        && let Some(match_byte) = redacted.to_ascii_lowercase().find(q)
    {
        let match_char = redacted[..match_byte.min(redacted.len())].chars().count();
        if match_char >= max_chars.saturating_sub(q.chars().count()) {
            let half = max_chars / 2;
            let start_char = match_char.saturating_sub(half);
            let start_byte = redacted
                .char_indices()
                .nth(start_char)
                .map_or(0, |(b, _)| b);
            let tail = &redacted[start_byte..];
            let clipped = clip_chars(tail, max_chars);
            return format!("…[clipped]\n{clipped}");
        }
    }
    clip_chars(redacted, max_chars)
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.char_indices();
    match iter.nth(max_chars) {
        Some((byte_idx, _)) => format!("{}…[clipped]", &s[..byte_idx]),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn read_transcript_reads_pre_compaction_messages_filters_and_redacts_secrets() {
        let mut store = SessionStore::create(None, "m".into(), "sys".into(), vec![]).expect("new");
        store
            .push_message(Message::user_text(
                "Initial token ghp_1234567890abcdefghij1234567890abcdef and constraint ALPHA-42",
            ))
            .expect("push 0");
        store
            .push_message(Message::assistant_text("Acknowledged constraint ALPHA-42"))
            .expect("push 1");
        store
            .push_message(Message::user_text("Second follow-up BETA-99"))
            .expect("push 2");
        store
            .apply_compaction("[carnot:compaction]\nsummary".into(), 1)
            .expect("compact");
        // Active context now holds summary + 1 tail message; persisted history still holds all 3!
        assert!(store.active_messages().len() <= 2);

        let arc_store = Arc::new(Mutex::new(store));
        let slot: SharedSessionRef = Arc::new(OnceLock::new());
        let _ = slot.set(Arc::downgrade(&arc_store));
        let tool = ReadTranscriptTool::new(slot);
        assert!(tool.spec().defer_loading);
        assert_eq!(
            tool.effects(&json!({})),
            ToolEffects::global_read_no_eager()
        );

        let out = tool
            .execute(
                json!({ "query": "alpha-42", "role": "user" }),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        assert!(!out.is_error, "{:?}", out.blocks);
        let text = out
            .blocks
            .iter()
            .filter_map(|b| match b {
                ToolResultBlock::Text { text } => Some(text.as_str()),
                ToolResultBlock::Image { .. } => None,
            })
            .collect::<String>();
        assert!(text.contains("persisted_messages=3"), "{text}");
        assert!(text.contains("compactions=1"), "{text}");
        assert!(text.contains("ALPHA-42"), "{text}");
        assert!(!text.contains("BETA-99"), "{text}");
        assert!(
            !text.contains("ghp_1234567890abcdefghij1234567890abcdef"),
            "secrets must be redacted from transcript output: {text}"
        );
    }

    #[tokio::test]
    async fn read_transcript_supports_tail_and_pagination() {
        let mut store = SessionStore::create(None, "m".into(), "sys".into(), vec![]).expect("new");
        for i in 0..5 {
            store
                .push_message(Message::user_text(format!("msg-{i}")))
                .expect("push");
        }
        let arc_store = Arc::new(Mutex::new(store));
        let slot: SharedSessionRef = Arc::new(OnceLock::new());
        let _ = slot.set(Arc::downgrade(&arc_store));
        let tool = ReadTranscriptTool::new(slot);

        let tail_out = tool
            .execute(
                json!({ "tail": true, "limit": 2 }),
                CancellationToken::new(),
            )
            .await
            .expect("tail");
        let tail_txt = format!("{:?}", tail_out.blocks);
        assert!(
            tail_txt.contains("msg-3") && tail_txt.contains("msg-4"),
            "{tail_txt}"
        );
        assert!(!tail_txt.contains("msg-1"), "{tail_txt}");

        let page_out = tool
            .execute(
                json!({ "start_index": 2, "limit": 2 }),
                CancellationToken::new(),
            )
            .await
            .expect("page");
        let page_txt = format!("{:?}", page_out.blocks);
        assert!(
            page_txt.contains("msg-2") && page_txt.contains("msg-3"),
            "{page_txt}"
        );
        assert!(page_txt.contains("start_index=4"), "{page_txt}");
    }

    #[tokio::test]
    async fn read_transcript_redacts_long_pem_before_clipping_and_finds_deep_query() {
        let mut store = SessionStore::create(None, "m".into(), "sys".into(), vec![]).expect("new");
        let pem_body = "MIIEpAIBAAKCAQEA".repeat(260);
        let msg = format!(
            "-----BEGIN RSA PRIVATE KEY-----\n{pem_body}\n-----END RSA PRIVATE KEY-----\nTAIL_MARKER_Z99"
        );
        store.push_message(Message::user_text(msg)).expect("push");

        let arc_store = Arc::new(Mutex::new(store));
        let slot: SharedSessionRef = Arc::new(OnceLock::new());
        let _ = slot.set(Arc::downgrade(&arc_store));
        let tool = ReadTranscriptTool::new(slot);

        let out = tool
            .execute(
                json!({ "query": "tail_marker_z99" }),
                CancellationToken::new(),
            )
            .await
            .expect("exec");
        let text = out
            .blocks
            .iter()
            .filter_map(|b| match b {
                ToolResultBlock::Text { text } => Some(text.as_str()),
                ToolResultBlock::Image { .. } => None,
            })
            .collect::<String>();
        assert!(
            text.contains("TAIL_MARKER_Z99"),
            "deep query must match: {text}"
        );
        assert!(
            !text.contains("MIIEpAIBAAKCAQEA"),
            "long PEM private key body must be redacted before clipping: {text}"
        );

        // Deep marker past 600 chars inside a ToolUse JSON argument must also match `query`.
        let mut store2 = SessionStore::create(None, "m".into(), "sys".into(), vec![]).expect("new");
        let pad = "a".repeat(800);
        store2
            .push_message(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "tc_deep".into(),
                    name: "Bash".into(),
                    input: json!({ "command": format!("echo {pad} DEEP_ARG_NEEDLE_77") }),
                    invalid_json: None,
                    provider_meta: None,
                    origin: None,
                }],
            })
            .expect("push");
        let arc_store2 = Arc::new(Mutex::new(store2));
        let slot2: SharedSessionRef = Arc::new(OnceLock::new());
        let _ = slot2.set(Arc::downgrade(&arc_store2));
        let tool2 = ReadTranscriptTool::new(slot2);
        let out2 = tool2
            .execute(
                json!({ "query": "deep_arg_needle_77" }),
                CancellationToken::new(),
            )
            .await
            .expect("exec2");
        let text2 = format!("{:?}", out2.blocks);
        assert!(
            text2.contains("DEEP_ARG_NEEDLE_77"),
            "query must search full unclipped ToolUse arguments: {text2}"
        );
    }
}
