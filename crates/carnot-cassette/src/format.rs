//! Portable single-file JSONL v1 cassette format with BLAKE3 content-addressed blob deduplication.

use base64::Engine as _;
use carnot_cas::{CasStore, redact_secrets_cow};
use carnot_core::{
    CarnotError, ContentBlock, Message, RateLimitWindow, Result, Role, StopReason, ToolOutput,
    ToolResultBlock, ToolSpec, Usage, canonicalize_json,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Current portable cassette schema version.
pub const CASSETTE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlobEncoding {
    Utf8,
    Base64,
}

/// Top-level cassette metadata written as line 1 (after initial static prefix blobs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CassetteHeader {
    pub version: u32,
    pub cassette_id: String,
    pub created_unix_ms: u64,
    pub provider: String,
    pub model: String,
    pub static_system_prompt_blob: String,
    pub tools_blob: String,
    pub prefix_hash: String,
    pub redacted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_label: Option<String>,
}

/// Recorded provider-side error or stream failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedProviderError {
    pub message: String,
    pub retryable: bool,
    #[serde(default)]
    pub context_overflow: bool,
}

/// Recorded single LLM request/response exchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedLlmTurn {
    pub turn: u64,
    pub timestamp_unix_ms: u64,
    pub provider: String,
    pub model: String,
    pub prefix_hash: String,
    pub request_digest: String,
    pub messages_blob: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_blob: Option<String>,
    pub usage: Usage,
    pub stop_reason: StopReason,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rate_limits: Vec<RateLimitWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RecordedProviderError>,
    pub duration_ms: u64,
}

/// Recorded single tool invocation (`tool_use` + `tool_result`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedToolCall {
    pub seq: u64,
    pub turn: u64,
    pub timestamp_unix_ms: u64,
    pub call_id: String,
    pub tool: String,
    pub input: serde_json::Value,
    pub input_digest: String,
    pub output_blob: String,
    pub is_error: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cas_hashes: Vec<String>,
}

/// Append-only JSONL entry inside a `.cassette.jsonl` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "entry_type", rename_all = "snake_case")]
pub enum CassetteEntry {
    Header(CassetteHeader),
    Blob {
        hash: String,
        encoding: BlobEncoding,
        bytes: usize,
        data: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cas_rel_path: Option<String>,
    },
    LlmTurn(RecordedLlmTurn),
    ToolCall(RecordedToolCall),
}

/// Human- and machine-readable summary emitted by `carnot replay --inspect`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassetteSummary {
    pub version: u32,
    pub cassette_id: String,
    pub provider: String,
    pub model: String,
    pub prefix_hash: String,
    pub redacted: bool,
    pub llm_turns: usize,
    pub tool_calls: usize,
    pub unique_blobs: usize,
    pub total_blob_bytes: usize,
    pub cas_blobs_linked: usize,
    pub recorded_cost_usd: f64,
    pub turns: Vec<CassetteTurnOverview>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassetteTurnOverview {
    pub turn: u64,
    pub model: String,
    pub stop_reason: StopReason,
    pub tools_called: Vec<String>,
    pub cost_usd: f64,
    pub duration_ms: u64,
}

/// Verified, in-memory portable cassette loaded from disk.
#[derive(Debug, Clone)]
pub struct Cassette {
    pub header: CassetteHeader,
    pub blobs: BTreeMap<String, Vec<u8>>,
    pub cas_blob_paths: BTreeMap<String, String>,
    pub llm_turns: Vec<RecordedLlmTurn>,
    pub tool_calls: Vec<RecordedToolCall>,
}

impl Cassette {
    /// Loads and verifies a portable `.cassette.jsonl` file.
    ///
    /// Every `Blob` entry is checked against its 256-bit BLAKE3 digest (fail-closed on corruption).
    /// Tolerates a single truncated final line if the recording process crashed mid-write.
    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        let raw_lines: Vec<String> = reader.lines().collect::<std::io::Result<Vec<_>>>()?;

        let mut header: Option<CassetteHeader> = None;
        let mut blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut cas_blob_paths: BTreeMap<String, String> = BTreeMap::new();
        let mut llm_turns: Vec<RecordedLlmTurn> = Vec::new();
        let mut tool_calls: Vec<RecordedToolCall> = Vec::new();

        let last_non_empty = raw_lines.iter().rposition(|l| !l.trim().is_empty());

        for (idx, line) in raw_lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: CassetteEntry = match serde_json::from_str(trimmed) {
                Ok(e) => e,
                Err(e) => {
                    if Some(idx) == last_non_empty && header.is_some() {
                        break;
                    }
                    return Err(CarnotError::Session(format!(
                        "corrupt cassette entry at line {}: {e}",
                        idx + 1
                    )));
                }
            };
            match entry {
                CassetteEntry::Header(h) => {
                    if h.version != CASSETTE_VERSION {
                        return Err(CarnotError::Session(format!(
                            "unsupported cassette version {} (expected {CASSETTE_VERSION})",
                            h.version
                        )));
                    }
                    header = Some(h);
                }
                CassetteEntry::Blob {
                    hash,
                    encoding,
                    bytes,
                    data,
                    cas_rel_path,
                } => {
                    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(CarnotError::Session(format!(
                            "invalid cassette blob BLAKE3 key at line {}: {hash}",
                            idx + 1
                        )));
                    }
                    let decoded = match encoding {
                        BlobEncoding::Utf8 => data.into_bytes(),
                        BlobEncoding::Base64 => base64::engine::general_purpose::STANDARD
                            .decode(data)
                            .map_err(|e| {
                                CarnotError::Session(format!(
                                    "invalid base64 cassette blob `{hash}`: {e}"
                                ))
                            })?,
                    };
                    if decoded.len() != bytes {
                        return Err(CarnotError::Session(format!(
                            "cassette blob `{hash}` byte length mismatch: expected {bytes}, got {}",
                            decoded.len()
                        )));
                    }
                    let actual = blake3::hash(&decoded).to_hex().to_string();
                    if actual != hash {
                        return Err(CarnotError::Session(format!(
                            "cassette blob integrity mismatch for `{hash}`: actual `{actual}`"
                        )));
                    }
                    if let Some(rel) = cas_rel_path {
                        cas_blob_paths.insert(hash.clone(), rel);
                    }
                    blobs.insert(hash, decoded);
                }
                CassetteEntry::LlmTurn(t) => llm_turns.push(t),
                CassetteEntry::ToolCall(tc) => tool_calls.push(tc),
            }
        }

        let header = header.ok_or_else(|| {
            CarnotError::Session(format!(
                "cassette `{}` is missing required header entry",
                path.display()
            ))
        })?;

        let cassette = Self {
            header,
            blobs,
            cas_blob_paths,
            llm_turns,
            tool_calls,
        };
        cassette.validate_references()?;
        Ok(cassette)
    }

    fn validate_references(&self) -> Result<()> {
        let ensure = |hash: &str, label: &str| -> Result<()> {
            if self.blobs.contains_key(hash) {
                Ok(())
            } else {
                Err(CarnotError::Session(format!(
                    "cassette missing referenced {label} blob `{hash}`"
                )))
            }
        };
        ensure(
            &self.header.static_system_prompt_blob,
            "static_system_prompt",
        )?;
        ensure(&self.header.tools_blob, "tools")?;
        for t in &self.llm_turns {
            ensure(&t.messages_blob, "messages")?;
            if let Some(ref rb) = t.response_blob {
                ensure(rb, "response")?;
            }
        }
        for tc in &self.tool_calls {
            ensure(&tc.output_blob, "tool_output")?;
        }
        Ok(())
    }

    pub fn blob_bytes(&self, hash: &str) -> Result<&[u8]> {
        self.blobs.get(hash).map(Vec::as_slice).ok_or_else(|| {
            CarnotError::Session(format!("cassette blob `{hash}` not found in archive"))
        })
    }

    pub fn blob_utf8(&self, hash: &str) -> Result<&str> {
        let bytes = self.blob_bytes(hash)?;
        std::str::from_utf8(bytes)
            .map_err(|e| CarnotError::Session(format!("cassette blob `{hash}` is not UTF-8: {e}")))
    }

    pub fn static_system_prompt(&self) -> Result<String> {
        self.blob_utf8(&self.header.static_system_prompt_blob)
            .map(ToString::to_string)
    }

    pub fn tools(&self) -> Result<Vec<ToolSpec>> {
        let raw = self.blob_utf8(&self.header.tools_blob)?;
        Ok(serde_json::from_str(raw)?)
    }

    pub fn turn_messages(&self, turn: &RecordedLlmTurn) -> Result<Vec<Message>> {
        let raw = self.blob_utf8(&turn.messages_blob)?;
        Ok(serde_json::from_str(raw)?)
    }

    pub fn turn_response(&self, turn: &RecordedLlmTurn) -> Result<Option<Message>> {
        match &turn.response_blob {
            Some(h) => {
                let raw = self.blob_utf8(h)?;
                Ok(Some(serde_json::from_str(raw)?))
            }
            None => Ok(None),
        }
    }

    pub fn tool_output(&self, tc: &RecordedToolCall) -> Result<ToolOutput> {
        let raw = self.blob_utf8(&tc.output_blob)?;
        Ok(serde_json::from_str(raw)?)
    }

    /// Extracts chronological user prompt texts from the recorded LLM exchanges so offline
    /// `carnot replay <cassette>` can re-drive the session without requiring `-p`.
    pub fn extract_user_prompts(&self) -> Result<Vec<String>> {
        let mut prompts: Vec<String> = Vec::new();
        let mut seen_user_msgs: usize = 0;

        for turn in &self.llm_turns {
            let msgs = self.turn_messages(turn)?;
            let user_msgs: Vec<&Message> = msgs
                .iter()
                .filter(|m| m.role == Role::User && m.has_text() && !m.has_tool_result())
                .collect();
            for msg in user_msgs.into_iter().skip(seen_user_msgs) {
                let text = strip_turn1_injected_blocks(&msg.text_concat());
                if !text.is_empty() {
                    prompts.push(text);
                }
                seen_user_msgs += 1;
            }
        }
        Ok(prompts)
    }

    /// Restores any recorded `carnot-cas` `.carnot/h/<hash>.log` blobs into `cas` if requested.
    pub fn hydrate_cas_blobs(&self, cas: &CasStore) -> Result<usize> {
        let mut restored = 0usize;
        for hash in self.cas_blob_paths.keys() {
            if let Some(bytes) = self.blobs.get(hash) {
                let _ = cas.put_bytes(bytes)?;
                restored += 1;
            }
        }
        Ok(restored)
    }

    pub fn summary(&self) -> CassetteSummary {
        let total_blob_bytes: usize = self.blobs.values().map(Vec::len).sum();
        let recorded_cost_usd: f64 = self.llm_turns.iter().map(|t| t.usage.cost_usd).sum();
        let mut turns = Vec::with_capacity(self.llm_turns.len());
        for t in &self.llm_turns {
            let tools_called: Vec<String> = self
                .tool_calls
                .iter()
                .filter(|tc| tc.turn == t.turn)
                .map(|tc| tc.tool.clone())
                .collect();
            turns.push(CassetteTurnOverview {
                turn: t.turn,
                model: t.model.clone(),
                stop_reason: t.stop_reason,
                tools_called,
                cost_usd: t.usage.cost_usd,
                duration_ms: t.duration_ms,
            });
        }
        CassetteSummary {
            version: self.header.version,
            cassette_id: self.header.cassette_id.clone(),
            provider: self.header.provider.clone(),
            model: self.header.model.clone(),
            prefix_hash: self.header.prefix_hash.clone(),
            redacted: self.header.redacted,
            llm_turns: self.llm_turns.len(),
            tool_calls: self.tool_calls.len(),
            unique_blobs: self.blobs.len(),
            total_blob_bytes,
            cas_blobs_linked: self.cas_blob_paths.len(),
            recorded_cost_usd,
            turns,
        }
    }
}

/// Strips Carnot's Turn-1 injected metadata blocks (`[workspace-facts]`, `[project-instructions:*]`,
/// `[date: YYYY-MM-DD UTC]`) when extracting the raw user prompt from Turn-1's recorded message.
fn strip_turn1_injected_blocks(raw: &str) -> String {
    let mut rest = raw.trim();
    loop {
        if rest.starts_with("[workspace-facts]")
            || rest.starts_with("[project-instructions:")
            || rest.starts_with("[skills-directory]")
            || rest.starts_with("[deferred-tools]")
            || rest.starts_with("[date: ")
        {
            if let Some((_, after)) = rest.split_once("\n\n") {
                rest = after.trim();
                continue;
            }
            return String::new();
        }
        break;
    }
    rest.to_string()
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub(crate) fn canonical_input_digest(input: &serde_json::Value) -> String {
    let canon = canonicalize_json(input);
    let bytes = serde_json::to_vec(&canon).unwrap_or_default();
    blake3::hash(&bytes).to_hex().to_string()
}

pub(crate) fn request_digest(model: &str, prefix_hash: &str, messages_blob_hash: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(model.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(prefix_hash.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(messages_blob_hash.as_bytes());
    hasher.finalize().to_hex().to_string()
}

pub(crate) fn redact_str(s: &str, enabled: bool) -> String {
    if !enabled {
        return s.to_string();
    }
    match redact_secrets_cow(s) {
        Cow::Borrowed(_) => s.to_string(),
        Cow::Owned(clean) => clean,
    }
}

pub(crate) fn redact_json_value(v: &serde_json::Value, enabled: bool) -> serde_json::Value {
    if !enabled {
        return v.clone();
    }
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(redact_str(s, true)),
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(|x| redact_json_value(x, true)).collect())
        }
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                out.insert(k.clone(), redact_json_value(val, true));
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

pub(crate) fn redact_message(msg: &Message, enabled: bool) -> Message {
    if !enabled {
        return msg.clone();
    }
    let content = msg
        .content
        .iter()
        .map(|b| match b {
            ContentBlock::Text { text } => ContentBlock::Text {
                text: redact_str(text, true),
            },
            ContentBlock::Thinking {
                thinking,
                signature,
                origin,
            } => ContentBlock::Thinking {
                thinking: redact_str(thinking, true),
                signature: signature.clone(),
                origin: origin.clone(),
            },
            ContentBlock::ToolUse {
                id,
                name,
                input,
                invalid_json,
                provider_meta,
                origin,
            } => ContentBlock::ToolUse {
                id: id.clone(),
                name: name.clone(),
                input: redact_json_value(input, true),
                invalid_json: invalid_json.as_ref().map(|s| redact_str(s, true)),
                provider_meta: provider_meta.clone(),
                origin: origin.clone(),
            },
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => ContentBlock::ToolResult {
                tool_use_id: tool_use_id.clone(),
                content: content
                    .iter()
                    .map(|tb| match tb {
                        ToolResultBlock::Text { text } => ToolResultBlock::Text {
                            text: redact_str(text, true),
                        },
                        img @ ToolResultBlock::Image { .. } => img.clone(),
                    })
                    .collect(),
                is_error: *is_error,
            },
            ContentBlock::Image { .. } | ContentBlock::Opaque { .. } => b.clone(),
        })
        .collect();
    Message {
        role: msg.role,
        content,
    }
}

pub(crate) fn redact_tool_output(out: &ToolOutput, enabled: bool) -> ToolOutput {
    if !enabled {
        return out.clone();
    }
    let blocks = out
        .blocks
        .iter()
        .map(|b| match b {
            ToolResultBlock::Text { text } => ToolResultBlock::Text {
                text: redact_str(text, true),
            },
            img @ ToolResultBlock::Image { .. } => img.clone(),
        })
        .collect();
    ToolOutput {
        blocks,
        is_error: out.is_error,
        details: redact_json_value(&out.details, true),
    }
}

/// Scans a `ToolOutput` for `.carnot/h/<64hex>.log` BLAKE3 CAS handle references.
pub(crate) fn extract_cas_handles(out: &ToolOutput) -> Vec<(String, String)> {
    let mut found: BTreeSet<(String, String)> = BTreeSet::new();
    let mut scan_str = |s: &str| {
        let mut cursor = s;
        while let Some(pos) = cursor.find(".carnot/h/") {
            let after = &cursor[pos + ".carnot/h/".len()..];
            if after.len() >= 68 {
                let candidate = &after[..64];
                if candidate.bytes().all(|b| b.is_ascii_hexdigit())
                    && after[64..].starts_with(".log")
                {
                    let hash = candidate.to_ascii_lowercase();
                    let rel = format!(".carnot/h/{hash}.log");
                    found.insert((hash, rel));
                }
            }
            cursor = &cursor[pos + ".carnot/h/".len()..];
        }
    };

    for b in &out.blocks {
        if let ToolResultBlock::Text { text } = b {
            scan_str(text);
        }
    }
    if let Some(h) = out
        .details
        .get("handle")
        .and_then(serde_json::Value::as_str)
    {
        scan_str(h);
    }
    found.into_iter().collect()
}
