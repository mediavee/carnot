//! Thin recording wrappers around `carnot_ai::Provider` and `carnot_tools::ToolWrapper`.

use crate::format::{
    BlobEncoding, CASSETTE_VERSION, CassetteEntry, CassetteHeader, RecordedLlmTurn,
    RecordedProviderError, RecordedToolCall, canonical_input_digest, extract_cas_handles,
    now_unix_ms, redact_json_value, redact_message, redact_str, redact_tool_output, request_digest,
};
use base64::Engine as _;
use carnot_ai::{BoxFuture as AiBoxFuture, Provider, ProviderRequest, StreamEvent};
use carnot_cas::CasStore;
use carnot_core::{
    CacheTtl, CarnotError, ProviderWebCapabilities, Result, StopReason, ToolEffects, ToolOutput,
    ToolSpec, Usage,
};
use carnot_tools::{BoxFuture as ToolBoxFuture, Tool, ToolProgressSink, ToolWrapper};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Configuration for cassette recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordConfig {
    /// Redact common API keys, tokens, and PEM keys before writing to the portable cassette (default `true`).
    pub redact_secrets: bool,
    /// Optional human-readable workspace label (defaults to workspace directory basename).
    pub workspace_label: Option<String>,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            redact_secrets: true,
            workspace_label: None,
        }
    }
}

#[derive(Debug)]
struct RecorderWriter {
    file: File,
    written_blobs: HashSet<String>,
    header_written: bool,
    tool_seq: u64,
}

impl RecorderWriter {
    fn write_entry(&mut self, entry: &CassetteEntry) -> Result<()> {
        let line = serde_json::to_string(entry)?;
        writeln!(self.file, "{line}")?;
        carnot_core::fast_fsync(&self.file)?;
        Ok(())
    }

    fn ensure_blob(&mut self, bytes: &[u8], cas_rel_path: Option<String>) -> Result<String> {
        let hash = blake3::hash(bytes).to_hex().to_string();
        if self.written_blobs.contains(&hash) {
            return Ok(hash);
        }
        let (encoding, data) = match std::str::from_utf8(bytes) {
            Ok(s) => (BlobEncoding::Utf8, s.to_string()),
            Err(_) => (
                BlobEncoding::Base64,
                base64::engine::general_purpose::STANDARD.encode(bytes),
            ),
        };
        let entry = CassetteEntry::Blob {
            hash: hash.clone(),
            encoding,
            bytes: bytes.len(),
            data,
            cas_rel_path,
        };
        self.write_entry(&entry)?;
        self.written_blobs.insert(hash.clone());
        Ok(hash)
    }

    fn ensure_header(
        &mut self,
        provider: &str,
        request: &ProviderRequest,
        config: &RecordConfig,
    ) -> Result<()> {
        if self.header_written {
            return Ok(());
        }
        let sys_text = redact_str(&request.static_system_prompt, config.redact_secrets);
        let sys_blob = self.ensure_blob(sys_text.as_bytes(), None)?;
        let tools_json = serde_json::to_vec(&request.tools)?;
        let tools_blob = self.ensure_blob(&tools_json, None)?;
        let header = CassetteHeader {
            version: CASSETTE_VERSION,
            cassette_id: uuid::Uuid::now_v7().to_string(),
            created_unix_ms: now_unix_ms(),
            provider: provider.to_string(),
            model: request.model.clone(),
            static_system_prompt_blob: sys_blob,
            tools_blob,
            prefix_hash: request.prefix_hash.clone(),
            redacted: config.redact_secrets,
            workspace_label: config.workspace_label.clone(),
        };
        self.write_entry(&CassetteEntry::Header(header))?;
        self.header_written = true;
        Ok(())
    }
}

/// Shared append-only cassette writer coordinating LLM turns and tool executions.
#[derive(Debug)]
pub struct CassetteRecorder {
    path: PathBuf,
    cas: Option<Arc<CasStore>>,
    config: RecordConfig,
    current_turn: AtomicU64,
    writer: Mutex<RecorderWriter>,
}

impl CassetteRecorder {
    /// Creates (or truncates) a portable `.cassette.jsonl` file ready for recording.
    pub fn create(
        path: PathBuf,
        cas: Option<Arc<CasStore>>,
        config: RecordConfig,
    ) -> Result<Arc<Self>> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Arc::new(Self {
            path,
            cas,
            config,
            current_turn: AtomicU64::new(0),
            writer: Mutex::new(RecorderWriter {
                file,
                written_blobs: HashSet::new(),
                header_written: false,
                tool_seq: 0,
            }),
        }))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Wraps a `Provider` to record every streamed LLM exchange into this cassette.
    pub fn wrap_provider(self: &Arc<Self>, inner: Arc<dyn Provider>) -> Arc<dyn Provider> {
        Arc::new(RecordingProvider {
            inner,
            recorder: Arc::clone(self),
        })
    }

    /// Creates a [`ToolWrapper`] decorating all tools in a `ToolRegistry` to record tool calls.
    pub fn tool_wrapper(self: &Arc<Self>) -> Arc<dyn ToolWrapper> {
        Arc::new(RecordingToolWrapper {
            recorder: Arc::clone(self),
        })
    }

    fn next_turn(&self) -> u64 {
        self.current_turn.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn active_turn(&self) -> u64 {
        self.current_turn.load(Ordering::Acquire)
    }

    fn prepare_turn(
        &self,
        provider_name: &str,
        request: &ProviderRequest,
    ) -> Result<(String, String)> {
        let msgs: Vec<carnot_core::Message> = request
            .messages
            .iter()
            .map(|m| redact_message(m, self.config.redact_secrets))
            .collect();
        let msgs_bytes = serde_json::to_vec(&msgs)?;

        let mut guard = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ensure_header(provider_name, request, &self.config)?;
        let messages_blob = guard.ensure_blob(&msgs_bytes, None)?;
        let req_digest = request_digest(&request.model, &request.prefix_hash, &messages_blob);
        Ok((messages_blob, req_digest))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "explicit fields for persisting a single LLM exchange entry"
    )]
    fn record_llm_exchange(
        &self,
        turn: u64,
        provider: &str,
        model: &str,
        prefix_hash: &str,
        request_digest: String,
        messages_blob: String,
        response: Option<&carnot_core::Message>,
        usage: Usage,
        stop_reason: StopReason,
        rate_limits: Vec<carnot_core::RateLimitWindow>,
        error: Option<RecordedProviderError>,
        duration_ms: u64,
    ) -> Result<()> {
        let mut guard = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let response_blob = if let Some(msg) = response {
            let clean = redact_message(msg, self.config.redact_secrets);
            let bytes = serde_json::to_vec(&clean)?;
            Some(guard.ensure_blob(&bytes, None)?)
        } else {
            None
        };
        let entry = CassetteEntry::LlmTurn(RecordedLlmTurn {
            turn,
            timestamp_unix_ms: now_unix_ms(),
            provider: provider.to_string(),
            model: model.to_string(),
            prefix_hash: prefix_hash.to_string(),
            request_digest,
            messages_blob,
            response_blob,
            usage,
            stop_reason,
            rate_limits,
            error,
            duration_ms,
        });
        guard.write_entry(&entry)
    }

    fn record_tool_call(
        &self,
        turn: u64,
        call_id: &str,
        tool: &str,
        input: &serde_json::Value,
        output: &ToolOutput,
        duration_ms: u64,
    ) -> Result<()> {
        let clean_input = redact_json_value(input, self.config.redact_secrets);
        let input_digest = canonical_input_digest(&clean_input);
        let clean_output = redact_tool_output(output, self.config.redact_secrets);
        let output_bytes = serde_json::to_vec(&clean_output)?;
        let cas_refs = extract_cas_handles(&clean_output);

        let mut guard = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut linked_cas_hashes = Vec::new();
        if let Some(ref cas) = self.cas {
            for (hash, rel_path) in cas_refs {
                if let Ok(raw_bytes) = cas.get_bytes_verified(&hash) {
                    let stored_bytes = if self.config.redact_secrets {
                        match std::str::from_utf8(&raw_bytes) {
                            Ok(s) => redact_str(s, true).into_bytes(),
                            Err(_) => raw_bytes,
                        }
                    } else {
                        raw_bytes
                    };
                    let stored_hash = guard.ensure_blob(&stored_bytes, Some(rel_path))?;
                    linked_cas_hashes.push(stored_hash);
                }
            }
        }

        let output_blob = guard.ensure_blob(&output_bytes, None)?;
        guard.tool_seq += 1;
        let seq = guard.tool_seq;
        let entry = CassetteEntry::ToolCall(RecordedToolCall {
            seq,
            turn,
            timestamp_unix_ms: now_unix_ms(),
            call_id: call_id.to_string(),
            tool: tool.to_string(),
            input: clean_input,
            input_digest,
            output_blob,
            is_error: clean_output.is_error,
            duration_ms,
            cas_hashes: linked_cas_hashes,
        });
        guard.write_entry(&entry)
    }
}

/// Transparent `Provider` wrapper recording every streamed LLM exchange into a [`CassetteRecorder`].
#[derive(Debug)]
pub struct RecordingProvider {
    inner: Arc<dyn Provider>,
    recorder: Arc<CassetteRecorder>,
}

impl Provider for RecordingProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn supports_native_tool_search(&self) -> bool {
        self.inner.supports_native_tool_search()
    }

    fn clear_sticky_turn(&self, turn_id: &str) {
        self.inner.clear_sticky_turn(turn_id);
    }

    fn web_capabilities(&self, model: &str) -> ProviderWebCapabilities {
        self.inner.web_capabilities(model)
    }

    fn effort_preserves_cache(&self, model: &str) -> bool {
        self.inner.effort_preserves_cache(model)
    }

    fn max_output_affects_cache(&self, model: &str) -> bool {
        self.inner.max_output_affects_cache(model)
    }

    fn thinking_binds_prefix(&self, model: &str) -> bool {
        self.inner.thinking_binds_prefix(model)
    }

    fn uses_explicit_cache_breakpoints(&self, model: &str) -> bool {
        self.inner.uses_explicit_cache_breakpoints(model)
    }

    fn rolling_cache_ttl_ms(&self, model: &str, ttl: CacheTtl) -> u64 {
        self.inner.rolling_cache_ttl_ms(model, ttl)
    }

    fn rolling_cache_ttl_ms_for_session(
        &self,
        session_id: &str,
        model: &str,
        ttl: CacheTtl,
    ) -> u64 {
        self.inner
            .rolling_cache_ttl_ms_for_session(session_id, model, ttl)
    }

    fn can_keep_warm(&self, request: &ProviderRequest) -> bool {
        self.inner.can_keep_warm(request)
    }

    /// Sequential turn numbering in cassette recordings cannot interleave speculative background
    /// streams with the active turn loop.
    fn supports_concurrent_prefetch(&self) -> bool {
        false
    }

    /// Forwarded unrecorded: a refresh carries no reply and is not a turn to replay.
    fn keep_warm(
        &self,
        request: &ProviderRequest,
        cancel: CancellationToken,
    ) -> AiBoxFuture<'_, Result<Option<Usage>>> {
        self.inner.keep_warm(request, cancel)
    }

    fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> AiBoxFuture<'_, Result<mpsc::Receiver<StreamEvent>>> {
        Box::pin(async move {
            let turn = self.recorder.next_turn();
            let provider_name = self.inner.name().to_string();
            let model = request.model.clone();
            let prefix_hash = request.prefix_hash.clone();
            let (messages_blob, req_digest) =
                self.recorder.prepare_turn(&provider_name, &request)?;
            let t0 = Instant::now();

            let mut inner_rx = match self.inner.stream(request, cancel).await {
                Ok(rx) => rx,
                Err(err) => {
                    let rec_err = match &err {
                        CarnotError::ContextOverflow(m) => RecordedProviderError {
                            message: redact_str(m, self.recorder.config.redact_secrets),
                            retryable: false,
                            context_overflow: true,
                        },
                        CarnotError::Provider {
                            message, retryable, ..
                        } => RecordedProviderError {
                            message: redact_str(message, self.recorder.config.redact_secrets),
                            retryable: *retryable,
                            context_overflow: false,
                        },
                        other => RecordedProviderError {
                            message: redact_str(
                                &other.to_string(),
                                self.recorder.config.redact_secrets,
                            ),
                            retryable: false,
                            context_overflow: false,
                        },
                    };
                    let _ = self.recorder.record_llm_exchange(
                        turn,
                        &provider_name,
                        &model,
                        &prefix_hash,
                        req_digest,
                        messages_blob,
                        None,
                        Usage::default(),
                        StopReason::Error,
                        Vec::new(),
                        Some(rec_err),
                        t0.elapsed().as_millis() as u64,
                    );
                    return Err(err);
                }
            };

            let (tx, rx) = mpsc::channel(64);
            let recorder = Arc::clone(&self.recorder);
            tokio::spawn(async move {
                let mut recorded_terminal = false;

                while let Some(ev) = inner_rx.recv().await {
                    // Persist terminal exchange BEFORE forwarding Done/Error downstream so callers
                    // reading the cassette immediately after `Agent::prompt()` never race the writer.
                    if !recorded_terminal {
                        match &ev {
                            StreamEvent::Done {
                                message,
                                usage,
                                stop_reason,
                                rate_limits,
                            } => {
                                let _ = recorder.record_llm_exchange(
                                    turn,
                                    &provider_name,
                                    &model,
                                    &prefix_hash,
                                    req_digest.clone(),
                                    messages_blob.clone(),
                                    Some(message),
                                    usage.clone(),
                                    *stop_reason,
                                    rate_limits.clone(),
                                    None,
                                    t0.elapsed().as_millis() as u64,
                                );
                                recorded_terminal = true;
                            }
                            StreamEvent::Error { message, retryable } => {
                                let err = RecordedProviderError {
                                    message: redact_str(message, recorder.config.redact_secrets),
                                    retryable: *retryable,
                                    context_overflow: false,
                                };
                                let _ = recorder.record_llm_exchange(
                                    turn,
                                    &provider_name,
                                    &model,
                                    &prefix_hash,
                                    req_digest.clone(),
                                    messages_blob.clone(),
                                    None,
                                    Usage::default(),
                                    StopReason::Error,
                                    Vec::new(),
                                    Some(err),
                                    t0.elapsed().as_millis() as u64,
                                );
                                recorded_terminal = true;
                            }
                            StreamEvent::ContextOverflow(msg) => {
                                let err = RecordedProviderError {
                                    message: redact_str(msg, recorder.config.redact_secrets),
                                    retryable: false,
                                    context_overflow: true,
                                };
                                let _ = recorder.record_llm_exchange(
                                    turn,
                                    &provider_name,
                                    &model,
                                    &prefix_hash,
                                    req_digest.clone(),
                                    messages_blob.clone(),
                                    None,
                                    Usage::default(),
                                    StopReason::ContextWindowExceeded,
                                    Vec::new(),
                                    Some(err),
                                    t0.elapsed().as_millis() as u64,
                                );
                                recorded_terminal = true;
                            }
                            _ => {}
                        }
                    }
                    if tx.send(ev).await.is_err() {
                        break;
                    }
                }
            });

            Ok(rx)
        })
    }
}

/// [`ToolWrapper`] recording every tool execution into a [`CassetteRecorder`].
#[derive(Debug)]
pub struct RecordingToolWrapper {
    recorder: Arc<CassetteRecorder>,
}

impl ToolWrapper for RecordingToolWrapper {
    fn wrap(&self, tool: Arc<dyn Tool>) -> Arc<dyn Tool> {
        // `CallDeferredTool` delegates directly to already-wrapped deferred tools; skip wrapping
        // the dispatcher itself so each deferred tool call is recorded exactly once.
        if tool.spec().name == "CallDeferredTool" {
            return tool;
        }
        Arc::new(RecordingTool {
            inner: tool,
            recorder: Arc::clone(&self.recorder),
        })
    }
}

#[derive(Debug)]
struct RecordingTool {
    inner: Arc<dyn Tool>,
    recorder: Arc<CassetteRecorder>,
}

impl Tool for RecordingTool {
    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    fn effects(&self, input: &serde_json::Value) -> ToolEffects {
        self.inner.effects(input)
    }

    fn execute(
        &self,
        input: serde_json::Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'_, Result<ToolOutput>> {
        self.execute_with_progress("", input, cancel, None)
    }

    fn execute_with_id<'a>(
        &'a self,
        call_id: &'a str,
        input: serde_json::Value,
        cancel: CancellationToken,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        self.execute_with_progress(call_id, input, cancel, None)
    }

    fn execute_with_progress<'a>(
        &'a self,
        call_id: &'a str,
        input: serde_json::Value,
        cancel: CancellationToken,
        progress: Option<ToolProgressSink>,
    ) -> ToolBoxFuture<'a, Result<ToolOutput>> {
        let tool_name = self.inner.spec().name;
        let recorder = Arc::clone(&self.recorder);
        let input_snapshot = input.clone();
        let cid = call_id.to_string();
        Box::pin(async move {
            let turn = recorder.active_turn();
            let t0 = Instant::now();
            let res = self
                .inner
                .execute_with_progress(&cid, input, cancel, progress)
                .await;
            let dur_ms = t0.elapsed().as_millis() as u64;
            match res {
                Ok(out) => {
                    let _ = recorder.record_tool_call(
                        turn,
                        &cid,
                        &tool_name,
                        &input_snapshot,
                        &out,
                        dur_ms,
                    );
                    Ok(out)
                }
                Err(e) => {
                    let err_out = ToolOutput::err_text(e.to_string());
                    let _ = recorder.record_tool_call(
                        turn,
                        &cid,
                        &tool_name,
                        &input_snapshot,
                        &err_out,
                        dur_ms,
                    );
                    Err(e)
                }
            }
        })
    }
}
