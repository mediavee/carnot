//! Tool gating, eager-launch cleanup, conflict-free parallel wave execution,
//! post-tool hooks, segment-fact tracking, and autonomous verification gates.

use crate::Agent;
use crate::compact_tool::{CompactArgs, compact_call_input};
use crate::compaction::{ModelCompaction, USER_STEER_TAG, execute_model_compaction, pin_followup};
use crate::context::clip_utf8_preview;
use crate::scheduler::{ActiveEager, EagerLaunch, ScheduledCall, partition_conflict_free_waves};
use crate::segment::SegmentTracker;
use carnot_core::{
    AgentEvent, CarnotConfig, CarnotError, ContentBlock, Message, Result, Role, StopReason,
    ToolEffects, ToolOutput, ToolResultBlock,
};
use carnot_ext::{ToolBatchItem, ToolGateDecision};
use std::collections::HashMap;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

impl Agent {
    async fn run_before_gates(
        &self,
        call_id: &str,
        tool_name: &str,
        raw_input: &serde_json::Value,
    ) -> Result<(serde_json::Value, Option<String>)> {
        let mut effective_input = raw_input.clone();
        for m in &self.modules {
            match m
                .before_tool_call_with_id(call_id, tool_name, &effective_input)
                .await?
            {
                ToolGateDecision::Allow => {}
                ToolGateDecision::RewriteInput(new_in) => effective_input = new_in,
                ToolGateDecision::Deny { reason } => {
                    return Ok((effective_input, Some(reason)));
                }
            }
        }
        let broker = self.permission_broker.lock().await.clone();
        if let Some(b) = broker {
            match b
                .request_permission(call_id, tool_name, &effective_input)
                .await?
            {
                ToolGateDecision::Allow => {}
                ToolGateDecision::RewriteInput(new_in) => effective_input = new_in,
                ToolGateDecision::Deny { reason } => {
                    return Ok((effective_input, Some(reason)));
                }
            }
        }
        Ok((effective_input, None))
    }

    /// Unified tool gate used identically by BOTH eager mid-stream launches and Stage 1 execution.
    /// For `CallDeferredTool`, unwraps and gates ONLY the real inner target tool so policies,
    /// hooks, and host-RPC gates keyed on tool names can never be bypassed or double-gated.
    pub(crate) async fn gate_tool_call(
        &self,
        call_id: &str,
        tool_name: &str,
        raw_input: &serde_json::Value,
    ) -> (serde_json::Value, Option<String>) {
        if tool_name == "CallDeferredTool" {
            let mut wrapper_input = raw_input.clone();
            if let Some(inner_name) = wrapper_input
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_string)
            {
                let inner_args = wrapper_input
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                match self
                    .run_before_gates(call_id, &inner_name, &inner_args)
                    .await
                {
                    Ok((rewritten, inner_denied)) => {
                        if inner_denied.is_none()
                            && let Some(obj) = wrapper_input.as_object_mut()
                        {
                            obj.insert("arguments".into(), rewritten);
                        }
                        (wrapper_input, inner_denied)
                    }
                    Err(e) => (wrapper_input, Some(format!("inner gate error: {e}"))),
                }
            } else {
                (
                    wrapper_input,
                    Some("CallDeferredTool missing target tool `name`".into()),
                )
            }
        } else {
            match self.run_before_gates(call_id, tool_name, raw_input).await {
                Ok(pair) => pair,
                Err(e) => (raw_input.clone(), Some(format!("gate error: {e}"))),
            }
        }
    }

    pub(crate) fn discard_eager_launches(&self, eager_launches: HashMap<String, EagerLaunch>) {
        // Abort speculative tasks AND invalidate their ReadTracker entries so next Read never returns
        // a false "unchanged" stub for outputs the model never saw.
        for (_, launch) in eager_launches {
            if let Some(jh) = launch.handle {
                jh.abort();
            }
            for p in &launch.effects.reads {
                self.tools.invalidate_read_path(p);
            }
        }
    }

    pub(crate) async fn execute_turn_tool_calls(
        &self,
        turn_num: u64,
        tool_calls: Vec<(String, String, serde_json::Value, Option<String>)>,
        mut eager_launches: HashMap<String, EagerLaunch>,
        cancel: &CancellationToken,
    ) -> Result<()> {
        // A long wave (builds, test suites, worker waits) sends no request: keep the cache warm.
        let keep_warm = self.spawn_keep_warm_guard().await;
        let mut outputs: Vec<Option<(serde_json::Value, ToolOutput, u64)>> =
            vec![None; tool_calls.len()];
        let mut pending_calls: Vec<ScheduledCall> = Vec::new();
        let mut active_eager: Vec<ActiveEager> = Vec::new();

        // Stage 1: Gate non-eager calls, reject malformed JSON, classify into eager vs wave queue.
        for (idx, (call_id, tool_name, raw_input, invalid_json)) in tool_calls.iter().enumerate() {
            if let Some(bad_json) = invalid_json {
                if let Some(launch) = eager_launches.remove(call_id)
                    && let Some(jh) = launch.handle
                {
                    jh.abort();
                }
                outputs[idx] = Some((
                    raw_input.clone(),
                    ToolOutput::err_text(format!(
                        "Malformed JSON arguments for `{tool_name}`: {bad_json}. Please retry with valid JSON."
                    )),
                    0,
                ));
                continue;
            }

            if let Some(launch) = eager_launches.remove(call_id) {
                if let Some(reason) = launch.denied {
                    if let Some(jh) = launch.handle {
                        jh.abort();
                    }
                    outputs[idx] = Some((
                        launch.effective_input,
                        ToolOutput::err_text(format!("Denied: {reason}")),
                        0,
                    ));
                } else if let Some(jh) = launch.handle {
                    active_eager.push(ActiveEager {
                        orig_idx: idx,
                        effects: launch.effects,
                        effective_input: launch.effective_input,
                        handle: jh,
                    });
                } else {
                    pending_calls.push(ScheduledCall {
                        orig_idx: idx,
                        call_id: call_id.clone(),
                        tool_name: tool_name.clone(),
                        effective_input: launch.effective_input,
                        effects: launch.effects,
                    });
                }
                continue;
            }

            // Gate the real tool directly via unified `gate_tool_call`.
            let (effective_input, denied) =
                self.gate_tool_call(call_id, tool_name, raw_input).await;
            if let Some(reason) = denied {
                outputs[idx] = Some((
                    effective_input,
                    ToolOutput::err_text(format!("Denied: {reason}")),
                    0,
                ));
                continue;
            }
            let effects = self
                .tools
                .get(tool_name)
                .map_or_else(ToolEffects::serial, |t| t.effects(&effective_input));
            pending_calls.push(ScheduledCall {
                orig_idx: idx,
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                effective_input,
                effects,
            });
        }

        // Abort any stray eager handles not present in final assistant message & invalidate tracker.
        self.discard_eager_launches(eager_launches);

        // Stage 2: Partition pending calls into conflict-free parallel waves.
        let waves = partition_conflict_free_waves(pending_calls);

        // Execute each wave concurrently (awaiting any conflicting eager reads first!)
        for wave in waves {
            // Drain any still-running eager tasks whose effects conflict with this wave
            let mut remaining_eager = Vec::with_capacity(active_eager.len());
            for ae in active_eager {
                if wave.iter().any(|c| c.effects.conflicts_with(&ae.effects)) {
                    let (out, dur) = ae.handle.await.unwrap_or_else(|e| {
                        (ToolOutput::err_text(format!("eager task panicked: {e}")), 0)
                    });
                    outputs[ae.orig_idx] = Some((ae.effective_input, out, dur));
                } else {
                    remaining_eager.push(ae);
                }
            }
            active_eager = remaining_eager;

            let write_count = wave.iter().filter(|c| !c.effects.writes.is_empty()).count();
            if write_count >= 2 {
                self.metrics.lock().await.parallel_edits_executed += write_count as u64;
            }

            let mut wave_handles = Vec::with_capacity(wave.len());
            for call in wave {
                self.events.push(AgentEvent::ToolStart {
                    call_id: call.call_id.clone(),
                    tool: call.tool_name.clone(),
                    eager: false,
                    input: call.effective_input.clone(),
                });
                let tool_opt = self.tools.get(&call.tool_name);
                let c = cancel.clone();
                let cid = call.call_id.clone();
                let inp = call.effective_input.clone();
                let tname = call.tool_name.clone();
                let (progress, progress_closed) = self.make_progress_sink(call.call_id.clone());
                let jh = tokio::spawn(async move {
                    let t0 = Instant::now();
                    let out = match tool_opt {
                        Some(t) => t
                            .execute_with_progress(&cid, inp, c, Some(progress))
                            .await
                            .unwrap_or_else(|e| ToolOutput::err_text(e.to_string())),
                        None => ToolOutput::err_text(format!("Unknown tool: {tname}")),
                    };
                    (out, t0.elapsed().as_millis() as u64)
                });
                wave_handles.push((call.orig_idx, call.effective_input, jh, progress_closed));
            }

            for (idx, eff_inp, mut jh, progress_closed) in wave_handles {
                let (out, dur) = tokio::select! {
                    biased;
                    () = cancel.cancelled() => {
                        progress_closed.store(true, std::sync::atomic::Ordering::Release);
                        jh.abort();
                        (ToolOutput::err_text("Cancelled"), 0)
                    }
                    res = &mut jh => {
                        progress_closed.store(true, std::sync::atomic::Ordering::Release);
                        res.unwrap_or_else(|e| {
                            (ToolOutput::err_text(format!("tool task panicked: {e}")), 0)
                        })
                    }
                };
                outputs[idx] = Some((eff_inp, out, dur));
            }
        }

        // Collect any remaining non-conflicting eager tasks
        for mut ae in active_eager {
            let (out, dur) = tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    ae.handle.abort();
                    (ToolOutput::err_text("Cancelled"), 0)
                }
                res = &mut ae.handle => res.unwrap_or_else(|e| {
                    (ToolOutput::err_text(format!("eager task panicked: {e}")), 0)
                }),
            };
            outputs[ae.orig_idx] = Some((ae.effective_input, out, dur));
        }

        drop(keep_warm);

        // Stage 3: Run `after_tool_batch` once for the wave BEFORE per-call `after_tool_result`
        // hooks so `PolicyGuard` redaction scrubs any batch-appended annotations (e.g. LSP
        // diagnostics) before outputs reach the model or session journal.
        let mut finished: Vec<(String, String, serde_json::Value, ToolOutput, u64)> =
            Vec::with_capacity(tool_calls.len());
        for (idx, (call_id, tool_name, _, _)) in tool_calls.into_iter().enumerate() {
            let (effective_input, out, dur_ms) = outputs[idx].take().unwrap_or_else(|| {
                (
                    serde_json::Value::Null,
                    ToolOutput::err_text("missing tool output"),
                    0,
                )
            });
            finished.push((call_id, tool_name, effective_input, out, dur_ms));
        }
        // A cancelled turn only needs its results paired, not a wait for diagnostics.
        if !cancel.is_cancelled() {
            let mut batch: Vec<ToolBatchItem<'_>> = finished
                .iter_mut()
                .map(|(_, tool_name, input, out, _)| ToolBatchItem {
                    tool_name,
                    input,
                    output: out,
                })
                .collect();
            for m in &self.modules {
                let _ = m.after_tool_batch(&mut batch).await;
            }
        }
        for (_, tool_name, effective_input, out, _) in &mut finished {
            for m in &self.modules {
                let _ = m.after_tool_result(tool_name, effective_input, out).await;
            }
        }

        let mut result_blocks = Vec::with_capacity(finished.len());
        for (call_id, tool_name, effective_input, out, dur_ms) in finished {
            {
                let mut seg = self.active_segment.lock().await;
                self.record_segment_facts(&tool_name, &effective_input, &out, &mut seg)
                    .await;
            }

            let output_preview = clip_utf8_preview(&out.text_only(), 8_192);
            self.events.push(AgentEvent::ToolEnd {
                call_id: call_id.clone(),
                tool: tool_name,
                is_error: out.is_error,
                duration_ms: dur_ms,
                output_preview,
            });

            result_blocks.push(ContentBlock::ToolResult {
                tool_use_id: call_id,
                content: out.blocks,
                is_error: out.is_error,
            });
        }

        // Append any queued mid-turn steering text AFTER `tool_result` blocks (cache & API safe)
        let steers: Vec<String> = {
            let mut q = self.pending_steers.lock().await;
            std::mem::take(&mut *q)
        };
        for st in steers {
            pin_followup(&mut *self.user_instructions.lock().await, &st);
            result_blocks.push(ContentBlock::Text {
                text: format!("{USER_STEER_TAG}\n{st}"),
            });
        }

        self.session.lock().await.push_message(Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: result_blocks,
        })?;

        // If aborted mid-tool, paired `tool_result`s are now safely persisted — exit cleanly
        // without firing `Stop` / turn-boundary hooks on an aborted turn!
        if cancel.is_cancelled() {
            self.events.push(AgentEvent::TurnEnd {
                turn: turn_num,
                stop_reason: StopReason::Aborted,
            });
            return Err(CarnotError::Cancelled);
        }
        Ok(())
    }

    /// Runs a `Compact` call that is alone in its turn. Returns `true` when the history was
    /// folded; a refused call is answered with the reason and the turn goes on as usual.
    pub(crate) async fn execute_compact_call(
        &self,
        call_id: &str,
        tool_name: &str,
        raw_input: &serde_json::Value,
        eff_cfg: &CarnotConfig,
    ) -> Result<bool> {
        let t0 = Instant::now();
        self.events.push(AgentEvent::ToolStart {
            call_id: call_id.to_string(),
            tool: tool_name.to_string(),
            eager: false,
            input: raw_input.clone(),
        });
        let tool_result = |text: &str, is_error: bool| Message {
            role: Role::User,
            provenance: carnot_core::PromptProvenance::Directive,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: call_id.to_string(),
                content: vec![ToolResultBlock::text(text)],
                is_error,
            }],
        };

        let (effective_input, denied) = self.gate_tool_call(call_id, tool_name, raw_input).await;
        let args = match denied {
            Some(reason) => Err(format!("Denied: {reason}")),
            None => CompactArgs::parse(
                compact_call_input(tool_name, &effective_input).unwrap_or(&effective_input),
            ),
        };
        let outcome = match args {
            Err(msg) => ModelCompaction::Refused(msg),
            Ok(args) => {
                let seg_snap = self.active_segment.lock().await.clone();
                execute_model_compaction(
                    &args,
                    eff_cfg,
                    &self.tools,
                    &self.modules,
                    &self.session,
                    &self.metrics,
                    &self.events,
                    &self.raw_user_goal,
                    &self.user_instructions,
                    &seg_snap,
                    |text| tool_result(text, false),
                )
                .await?
            }
        };

        let (applied, text) = match outcome {
            ModelCompaction::Refused(msg) => {
                self.session
                    .lock()
                    .await
                    .push_message(tool_result(&msg, true))?;
                (false, msg)
            }
            ModelCompaction::Applied {
                tokens_before,
                tokens_after,
                snippet_files,
            } => {
                self.note_history_rewritten().await;
                self.active_segment.lock().await.reset();
                (
                    true,
                    format!(
                        "Compacted: {tokens_before} -> {tokens_after} context tokens (no tail kept, {snippet_files} file snippet(s), no summarization call)."
                    ),
                )
            }
        };
        self.events.push(AgentEvent::ToolEnd {
            call_id: call_id.to_string(),
            tool: tool_name.to_string(),
            is_error: !applied,
            duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            output_preview: text,
        });
        Ok(applied)
    }

    pub(crate) async fn record_segment_facts(
        &self,
        tool_name: &str,
        input: &serde_json::Value,
        out: &ToolOutput,
        seg: &mut SegmentTracker,
    ) {
        let mut metrics = self.metrics.lock().await;
        seg.record_tool_outcome(tool_name, input, out, &mut metrics);
    }
}

pub(crate) enum AutonomousGateOutcome {
    Passed,
    Continue(String),
    Halt(String),
}

const MAX_GATE_GIT_DIFF_HASH_BYTES: u64 = 16 * 1024 * 1024;
const MAX_GATE_FILE_HASH_BYTES: u64 = 256 * 1024;
const MAX_GATE_WALK_FILES: usize = 1_024;

/// Opens a regular file under `base` by traversing every path component with `O_NOFOLLOW` on Unix
/// (preventing parent-directory symlink swaps from escaping `base`).
#[cfg(unix)]
fn open_regular_confined_nofollow(
    base: &std::path::Path,
    rel: &std::path::Path,
) -> Option<(std::fs::File, u64)> {
    use rustix::fs::{Mode, OFlags, openat};
    use std::path::Component;

    let mut comps = Vec::new();
    for c in rel.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(seg) => comps.push(seg),
            _ => return None,
        }
    }
    let (leaf, dirs) = comps.split_last()?;
    let mut dir_fd = openat(
        rustix::fs::CWD,
        base,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    for seg in dirs {
        dir_fd = openat(
            &dir_fd,
            *seg,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .ok()?;
    }
    let fd = openat(
        &dir_fd,
        *leaf,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let file = std::fs::File::from(fd);
    let meta = file.metadata().ok()?;
    meta.is_file().then_some((file, meta.len()))
}

#[cfg(not(unix))]
fn open_regular_confined_nofollow(
    base: &std::path::Path,
    rel: &std::path::Path,
) -> Option<(std::fs::File, u64)> {
    let canon_base = std::fs::canonicalize(base).ok()?;
    let full = base.join(rel);
    if std::fs::symlink_metadata(&full)
        .ok()?
        .file_type()
        .is_symlink()
    {
        return None;
    }
    let canon_full = std::fs::canonicalize(&full).ok()?;
    if !canon_full.starts_with(&canon_base) {
        return None;
    }
    let file = std::fs::File::open(&canon_full).ok()?;
    let meta = file.metadata().ok()?;
    meta.is_file().then_some((file, meta.len()))
}

fn stream_hash_bounded_reader(
    hasher: &mut blake3::Hasher,
    mut reader: impl std::io::Read,
    max_bytes: u64,
) {
    use std::io::Read as _;
    let mut limited = reader.by_ref().take(max_bytes);
    let mut buf = [0u8; 8_192];
    while let Ok(n) = limited.read(&mut buf) {
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
}

fn hash_git_stdout_bounded(
    root: &std::path::Path,
    args: &[&str],
    max_bytes: u64,
    hasher: &mut blake3::Hasher,
) -> bool {
    use std::process::Stdio;
    let Ok(mut child) = carnot_sandbox::host_safe_git_command(root)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(stdout) = child.stdout.take() {
        stream_hash_bounded_reader(hasher, stdout, max_bytes);
    }
    child.wait().is_ok_and(|s| s.success())
}

/// Fast bounded content fingerprint of a workspace (git HEAD + status + diff against HEAD, or
/// deterministically ordered file walk fallback) used to skip intermediate redundant gate runs.
async fn workspace_state_digest(workspace_root: &std::path::Path) -> Option<[u8; 32]> {
    let root = workspace_root.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut h = blake3::Hasher::new();
        let top_out = carnot_sandbox::host_safe_git_command(&root)
            .args(["rev-parse", "--show-toplevel"])
            .output();
        let status_out = carnot_sandbox::host_safe_git_command(&root)
            .args(["status", "--porcelain=v1", "-z", "-uall", "--no-renames"])
            .output();
        if let (Ok(top), Ok(st)) = (top_out, status_out)
            && top.status.success()
            && st.status.success()
        {
            let repo_root = std::path::PathBuf::from(String::from_utf8_lossy(&top.stdout).trim());
            h.update(b"git-head\0");
            let _ = hash_git_stdout_bounded(&root, &["rev-parse", "HEAD"], 256, &mut h);
            h.update(b"\0git-status\0");
            h.update(&st.stdout);
            h.update(b"\0git-diff\0");
            let _ = hash_git_stdout_bounded(
                &root,
                &["diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD"],
                MAX_GATE_GIT_DIFF_HASH_BYTES,
                &mut h,
            );
            // Hash untracked files relative to the git repository root (never following symlinks).
            for entry in st.stdout.split(|&b| b == 0) {
                if let Some(rel_bytes) = entry.strip_prefix(b"?? ") {
                    let rel = String::from_utf8_lossy(rel_bytes);
                    if let Some((file, len)) = open_regular_confined_nofollow(
                        &repo_root,
                        std::path::Path::new(rel.as_ref()),
                    ) {
                        h.update(b"\0untracked\0");
                        h.update(rel_bytes);
                        h.update(&len.to_le_bytes());
                        stream_hash_bounded_reader(&mut h, file, MAX_GATE_FILE_HASH_BYTES);
                    }
                }
            }
            return Some(*h.finalize().as_bytes());
        }
        // Non-git fallback: deterministic depth-first sorted walk with bounded streaming reads.
        let mut hashed = 0usize;
        let mut stack = vec![root.clone()];
        h.update(b"walk\0");
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(std::fs::DirEntry::file_name);
            let mut subdirs = Vec::new();
            for entry in entries {
                let name = entry.file_name();
                let name_s = name.to_string_lossy();
                if matches!(
                    name_s.as_ref(),
                    ".git" | ".carnot" | "target" | "node_modules" | ".venv" | "__pycache__"
                ) {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = std::fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.is_dir() {
                    subdirs.push(path);
                } else if meta.is_file()
                    && let Ok(rel) = path.strip_prefix(&root)
                    && let Some((file, len)) = open_regular_confined_nofollow(&root, rel)
                {
                    h.update(rel.to_string_lossy().as_bytes());
                    h.update(&len.to_le_bytes());
                    stream_hash_bounded_reader(&mut h, file, MAX_GATE_FILE_HASH_BYTES);
                    hashed += 1;
                    if hashed >= MAX_GATE_WALK_FILES {
                        return Some(*h.finalize().as_bytes());
                    }
                }
            }
            for sub in subdirs.into_iter().rev() {
                stack.push(sub);
            }
        }
        Some(*h.finalize().as_bytes())
    })
    .await
    .ok()
    .flatten()
}

impl Agent {
    pub(crate) async fn run_autonomous_gates(
        &self,
        cancel: &CancellationToken,
        last_failed_state: &mut Option<([u8; 32], String, u32)>,
    ) -> Result<AutonomousGateOutcome> {
        const MAX_UNCHANGED_GATE_RETRIES: u32 = 2;
        let Some(bash) = self.tools.get("Bash") else {
            return Ok(AutonomousGateOutcome::Passed);
        };
        let digest = workspace_state_digest(&self.config.workspace_root).await;
        // Skip intermediate redundant re-runs when workspace is unchanged, but always perform a
        // real final gate run before halting for stagnation so external fixes are never missed.
        let mut confirming_stagnation = false;
        if let (Some(cur), Some((prev_hash, prev_gate, streak))) =
            (digest, last_failed_state.as_mut())
            && cur == *prev_hash
        {
            if *streak < MAX_UNCHANGED_GATE_RETRIES {
                *streak = streak.saturating_add(1);
                return Ok(AutonomousGateOutcome::Continue(format!(
                    "<harness_notice kind=\"autonomous-gate\" status=\"skipped\">Gate `{prev_gate}` not rerun: workspace unchanged since previous failed check. Make concrete edits before concluding.</harness_notice>"
                )));
            }
            confirming_stagnation = true;
        }

        for gate in &self.config.autonomous_gates {
            let out = bash
                .execute(serde_json::json!({"command": gate}), cancel.clone())
                .await?;
            if out.is_error {
                if confirming_stagnation {
                    let count = last_failed_state
                        .as_ref()
                        .map_or(MAX_UNCHANGED_GATE_RETRIES + 1, |(_, _, s)| {
                            s.saturating_add(1)
                        });
                    return Ok(AutonomousGateOutcome::Halt(format!(
                        "autonomous gate `{gate}` stagnated (workspace unchanged across {count} consecutive attempts)"
                    )));
                }
                if let Some(cur) = digest {
                    *last_failed_state = Some((cur, gate.clone(), 1));
                }
                let msg = format!(
                    "[autonomous-gate failed: `{gate}`]\n{}\nFix the failure before concluding.",
                    out.text_only()
                );
                return Ok(AutonomousGateOutcome::Continue(msg));
            }
        }
        *last_failed_state = None;
        Ok(AutonomousGateOutcome::Passed)
    }
}
