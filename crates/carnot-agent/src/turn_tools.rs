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

/// Fast bounded content fingerprint of a workspace (git status + diff against HEAD, or sorted
/// file walk fallback) used to avoid re-running failed autonomous gates over an unchanged tree.
async fn workspace_state_digest(workspace_root: &std::path::Path) -> Option<[u8; 32]> {
    let root = workspace_root.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut h = blake3::Hasher::new();
        let status_out = carnot_sandbox::host_safe_git_command(&root)
            .args(["status", "--porcelain=v1", "-z", "-uall", "--no-renames"])
            .output();
        if let Ok(st) = status_out
            && st.status.success()
        {
            h.update(b"git-status\0");
            h.update(&st.stdout);
            if let Ok(diff) = carnot_sandbox::host_safe_git_command(&root)
                .args(["diff", "--no-ext-diff", "--binary", "HEAD"])
                .output()
                && diff.status.success()
            {
                h.update(b"\0git-diff\0");
                h.update(&diff.stdout);
            }
            // Also hash untracked file metadata so editing an untracked file flips the digest.
            for entry in st.stdout.split(|&b| b == 0) {
                if let Some(rel_bytes) = entry.strip_prefix(b"?? ") {
                    let rel = String::from_utf8_lossy(rel_bytes);
                    let path = root.join(rel.as_ref());
                    if let Ok(meta) = std::fs::symlink_metadata(&path)
                        && meta.is_file()
                    {
                        h.update(b"\0untracked\0");
                        h.update(rel_bytes);
                        h.update(&meta.len().to_le_bytes());
                        if let Ok(bytes) = std::fs::read(&path) {
                            h.update(&bytes[..bytes.len().min(512 * 1024)]);
                        }
                    }
                }
            }
            return Some(*h.finalize().as_bytes());
        }
        // Non-git fallback: bounded sorted walk hashing relative path, length, and bounded bytes.
        let mut paths = Vec::new();
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in rd.flatten() {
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
                    stack.push(path);
                } else if meta.is_file() {
                    paths.push((path, meta.len()));
                    if paths.len() >= 1_024 {
                        break;
                    }
                }
            }
            if paths.len() >= 1_024 {
                break;
            }
        }
        paths.sort_by(|a, b| a.0.cmp(&b.0));
        h.update(b"walk\0");
        for (path, len) in paths {
            let rel = path.strip_prefix(&root).unwrap_or(&path);
            h.update(rel.to_string_lossy().as_bytes());
            h.update(&len.to_le_bytes());
            if let Ok(bytes) = std::fs::read(&path) {
                h.update(&bytes[..bytes.len().min(256 * 1024)]);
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
        if let (Some(cur), Some((prev_hash, prev_gate, streak))) =
            (digest, last_failed_state.as_mut())
            && cur == *prev_hash
        {
            *streak = streak.saturating_add(1);
            if *streak > MAX_UNCHANGED_GATE_RETRIES {
                return Ok(AutonomousGateOutcome::Halt(format!(
                    "autonomous gate `{prev_gate}` stagnated (workspace unchanged across {} consecutive attempts)",
                    *streak
                )));
            }
            return Ok(AutonomousGateOutcome::Continue(format!(
                "<harness_notice kind=\"autonomous-gate\" status=\"skipped\">Gate `{prev_gate}` not rerun: workspace unchanged since previous failed check. Make concrete edits before concluding.</harness_notice>"
            )));
        }

        for gate in &self.config.autonomous_gates {
            let out = bash
                .execute(serde_json::json!({"command": gate}), cancel.clone())
                .await?;
            if out.is_error {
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
