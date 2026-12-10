//! Per-segment working-memory tracker for state-preserving compaction and live telemetry, and
//! the run-long facts behind the one-line `[carnot:...]` sensor notes.

use crate::compaction::neutralize_harness_markers;
use carnot_core::{SessionMetrics, ToolOutput};
use serde_json::Value;
use std::collections::HashMap;

const METER_THRESHOLDS: [u8; 3] = [50, 80, 95];
const EXPLORE_THRESHOLDS: [u32; 3] = [12, 24, 48];
const STALL_MIN_RUNS: u32 = 3;
const STALL_MIN_EDITS: u32 = 5;
const MAX_TRACKED_FILES: usize = 256;
const MAX_HASHES_PER_FILE: usize = 16;
const MAX_TRACKED_COMMANDS: usize = 32;

/// One failing command followed across runs until it passes or fails differently.
#[derive(Debug, Clone)]
struct FailingCheck {
    command: String,
    failure: [u8; 32],
    runs: u32,
    edits: u32,
    reported: bool,
}

/// Live figures a meter note reports, each against its limit when there is one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MeterReading {
    pub(crate) turn: u64,
    pub(crate) max_turns: u64,
    pub(crate) context_tokens: u64,
    pub(crate) context_window: u64,
    pub(crate) cost_usd: f64,
    pub(crate) max_cost_usd: Option<f64>,
}

/// Facts kept for the whole run (segment resets leave them alone) and the notes they produced.
#[derive(Debug, Clone, Default)]
pub(crate) struct SensorState {
    enabled: bool,
    /// Contents each file held, oldest first, with the turn that showed them.
    file_hashes: HashMap<String, Vec<(String, u64)>>,
    failing: Vec<FailingCheck>,
    read_only_turns: u32,
    explore_reported: usize,
    /// Highest threshold index already reported for turns, context and cost (1-based).
    meter_levels: [usize; 3],
    meter_due_on_resume: bool,
    /// Per-prompt facts behind the single `[carnot:state]` check.
    prompt_edited: Vec<String>,
    last_bash: Option<(String, i64)>,
    edits_after_last_bash: u32,
    state_note_sent: bool,
    pending: Vec<String>,
}

fn clip_for_note(text: &str, max_chars: usize) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let flat = neutralize_harness_markers(flat.trim()).replace(['"', ']'], "'");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let head: String = flat.chars().take(max_chars).collect();
        format!("{head}…")
    }
}

fn fmt_k(tokens: u64) -> String {
    if tokens < 1_000 {
        tokens.to_string()
    } else {
        format!("{}k", (tokens + 500) / 1_000)
    }
}

fn percent(value: f64, limit: f64) -> u8 {
    if limit <= 0.0 || !value.is_finite() {
        return 0;
    }
    (value / limit * 100.0).clamp(0.0, 255.0) as u8
}

/// Stable identity of one failing run: its normalized diagnostics, or its normalized head
/// lines when the output carries no recognizable diagnostic.
fn failure_fingerprint(output: &str, exit_code: i64) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&exit_code.to_le_bytes());
    let sigs = carnot_cas::failure_signatures(output);
    if sigs.is_empty() {
        for line in output
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("[carnot:") && !l.starts_with("[exit="))
            .take(8)
        {
            hasher.update(carnot_cas::normalize_volatile_tokens(line).as_bytes());
            hasher.update(b"\n");
        }
    } else {
        for sig in sigs.iter().take(64) {
            hasher.update(sig.as_bytes());
            hasher.update(b"\n");
        }
    }
    *hasher.finalize().as_bytes()
}

/// True for simple read-only inspection shell commands that do not verify code edits.
fn is_benign_inspection_command(normalized_cmd: &str) -> bool {
    if normalized_cmd.contains("&&")
        || normalized_cmd.contains("||")
        || normalized_cmd.contains(';')
        || normalized_cmd.contains('|')
        || normalized_cmd.contains('>')
    {
        return false;
    }
    let mut parts = normalized_cmd.split_whitespace();
    let Some(first) = parts.next() else {
        return true;
    };
    match first {
        "ls" | "pwd" | "cat" | "head" | "tail" | "wc" | "echo" | "printf" | "stat" | "file"
        | "which" | "env" | "printenv" | "find" | "rg" | "grep" | "tree" | "du" | "df"
        | "whoami" | "uname" | "date" => true,
        "git" => match parts.next() {
            Some("status" | "log" | "show" | "branch" | "rev-parse" | "ls-files") => true,
            Some("diff") => !parts.any(|a| matches!(a, "--check" | "--exit-code")),
            _ => false,
        },
        _ => false,
    }
}

impl SensorState {
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// A resumed session reports its meter once, whatever the thresholds.
    pub(crate) fn mark_resumed(&mut self) {
        self.meter_due_on_resume = true;
    }

    pub(crate) fn is_resume_meter_due(&self) -> bool {
        self.enabled && self.meter_due_on_resume
    }

    /// Starts a new user prompt: the turn budget and the `[carnot:state]` facts start over.
    pub(crate) fn begin_prompt(&mut self) {
        self.meter_levels[0] = 0;
        self.prompt_edited.clear();
        self.last_bash = None;
        self.edits_after_last_bash = 0;
        self.state_note_sent = false;
    }

    /// The context shrank: its thresholds can be crossed, and reported, again.
    pub(crate) fn on_compaction(&mut self) {
        self.meter_levels[1] = 0;
    }

    pub(crate) fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending)
    }

    fn record_edit(&mut self, path: &str, details: &Value, turn: u64) {
        Self::push_unique_cap(&mut self.prompt_edited, path);
        if self.last_bash.is_some() {
            self.edits_after_last_bash = self.edits_after_last_bash.saturating_add(1);
        }
        for check in &mut self.failing {
            check.edits = check.edits.saturating_add(1);
        }
        let Some(post) = details.get("post_hash").and_then(Value::as_str) else {
            return;
        };
        if !self.file_hashes.contains_key(path) && self.file_hashes.len() >= MAX_TRACKED_FILES {
            return;
        }
        let history = self.file_hashes.entry(path.to_string()).or_default();
        // The CAS snapshot taken before the first edit is the BLAKE3 of the content it replaced.
        if history.is_empty()
            && let Some(prev) = details.get("undo_cas_hash").and_then(Value::as_str)
        {
            history.push((prev.to_string(), turn));
        }
        if history.last().is_some_and(|(h, _)| h == post) {
            return;
        }
        if let Some(idx) = history.iter().position(|(h, _)| h == post) {
            let seen_turn = history[idx].1;
            // Forget what followed that content so one A -> B -> A cycle reports once.
            history.truncate(idx + 1);
            let short: String = post.chars().take(12).collect();
            self.pending.push(format!(
                "[carnot:revisit path={} reverted to hash {short} previously seen at turn {seen_turn}]",
                clip_for_note(path, 160)
            ));
            return;
        }
        history.push((post.to_string(), turn));
        if history.len() > MAX_HASHES_PER_FILE {
            history.remove(0);
        }
    }

    fn push_unique_cap(vec: &mut Vec<String>, item: &str) {
        if !item.is_empty() && vec.len() < MAX_TRACKED_FILES && !vec.iter().any(|v| v == item) {
            vec.push(item.to_string());
        }
    }

    fn record_bash(&mut self, command: &str, exit_code: i64, output: &str) {
        let key = command.split_whitespace().collect::<Vec<_>>().join(" ");
        if key.is_empty() {
            return;
        }
        let slot = self.failing.iter().position(|c| c.command == key);
        let benign = is_benign_inspection_command(&key);
        if exit_code == 0 {
            if let Some(idx) = slot {
                self.failing.remove(idx);
            }
            // Only treat verification/build/test commands (or a passing rerun of the previously
            // failing command) as checks for `[carnot:state]`, so benign read-only inspection
            // commands like `git status` or `ls` do not cause spurious follow-up turns.
            let cleared_last_failure = self
                .last_bash
                .as_ref()
                .is_some_and(|(prev, code)| *code != 0 && prev == &key);
            if cleared_last_failure || !benign {
                self.last_bash = Some((key, 0));
                self.edits_after_last_bash = 0;
            }
            return;
        }
        // Benign inspection commands (e.g. `rg` exiting 1 on no match) must not overwrite the
        // verification state tracked for `[carnot:state]`.
        if !benign {
            self.last_bash = Some((key.clone(), exit_code));
            self.edits_after_last_bash = 0;
        }
        let failure = failure_fingerprint(output, exit_code);
        let idx = match slot {
            Some(idx) if self.failing[idx].failure == failure => {
                self.failing[idx].runs = self.failing[idx].runs.saturating_add(1);
                idx
            }
            Some(idx) => {
                self.failing[idx] = FailingCheck {
                    command: key,
                    failure,
                    runs: 1,
                    edits: 0,
                    reported: false,
                };
                idx
            }
            None => {
                if self.failing.len() >= MAX_TRACKED_COMMANDS {
                    self.failing.remove(0);
                }
                self.failing.push(FailingCheck {
                    command: key,
                    failure,
                    runs: 1,
                    edits: 0,
                    reported: false,
                });
                self.failing.len() - 1
            }
        };
        let check = &mut self.failing[idx];
        if !check.reported && check.runs >= STALL_MIN_RUNS && check.edits >= STALL_MIN_EDITS {
            check.reported = true;
            self.pending.push(format!(
                "[carnot:stall cmd=\"{}\" same failure persisted across {} runs and {} edits]",
                clip_for_note(&check.command, 120),
                check.runs,
                check.edits
            ));
        }
    }

    /// Classifies one finished tool turn: a write resets the streak, a turn of reads extends
    /// it, and a turn whose effects are unknown (`Bash`) leaves it as it was.
    pub(crate) fn observe_turn(&mut self, wrote: bool, unknown_effects: bool) {
        if !self.enabled {
            return;
        }
        if wrote {
            self.read_only_turns = 0;
            self.explore_reported = 0;
            return;
        }
        if unknown_effects {
            return;
        }
        self.read_only_turns = self.read_only_turns.saturating_add(1);
        if let Some(&threshold) = EXPLORE_THRESHOLDS.get(self.explore_reported)
            && self.read_only_turns >= threshold
        {
            self.explore_reported += 1;
            self.pending.push(format!(
                "[carnot:explore {} consecutive read-only turns with 0 edits]",
                self.read_only_turns
            ));
        }
    }

    /// Queues a meter note when a 50/80/95% threshold of the turn, context or cost budget was
    /// crossed since the last one, or when a resumed session has not reported yet.
    pub(crate) fn observe_meter(&mut self, reading: MeterReading) {
        if !self.enabled {
            return;
        }
        let percents = [
            percent(reading.turn as f64, reading.max_turns as f64),
            percent(reading.context_tokens as f64, reading.context_window as f64),
            reading
                .max_cost_usd
                .map_or(0, |limit| percent(reading.cost_usd, limit)),
        ];
        let mut crossed = std::mem::take(&mut self.meter_due_on_resume);
        for (level, pct) in self.meter_levels.iter_mut().zip(percents) {
            let reached = METER_THRESHOLDS.iter().filter(|&&t| pct >= t).count();
            if reached > *level {
                *level = reached;
                crossed = true;
            }
        }
        if !crossed {
            return;
        }
        let cost = match reading.max_cost_usd {
            Some(limit) => format!("${:.2}/${limit:.2}", reading.cost_usd),
            None => format!("${:.2}", reading.cost_usd),
        };
        self.pending.push(format!(
            "[carnot:meter turn={}/{} ctx={}/{} ({}%) cost={cost}]",
            reading.turn,
            reading.max_turns,
            fmt_k(reading.context_tokens),
            fmt_k(reading.context_window),
            percents[1]
        ));
    }

    /// The single end-of-prompt check: files were edited and the last `Bash` run failed, or
    /// edits landed after it. Returns the note at most once per prompt.
    pub(crate) fn take_state_note(&mut self) -> Option<String> {
        if !self.enabled || self.state_note_sent || self.prompt_edited.is_empty() {
            return None;
        }
        let (command, exit_code) = self.last_bash.as_ref()?;
        let command = clip_for_note(command, 120);
        let summary = if *exit_code != 0 {
            format!("`{command}` last exited {exit_code}")
        } else if self.edits_after_last_bash > 0 {
            format!(
                "{} edit(s) landed after the last check `{command}`",
                self.edits_after_last_bash
            )
        } else {
            return None;
        };
        self.state_note_sent = true;
        Some(format!(
            "[carnot:state edited {} file(s) with unverified/failing checks: {summary}. Verify before concluding or explain why verification was skipped.]",
            self.prompt_edited.len()
        ))
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SegmentTracker {
    pub(crate) had_edit: bool,
    pub(crate) files_read: Vec<String>,
    pub(crate) files_edited: Vec<String>,
    pub(crate) handles_created: Vec<String>,
    pub(crate) failed_attempts: Vec<String>,
    /// Previously failing commands whose latest run exited 0 (their failure entry is dropped).
    pub(crate) passed_checks: Vec<String>,
    pub(crate) sensors: SensorState,
}

impl SegmentTracker {
    /// Clears the segment facts; the run-long sensor facts stay.
    pub(crate) fn reset(&mut self) {
        let sensors = std::mem::take(&mut self.sensors);
        *self = Self {
            sensors,
            ..Self::default()
        };
    }

    /// Clears everything for another session, keeping only whether sensors are enabled.
    pub(crate) fn reset_for_session(&mut self) {
        let enabled = self.sensors.enabled;
        *self = Self::default();
        self.sensors.enabled = enabled;
    }

    pub(crate) fn push_unique(vec: &mut Vec<String>, item: String) {
        if !item.is_empty() && !vec.contains(&item) {
            vec.push(item);
        }
    }

    /// Records tool outcomes into both the segment state and live runtime metrics.
    pub(crate) fn record_tool_outcome(
        &mut self,
        tool_name: &str,
        input: &Value,
        out: &ToolOutput,
        metrics: &mut SessionMetrics,
    ) {
        if let Some(handle) = out.details.get("handle").and_then(|v| v.as_str()) {
            Self::push_unique(&mut self.handles_created, handle.to_string());
            metrics.cas_handles_created += 1;
        }
        if let Some(saved) = out
            .details
            .get("bytes_saved")
            .and_then(serde_json::Value::as_u64)
            && saved > 0
        {
            metrics.semantic_bytes_saved += saved;
        }
        if tool_name == "Edit" {
            metrics.edit_attempts += 1;
            if out.is_error {
                metrics.edit_failures += 1;
            } else if let Some(fc) = out
                .details
                .get("fuzzy_matches")
                .and_then(serde_json::Value::as_u64)
            {
                metrics.edit_fuzzy_matches += fc;
            }
        }

        if self.sensors.enabled {
            let exit_code = out.details.get("exit_code").and_then(Value::as_i64);
            match tool_name {
                "Edit" | "Write" if !out.is_error => {
                    if let Some(p) = input.get("file_path").and_then(|v| v.as_str()) {
                        self.sensors.record_edit(p, &out.details, metrics.turns);
                    }
                }
                "Bash" => {
                    let command = out
                        .details
                        .get("command")
                        .or_else(|| input.get("command"))
                        .and_then(Value::as_str);
                    if let (Some(command), Some(code)) = (command, exit_code) {
                        self.sensors.record_bash(command, code, &out.text_only());
                    }
                }
                _ => {}
            }
        }

        match tool_name {
            "Read" => {
                if let Some(p) = input.get("file_path").and_then(|v| v.as_str()) {
                    Self::push_unique(&mut self.files_read, p.to_string());
                }
            }
            "Edit" | "Write" if !out.is_error => {
                self.had_edit = true;
                if let Some(p) = input.get("file_path").and_then(|v| v.as_str()) {
                    Self::push_unique(&mut self.files_edited, p.to_string());
                }
            }
            "Bash"
                if !out.is_error
                    && out.details.get("exit_code").and_then(Value::as_i64) == Some(0) =>
            {
                if let Some(cmd) = input.get("command").and_then(|v| v.as_str()) {
                    let failed_prefix = format!("`{cmd}` -> ");
                    let failures = self.failed_attempts.len();
                    self.failed_attempts
                        .retain(|f| !f.starts_with(&failed_prefix));
                    if self.failed_attempts.len() < failures {
                        Self::push_unique(&mut self.passed_checks, cmd.to_string());
                    }
                }
            }
            "Bash" if out.is_error => {
                if let Some(cmd) = input.get("command").and_then(|v| v.as_str()) {
                    self.passed_checks.retain(|c| c != cmd);
                    let first_line = out
                        .text_only()
                        .lines()
                        .next()
                        .unwrap_or("failed")
                        .chars()
                        .take(120)
                        .collect::<String>();
                    Self::push_unique(
                        &mut self.failed_attempts,
                        format!("`{cmd}` -> {first_line}"),
                    );
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tracker() -> (SegmentTracker, SessionMetrics) {
        let mut seg = SegmentTracker::default();
        seg.sensors.set_enabled(true);
        (seg, SessionMetrics::default())
    }

    fn write(seg: &mut SegmentTracker, m: &mut SessionMetrics, turn: u64, path: &str, hash: &str) {
        m.turns = turn;
        let out = ToolOutput::ok_text("Wrote").with_details(json!({ "post_hash": hash }));
        seg.record_tool_outcome("Write", &json!({ "file_path": path }), &out, m);
    }

    fn bash(seg: &mut SegmentTracker, m: &mut SessionMetrics, cmd: &str, exit: i64, out: &str) {
        let mut output = if exit == 0 {
            ToolOutput::ok_text(out)
        } else {
            ToolOutput::err_text(out)
        };
        output.details = json!({ "command": cmd, "exit_code": exit });
        seg.record_tool_outcome("Bash", &json!({ "command": cmd }), &output, m);
    }

    #[test]
    fn revisit_reports_each_return_to_an_earlier_content_once() {
        let (mut seg, mut m) = tracker();
        let a = "aaaaaaaaaaaaaaaaaaaaaaaa";
        let b = "bbbbbbbbbbbbbbbbbbbbbbbb";
        write(&mut seg, &mut m, 1, "src/lib.rs", a);
        write(&mut seg, &mut m, 2, "src/lib.rs", a);
        write(&mut seg, &mut m, 3, "src/lib.rs", b);
        assert!(seg.sensors.take_notes().is_empty(), "no cycle yet");

        write(&mut seg, &mut m, 4, "src/lib.rs", a);
        assert_eq!(
            seg.sensors.take_notes(),
            vec![
                "[carnot:revisit path=src/lib.rs reverted to hash aaaaaaaaaaaa previously seen at turn 1]"
            ]
        );
        // Going forward again is not a revisit; coming back a second time is a new cycle.
        write(&mut seg, &mut m, 5, "src/lib.rs", b);
        assert_eq!(seg.sensors.take_notes(), Vec::<String>::new());
        write(&mut seg, &mut m, 6, "src/lib.rs", a);
        assert_eq!(seg.sensors.take_notes().len(), 1);
        // Another file with the same content has its own history.
        write(&mut seg, &mut m, 7, "src/other.rs", a);
        assert_eq!(seg.sensors.take_notes(), Vec::<String>::new());
    }

    #[test]
    fn revisit_sees_a_revert_to_the_content_the_first_edit_replaced() {
        let (mut seg, mut m) = tracker();
        m.turns = 3;
        let edited = ToolOutput::ok_text("Edited").with_details(json!({
            "post_hash": "edited0000000000",
            "undo_cas_hash": "original00000000",
        }));
        seg.record_tool_outcome("Edit", &json!({ "file_path": "a.rs" }), &edited, &mut m);
        write(&mut seg, &mut m, 5, "a.rs", "original00000000");
        assert_eq!(
            seg.sensors.take_notes(),
            vec![
                "[carnot:revisit path=a.rs reverted to hash original0000 previously seen at turn 3]"
            ]
        );
    }

    #[test]
    fn stall_needs_three_identical_failures_and_five_edits_and_resets_on_pass_or_change() {
        let (mut seg, mut m) = tracker();
        let fail = "error[E0308]: mismatched types\n --> src/lib.rs:4:5\n[exit=101 in 0.31s]";
        bash(&mut seg, &mut m, "cargo  test", 101, fail);
        for i in 0..5 {
            write(&mut seg, &mut m, 2, "src/lib.rs", &format!("hash-{i}"));
        }
        // Same diagnostic at another line and duration: still the same failure.
        let moved = "error[E0308]: mismatched types\n --> src/lib.rs:9:5\n[exit=101 in 1.87s]";
        bash(&mut seg, &mut m, "cargo test", 101, moved);
        assert!(
            seg.sensors.take_notes().is_empty(),
            "two runs are not a stall"
        );
        bash(&mut seg, &mut m, "cargo test", 101, fail);
        assert_eq!(
            seg.sensors.take_notes(),
            vec![
                "[carnot:stall cmd=\"cargo test\" same failure persisted across 3 runs and 5 edits]"
            ]
        );
        bash(&mut seg, &mut m, "cargo test", 101, fail);
        assert!(seg.sensors.take_notes().is_empty(), "one note per streak");

        // A pass ends the streak: the same failure later starts counting from one.
        bash(&mut seg, &mut m, "cargo test", 0, "ok");
        for _ in 0..3 {
            bash(&mut seg, &mut m, "cargo test", 101, fail);
        }
        assert!(
            seg.sensors.take_notes().is_empty(),
            "no edit since the new first failure"
        );

        // A different failure restarts the streak even after enough edits.
        for i in 0..5 {
            write(&mut seg, &mut m, 3, "src/lib.rs", &format!("again-{i}"));
        }
        bash(
            &mut seg,
            &mut m,
            "cargo test",
            101,
            "error[E0425]: cannot find value `x`",
        );
        assert!(seg.sensors.take_notes().is_empty(), "changed failure");
    }

    #[test]
    fn explore_reports_at_12_24_and_48_read_only_turns_only() {
        let (mut seg, _) = tracker();
        let mut reported = Vec::new();
        for turn in 1..=60u32 {
            // A `Bash` turn neither counts as a read nor resets the streak.
            if turn == 5 {
                seg.sensors.observe_turn(false, true);
            }
            seg.sensors.observe_turn(false, false);
            for note in seg.sensors.take_notes() {
                reported.push((turn, note));
            }
        }
        assert_eq!(
            reported,
            vec![
                (
                    12,
                    "[carnot:explore 12 consecutive read-only turns with 0 edits]".to_string()
                ),
                (
                    24,
                    "[carnot:explore 24 consecutive read-only turns with 0 edits]".to_string()
                ),
                (
                    48,
                    "[carnot:explore 48 consecutive read-only turns with 0 edits]".to_string()
                ),
            ]
        );

        // An edit starts the count again.
        seg.sensors.observe_turn(true, false);
        for _ in 0..11 {
            seg.sensors.observe_turn(false, false);
        }
        assert_eq!(seg.sensors.take_notes(), Vec::<String>::new());
        seg.sensors.observe_turn(false, false);
        assert_eq!(seg.sensors.take_notes().len(), 1);
    }

    fn reading(turn: u64, ctx: u64, cost: f64) -> MeterReading {
        MeterReading {
            turn,
            max_turns: 50,
            context_tokens: ctx,
            context_window: 200_000,
            cost_usd: cost,
            max_cost_usd: Some(2.0),
        }
    }

    #[test]
    fn meter_reports_each_threshold_once_per_budget() {
        let (mut seg, _) = tracker();
        seg.sensors.observe_meter(reading(11, 90_000, 0.40));
        assert!(seg.sensors.take_notes().is_empty(), "nothing crossed");

        seg.sensors.observe_meter(reading(12, 104_000, 0.42));
        assert_eq!(
            seg.sensors.take_notes(),
            vec!["[carnot:meter turn=12/50 ctx=104k/200k (52%) cost=$0.42/$2.00]"]
        );
        seg.sensors.observe_meter(reading(13, 120_000, 0.50));
        assert!(
            seg.sensors.take_notes().is_empty(),
            "50% of context already reported"
        );

        seg.sensors.observe_meter(reading(25, 120_000, 0.50));
        assert_eq!(seg.sensors.take_notes().len(), 1, "50% of the turn budget");
        seg.sensors.observe_meter(reading(26, 161_000, 1.95));
        assert_eq!(
            seg.sensors.take_notes(),
            vec!["[carnot:meter turn=26/50 ctx=161k/200k (80%) cost=$1.95/$2.00]"],
            "context 80% and cost 95% crossed together make one note"
        );

        // A new prompt restarts the turn budget; a compaction lets context thresholds recur.
        seg.sensors.begin_prompt();
        seg.sensors.on_compaction();
        seg.sensors.observe_meter(reading(25, 100_000, 1.96));
        assert_eq!(seg.sensors.take_notes().len(), 1);
    }

    #[test]
    fn meter_reports_once_on_resume_and_omits_a_missing_cost_cap() {
        let (mut seg, _) = tracker();
        seg.sensors.mark_resumed();
        seg.sensors.observe_meter(MeterReading {
            turn: 1,
            max_turns: 500,
            context_tokens: 950,
            context_window: 200_000,
            cost_usd: 0.031,
            max_cost_usd: None,
        });
        assert_eq!(
            seg.sensors.take_notes(),
            vec!["[carnot:meter turn=1/500 ctx=950/200k (0%) cost=$0.03]"]
        );
        seg.sensors.observe_meter(reading(2, 1_000, 0.04));
        assert!(seg.sensors.take_notes().is_empty(), "once per resume");
    }

    #[test]
    fn state_note_needs_an_edit_and_a_failing_or_stale_bash_check() {
        let (mut seg, mut m) = tracker();
        // Edits without any `Bash` run never trigger the check.
        write(&mut seg, &mut m, 1, "a.rs", "h1");
        assert_eq!(seg.sensors.take_state_note(), None);

        // A passing check that covers the edits does not either.
        bash(&mut seg, &mut m, "cargo test", 0, "ok");
        assert_eq!(seg.sensors.take_state_note(), None);

        // Edits after the last check do.
        write(&mut seg, &mut m, 2, "b.rs", "h2");
        write(&mut seg, &mut m, 2, "b.rs", "h3");
        let note = seg.sensors.take_state_note().expect("stale check");
        assert_eq!(
            note,
            "[carnot:state edited 2 file(s) with unverified/failing checks: 2 edit(s) landed after the last check `cargo test`. Verify before concluding or explain why verification was skipped.]"
        );
        assert_eq!(seg.sensors.take_state_note(), None, "once per prompt");

        seg.sensors.begin_prompt();
        write(&mut seg, &mut m, 3, "a.rs", "h4");
        bash(&mut seg, &mut m, "cargo test", 101, "error: test failed");
        let failing = seg.sensors.take_state_note().expect("failing check");
        assert!(
            failing.contains("edited 1 file(s)")
                && failing.contains("`cargo test` last exited 101"),
            "{failing}"
        );
    }

    #[test]
    fn disabled_sensors_record_nothing_and_segment_reset_keeps_run_facts() {
        let mut seg = SegmentTracker::default();
        let mut m = SessionMetrics::default();
        write(&mut seg, &mut m, 1, "a.rs", "h1");
        bash(&mut seg, &mut m, "cargo test", 1, "error: boom");
        seg.sensors.observe_turn(false, false);
        seg.sensors.mark_resumed();
        seg.sensors.observe_meter(reading(49, 199_000, 1.99));
        assert_eq!(seg.sensors.take_notes(), Vec::<String>::new());
        assert_eq!(seg.sensors.take_state_note(), None);
        assert!(seg.had_edit, "segment facts are tracked either way");

        let (mut seg, mut m) = tracker();
        write(&mut seg, &mut m, 1, "a.rs", "h1");
        write(&mut seg, &mut m, 2, "a.rs", "h2");
        seg.reset();
        assert!(!seg.had_edit && seg.files_edited.is_empty());
        write(&mut seg, &mut m, 3, "a.rs", "h1");
        assert_eq!(
            seg.sensors.take_notes().len(),
            1,
            "file history survives a segment reset"
        );
    }
}
