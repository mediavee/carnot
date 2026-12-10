//! Deterministic sandboxed command verification, host-safe git evidence collection,
//! and independent virgin-context LLM verifier for `carnot-ext-goal`.

use carnot_ai::{Provider, ProviderRequest, StreamEvent};
use carnot_cas::{CasStore, shape_command_output_with_redaction};
use carnot_core::{CacheTtl, CarnotError, Message, NativeWebConfig, ReasoningEffort, Result};
use carnot_sandbox::{SandboxPolicy, build_sandboxed_shell, host_safe_git_command};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio_util::sync::CancellationToken;

const MAX_CAPTURED_CMD_BYTES: usize = 256 * 1024;
/// Untracked files listed to the verifier and hashed into the workspace state.
const MAX_UNTRACKED_FILES: usize = 64;
const MAX_UNTRACKED_HASH_BYTES: u64 = 1024 * 1024;
/// Files visited to fingerprint a workspace that is not a git repository.
const MAX_WALKED_FILES: usize = 512;
/// Room for the verdict after the verifier's own reasoning, which bills as output tokens.
const VERIFIER_MAX_OUTPUT_TOKENS: u32 = 8_192;

const VERIFIER_SYSTEM_PROMPT: &str = "\
You are an independent, strict software verification judge evaluating whether a coding agent has \
satisfied a user's concrete goal criterion.\n\
Rules:\n\
- Judge ONLY from the provided evidence (deterministic command outputs, git status/diff, edited files, and worker summary). Never trust unverified claims.\n\
- If all requirements of the criterion are demonstrably satisfied, return status \"met\".\n\
- If any requirement is missing, broken, untested when testing was required, or incomplete, return status \"not_met\" with concise, actionable feedback naming the exact gap.\n\
- Return status \"unreachable\" ONLY when the goal is provably impossible in the current environment (e.g. missing external credentials, impossible requirement, unavailable tool/dependency that cannot be installed).\n\
- Respond with ONLY a single JSON object matching: {\"status\": \"met\" | \"not_met\" | \"unreachable\", \"feedback\": \"<concise explanation>\"}";

#[derive(Debug, Clone)]
pub(crate) struct CommandCheckResult {
    pub(crate) command: String,
    pub(crate) passed: bool,
    pub(crate) exit_code: i32,
    pub(crate) timed_out: bool,
    pub(crate) shaped_output: String,
    /// Digest of the output with volatile tokens (durations, addresses, temp paths) normalized,
    /// so two runs failing the same way compare equal.
    pub(crate) failure_hash: [u8; 32],
}

#[derive(Debug, Clone)]
pub(crate) struct WorkspaceEvidence {
    pub(crate) status_short: String,
    pub(crate) diff_stat: String,
    pub(crate) diff_excerpt: String,
    /// Untracked, non-ignored paths (at most 64): `git diff` never shows their content.
    pub(crate) untracked_files: Vec<String>,
    /// Digest of the workspace content: status, full diff against `HEAD` and untracked files.
    pub(crate) state_hash: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifierDecision {
    Met { feedback: String },
    NotMet { feedback: String },
    Unreachable { feedback: String },
}

/// Runs one deterministic verification command inside Carnot's OS sandbox with bounded output and
/// timeout/cancellation enforcement.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit sandbox and CAS policy parameters"
)]
pub(crate) async fn run_verify_command(
    command: &str,
    sandbox: &SandboxPolicy,
    extra_env: &BTreeMap<String, String>,
    cas: &CasStore,
    cas_handles: bool,
    spill_threshold: usize,
    preview_max: usize,
    redact_secrets: bool,
    timeout: Duration,
    cancel: CancellationToken,
) -> Result<CommandCheckResult> {
    let mut cmd =
        build_sandboxed_shell(sandbox, command, extra_env).map_err(|msg| CarnotError::Tool {
            tool: "Goal".into(),
            message: format!("sandbox refused verification command `{command}`: {msg}"),
        })?;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|e| CarnotError::Tool {
        tool: "Goal".into(),
        message: format!("failed to spawn verification command `{command}`: {e}"),
    })?;

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let out_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let mut limited = s.take(MAX_CAPTURED_CMD_BYTES as u64);
            let _ = limited.read_to_end(&mut buf).await;
        }
        buf
    });
    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stderr {
            let mut limited = s.take(MAX_CAPTURED_CMD_BYTES as u64);
            let _ = limited.read_to_end(&mut buf).await;
        }
        buf
    });

    let mut timed_out = false;
    let status_opt = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            let _ = child.kill().await;
            return Err(CarnotError::Cancelled);
        }
        () = tokio::time::sleep(timeout) => {
            timed_out = true;
            let _ = child.kill().await;
            None
        }
        res = child.wait() => {
            res.ok()
        }
    };

    let out_bytes = out_task.await.unwrap_or_default();
    let err_bytes = err_task.await.unwrap_or_default();

    let mut combined = String::new();
    if !out_bytes.is_empty() {
        combined.push_str(&String::from_utf8_lossy(&out_bytes));
    }
    if !err_bytes.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&String::from_utf8_lossy(&err_bytes));
    }

    let exit_code = if timed_out {
        124
    } else {
        status_opt.and_then(|s| s.code()).unwrap_or(-1)
    };
    let passed = !timed_out && exit_code == 0;
    let failure_hash = {
        let mut h = blake3::Hasher::new();
        for line in combined.lines().take(4_096) {
            h.update(carnot_cas::normalize_volatile_tokens(line).as_bytes());
            h.update(b"\n");
        }
        *h.finalize().as_bytes()
    };

    let shaped_output = if combined.trim().is_empty() {
        if timed_out {
            format!("[timed out after {}s with no output]", timeout.as_secs())
        } else {
            "[no output]".to_string()
        }
    } else {
        shape_command_output_with_redaction(
            Some(command),
            &combined,
            cas_handles.then_some(cas),
            spill_threshold,
            preview_max,
            redact_secrets,
        )?
        .text
    };

    Ok(CommandCheckResult {
        command: command.to_string(),
        passed,
        exit_code,
        timed_out,
        shaped_output,
        failure_hash,
    })
}

/// Hashes up to 1 MiB of a regular file (never following a symlink) into `hasher`.
fn hash_file_bounded(hasher: &mut blake3::Hasher, path: &Path) {
    use std::io::Read as _;
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if !meta.is_file() {
        return;
    }
    hasher.update(&meta.len().to_le_bytes());
    if let Ok(file) = std::fs::File::open(path) {
        let mut buf = Vec::new();
        if file
            .take(MAX_UNTRACKED_HASH_BYTES)
            .read_to_end(&mut buf)
            .is_ok()
        {
            hasher.update(&buf);
        }
    }
}

/// Fingerprints a workspace git cannot describe: sizes and modification times of a bounded,
/// sorted walk, skipping dependency and build directories.
fn hash_plain_workspace(hasher: &mut blake3::Hasher, root: &Path) {
    const SKIPPED: [&str; 5] = [".git", ".carnot", "target", "node_modules", ".venv"];
    let mut pending = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = pending.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = read.filter_map(std::result::Result::ok).collect();
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let name = entry.file_name();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                if !SKIPPED.iter().any(|s| name.to_str() == Some(s)) {
                    pending.push(entry.path());
                }
            } else if meta.is_file() {
                visited += 1;
                if visited > MAX_WALKED_FILES {
                    return;
                }
                hasher.update(entry.path().to_string_lossy().as_bytes());
                hasher.update(&meta.len().to_le_bytes());
                if let Ok(since) = meta.modified().and_then(|m| {
                    m.duration_since(std::time::UNIX_EPOCH)
                        .map_err(std::io::Error::other)
                }) {
                    hasher.update(&since.as_nanos().to_le_bytes());
                }
            }
        }
    }
}

/// Collects host-safe git evidence for the verifier (`status`, `diff --stat HEAD`, a bounded
/// `diff HEAD`, untracked files) and a digest of the workspace content for stagnation
/// detection: two calls return the same `state_hash` only when no file content changed.
pub(crate) async fn collect_workspace_evidence(
    workspace_root: &Path,
    max_diff_bytes: usize,
) -> WorkspaceEvidence {
    let root = workspace_root.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let mut hasher = blake3::Hasher::new();
        let git = |args: &[&str]| {
            host_safe_git_command(&root)
                .args(args)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| o.stdout)
        };

        let status = git(&["status", "--porcelain", "--untracked-files=normal"]);
        let status_short = status.as_deref().map_or_else(String::new, |out| {
            hasher.update(out);
            clip_utf8(String::from_utf8_lossy(out).trim_end(), 2_048)
        });
        if status.is_none() {
            hash_plain_workspace(&mut hasher, &root);
        }

        let diff = git(&["diff", "HEAD"]).or_else(|| git(&["diff"]));
        let diff_excerpt = diff.as_deref().map_or_else(String::new, |out| {
            hasher.update(out);
            clip_utf8(&String::from_utf8_lossy(out), max_diff_bytes)
        });
        let diff_stat = git(&["diff", "--stat", "HEAD"])
            .or_else(|| git(&["diff", "--stat"]))
            .map_or_else(String::new, |out| {
                clip_utf8(String::from_utf8_lossy(&out).trim_end(), 2_048)
            });

        let untracked_files: Vec<String> = git(&["ls-files", "--others", "--exclude-standard"])
            .map(|out| {
                String::from_utf8_lossy(&out)
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .take(MAX_UNTRACKED_FILES)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        for rel in &untracked_files {
            hasher.update(rel.as_bytes());
            hash_file_bounded(&mut hasher, &root.join(rel));
        }

        WorkspaceEvidence {
            status_short,
            diff_stat,
            diff_excerpt,
            untracked_files,
            state_hash: *hasher.finalize().as_bytes(),
        }
    })
    .await
    .unwrap_or_else(|_| WorkspaceEvidence {
        status_short: String::new(),
        diff_stat: String::new(),
        diff_excerpt: String::new(),
        untracked_files: Vec::new(),
        state_hash: [0u8; 32],
    })
}

/// Runs an independent, single-turn, virgin-context LLM evaluation (Worker ≠ Verifier).
/// Returns `(VerifierDecision, cost_usd)`.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit verifier request inputs"
)]
pub(crate) async fn run_llm_verifier(
    provider: &Arc<dyn Provider>,
    model: &str,
    effort: ReasoningEffort,
    criterion: &str,
    check_results: &[CommandCheckResult],
    evidence: &WorkspaceEvidence,
    files_edited: &[String],
    last_assistant_text: &str,
    cancel: CancellationToken,
) -> Result<(VerifierDecision, f64)> {
    let mut prompt = String::new();
    let _ = writeln!(prompt, "## Goal criterion\n{criterion}\n");

    if !check_results.is_empty() {
        prompt.push_str("## Deterministic verification commands\n");
        for r in check_results {
            let tag = if r.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(prompt, "- `{}` -> {tag} (exit {})", r.command, r.exit_code);
            if !r.shaped_output.is_empty() && r.shaped_output != "[no output]" {
                let _ = writeln!(prompt, "  Output:\n{}", clip_utf8(&r.shaped_output, 2_048));
            }
        }
        prompt.push('\n');
    }

    if !files_edited.is_empty() {
        let _ = writeln!(
            prompt,
            "## Files edited in segment\n{}\n",
            files_edited.join(", ")
        );
    }

    if !evidence.status_short.is_empty() {
        let _ = writeln!(
            prompt,
            "## Git status\n```text\n{}\n```\n",
            evidence.status_short
        );
    }

    if !evidence.untracked_files.is_empty() {
        let _ = writeln!(
            prompt,
            "## Untracked files (not in the diff; first {MAX_UNTRACKED_FILES})\n{}\n",
            evidence.untracked_files.join("\n")
        );
    }

    if !evidence.diff_stat.is_empty() {
        let _ = writeln!(
            prompt,
            "## Git diff --stat HEAD\n```text\n{}\n```\n",
            evidence.diff_stat
        );
    }

    if !evidence.diff_excerpt.is_empty() {
        let _ = writeln!(
            prompt,
            "## Git diff (bounded)\n```diff\n{}\n```\n",
            evidence.diff_excerpt
        );
    }

    let _ = writeln!(
        prompt,
        "## Worker's final response\n{}",
        clip_utf8(last_assistant_text, 4_096)
    );

    let prefix_hash = blake3::hash(VERIFIER_SYSTEM_PROMPT.as_bytes())
        .to_hex()
        .to_string();
    let req = ProviderRequest {
        model: model.to_string(),
        static_system_prompt: VERIFIER_SYSTEM_PROMPT.to_string(),
        tools: Vec::new(),
        prefix_hash,
        session_id: format!("goal-verifier-{}", uuid::Uuid::new_v4()),
        messages: vec![Arc::new(Message::user_text(prompt))],
        checkpoint_index: None,
        cache_ttl: CacheTtl::Short,
        effort,
        max_output_tokens: VERIFIER_MAX_OUTPUT_TOKENS,
        skip_tail_cache_write: true,
        native_web: NativeWebConfig::default(),
        ephemeral_tail_notes: Vec::new(),
        diagnosis_session_id: None,
    };

    let mut rx = provider.stream(req, cancel.clone()).await?;
    let mut raw_text = String::new();
    let mut cost_usd = 0.0_f64;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::TextDelta(t) => raw_text.push_str(&t),
            StreamEvent::Error { message, retryable } => {
                return Err(CarnotError::Provider {
                    provider: "goal-verifier".to_string(),
                    message: format!("goal verifier error: {message}"),
                    retryable,
                    retry_after_ms: None,
                });
            }
            StreamEvent::Done { message, usage, .. } => {
                if raw_text.trim().is_empty() {
                    raw_text = message.text_concat();
                }
                if usage.cost_usd.is_finite() && usage.cost_usd > 0.0 {
                    cost_usd += usage.cost_usd;
                }
                break;
            }
            _ => {}
        }
    }

    Ok((parse_verifier_json(&raw_text), cost_usd))
}

/// Parses strict JSON verdict `{"status": "met"|"not_met"|"unreachable", "feedback": "..."}`
/// with resilient extraction from markdown code fences; fails closed as `NotMet` if unparseable.
pub(crate) fn parse_verifier_json(raw: &str) -> VerifierDecision {
    let trimmed = raw.trim();
    let candidate = extract_json_object(trimmed).unwrap_or(trimmed);
    let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) else {
        return VerifierDecision::NotMet {
            feedback: format!(
                "Verifier returned non-JSON response; failing closed. Raw output: {}",
                clip_utf8(trimmed, 400)
            ),
        };
    };
    let status = val
        .get("status")
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let feedback = val
        .get("feedback")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("No additional feedback provided.")
        .to_string();

    match status.as_str() {
        "met" | "pass" | "passed" | "satisfied" => VerifierDecision::Met { feedback },
        "unreachable" | "impossible" => VerifierDecision::Unreachable { feedback },
        _ => VerifierDecision::NotMet { feedback },
    }
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    (end >= start).then_some(&s[start..=end])
}

pub(crate) fn clip_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n[... truncated ({} bytes total) ...]",
        &s[..end],
        s.len()
    )
}
