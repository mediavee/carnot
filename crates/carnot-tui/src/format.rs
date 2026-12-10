//! Pure formatting, diff-preview, and git-branch display helpers for `carnot-tui`.

use crate::markdown::truncate_display;
use crate::theme::Palette;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use serde_json::Value;
use similar::{ChangeTag, TextDiff};
use std::path::{Path, PathBuf};

pub(crate) fn fmt_duration_ms(ms: u64) -> String {
    if ms >= 1000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        format!("{ms}ms")
    }
}

pub(crate) fn extract_edit_diff(tool: &str, input: &Value) -> Option<(String, String)> {
    if tool != "Edit" {
        return None;
    }
    if let (Some(old_s), Some(new_s)) = (
        input.get("old_string").and_then(Value::as_str),
        input.get("new_string").and_then(Value::as_str),
    ) && old_s != new_s
    {
        return Some((old_s.to_string(), new_s.to_string()));
    }
    if let Some(arr) = input.get("edits").and_then(Value::as_array) {
        let mut old_parts = Vec::new();
        let mut new_parts = Vec::new();
        for item in arr {
            let o = item.get("old_string").and_then(Value::as_str).unwrap_or("");
            let n = item.get("new_string").and_then(Value::as_str).unwrap_or("");
            if o != n {
                old_parts.push(o);
                new_parts.push(n);
            }
        }
        if !old_parts.is_empty() {
            return Some((old_parts.join("\n"), new_parts.join("\n")));
        }
    }
    None
}

pub(crate) fn count_diff_stats(old_s: &str, new_s: &str) -> (usize, usize) {
    let diff = TextDiff::from_lines(old_s, new_s);
    let mut adds = 0usize;
    let mut dels = 0usize;
    for change in diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Insert => adds += 1,
            ChangeTag::Delete => dels += 1,
            ChangeTag::Equal => {}
        }
    }
    (adds, dels)
}

pub(crate) fn render_diff_preview(
    old_s: &str,
    new_s: &str,
    max_lines: usize,
    content_w: usize,
    p: &Palette,
    out: &mut Vec<Line<'static>>,
) {
    let diff = TextDiff::from_lines(old_s, new_s);
    let mut changed: Vec<(char, String, Style)> = Vec::new();
    for change in diff.iter_all_changes() {
        let line_text = change.value().trim_end_matches(['\r', '\n']).to_string();
        match change.tag() {
            ChangeTag::Delete => changed.push(('-', line_text, p.danger())),
            ChangeTag::Insert => changed.push(('+', line_text, p.success())),
            ChangeTag::Equal => {}
        }
    }
    let total = changed.len();
    for (sign, text, style) in changed.into_iter().take(max_lines) {
        out.push(Line::from(vec![
            Span::styled("    │ ", p.border()),
            Span::styled(
                format!(
                    "{sign} {}",
                    truncate_display(&text, content_w.saturating_sub(10))
                ),
                style,
            ),
        ]));
    }
    if total > max_lines {
        out.push(Line::from(vec![
            Span::styled("    │ ", p.border()),
            Span::styled(
                format!("… ({} more diff lines — ^O to expand)", total - max_lines),
                p.muted(),
            ),
        ]));
    }
}

pub(crate) fn detect_git_branch(workspace: &Path) -> Option<String> {
    let mut dir = workspace.to_path_buf();
    loop {
        let git_path = dir.join(".git");
        if git_path.is_dir() {
            let head = std::fs::read_to_string(git_path.join("HEAD")).ok()?;
            return parse_git_head(&head);
        }
        if git_path.is_file() {
            let content = std::fs::read_to_string(&git_path).ok()?;
            let rel = content.trim().strip_prefix("gitdir:")?.trim();
            let resolved = if Path::new(rel).is_absolute() {
                PathBuf::from(rel)
            } else {
                dir.join(rel)
            };
            let head = std::fs::read_to_string(resolved.join("HEAD")).ok()?;
            return parse_git_head(&head);
        }
        if !dir.pop() {
            return None;
        }
    }
}

pub(crate) fn parse_git_head(head: &str) -> Option<String> {
    let trimmed = head.trim();
    if let Some(r) = trimmed.strip_prefix("ref: refs/heads/") {
        Some(r.to_string())
    } else if trimmed.chars().count() >= 7 {
        Some(trimmed.chars().take(7).collect())
    } else {
        None
    }
}
