//! Workspace path confinement, magic-byte image detection, and atomic permission-preserving writes.

use carnot_core::Result;
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// Detects binary raster image formats by magic bytes (PNG, JPEG, GIF87a/89a, WebP).
/// SVG stays plain UTF-8 text so models can inspect and edit it directly.
pub(super) fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        Some("image/png")
    } else if bytes.len() >= 3 && &bytes[..3] == b"\xFF\xD8\xFF" {
        Some("image/jpeg")
    } else if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Lexically normalizes `.` and `..` without hitting the filesystem.
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Resolves a candidate path while following existing AND dangling symlinks up to 16 hops
/// so a dangling symlink (`workspace/escape -> /etc/nonexistent`) can never bypass confinement.
fn resolve_with_symlinks(candidate: &Path, depth: usize) -> std::result::Result<PathBuf, String> {
    if depth > 16 {
        return Err(format!(
            "too many levels of symbolic links resolving `{}`",
            candidate.display()
        ));
    }
    let mut existing = candidate;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while existing.symlink_metadata().is_err() {
        match existing.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                match existing.parent() {
                    Some(parent) => existing = parent,
                    None => break,
                }
            }
            None => break,
        }
    }

    let mut resolved = if let Ok(canon) = fs::canonicalize(existing) {
        canon
    } else if existing
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_symlink())
    {
        let link_target = fs::read_link(existing)
            .map_err(|e| format!("cannot read symlink `{}`: {e}", existing.display()))?;
        let next = if link_target.is_absolute() {
            normalize_lexical(&link_target)
        } else {
            let parent = existing.parent().unwrap_or_else(|| Path::new("/"));
            let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            normalize_lexical(&canon_parent.join(link_target))
        };
        resolve_with_symlinks(&next, depth + 1)?
    } else {
        existing.to_path_buf()
    };

    for seg in tail.into_iter().rev() {
        resolved.push(seg);
    }
    Ok(normalize_lexical(&resolved))
}

/// Expands a leading `$TMPDIR` or `${TMPDIR}` path token against `tmpdir` (bare or followed by
/// a path separator), leaving other prefixes such as `$TMPDIR_OTHER` or non-leading occurrences
/// untouched. All downstream lexical normalization, symlink resolution, and confinement checks
/// still run on the expanded path.
pub(super) fn expand_leading_tmpdir(raw: &str, tmpdir: Option<&Path>) -> PathBuf {
    let Some(base) = tmpdir.filter(|p| !p.as_os_str().is_empty()) else {
        return PathBuf::from(raw);
    };
    let rest_opt = if raw == "$TMPDIR" || raw == "${TMPDIR}" {
        Some("")
    } else {
        raw.strip_prefix("$TMPDIR/")
            .or_else(|| raw.strip_prefix("${TMPDIR}/"))
            .or_else(|| raw.strip_prefix("$TMPDIR\\"))
            .or_else(|| raw.strip_prefix("${TMPDIR}\\"))
    };
    let Some(rest) = rest_opt else {
        return PathBuf::from(raw);
    };
    let trimmed = rest.trim_start_matches(['/', '\\']);
    if trimmed.is_empty() {
        base.to_path_buf()
    } else {
        base.join(trimmed)
    }
}

/// Resolves `raw` relative to `workspace_root` and enforces confinement within
/// `workspace_root` or `extra_roots` (resolving symlinks, including dangling symlinks,
/// on the longest existing ancestor). Expands a leading `$TMPDIR` / `${TMPDIR}` before
/// confinement validation.
pub fn resolve_confined_path(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    raw: &str,
) -> std::result::Result<PathBuf, String> {
    let env_tmpdir = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let ws_tmp = workspace_root.join(".carnot").join("tmp");
            ws_tmp.is_dir().then_some(ws_tmp)
        });
    resolve_confined_path_with_tmpdir(workspace_root, extra_roots, raw, env_tmpdir.as_deref())
}

pub(super) fn resolve_confined_path_with_tmpdir(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    raw: &str,
    tmpdir: Option<&Path>,
) -> std::result::Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("invalid empty or NUL path".into());
    }
    let expanded = expand_leading_tmpdir(raw, tmpdir);
    if expanded.to_string_lossy().contains('\0') {
        return Err("invalid empty or NUL path".into());
    }
    let ws_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
    let mut allowed_roots = vec![ws_canon.clone()];
    for r in extra_roots {
        allowed_roots.push(fs::canonicalize(r).unwrap_or_else(|_| normalize_lexical(r)));
    }

    let candidate = if expanded.is_absolute() {
        normalize_lexical(&expanded)
    } else {
        normalize_lexical(&ws_canon.join(&expanded))
    };

    let resolved = resolve_with_symlinks(&candidate, 0)?;

    if allowed_roots.iter().any(|root| resolved.starts_with(root)) {
        Ok(resolved)
    } else {
        Err(format!(
            "path `{raw}` resolves to `{}` outside allowed workspace root `{}`",
            resolved.display(),
            ws_canon.display()
        ))
    }
}

pub(super) fn effect_key_path(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    input: &Value,
) -> Option<PathBuf> {
    let raw = input.get("file_path").and_then(Value::as_str)?;
    let resolved = resolve_confined_path(workspace_root, extra_roots, raw).ok()?;
    // On case-insensitive filesystems (macOS APFS / Windows), fold ASCII case so `Foo.rs` and `foo.rs` conflict.
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        Some(PathBuf::from(
            resolved.to_string_lossy().to_ascii_lowercase(),
        ))
    } else {
        Some(resolved)
    }
}

/// Maximum file size `Edit` / `Write` will load into memory (guards against OOM & non-regular files).
pub(super) const MAX_EDITABLE_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// Verifies `path` is a regular file within `MAX_EDITABLE_FILE_BYTES` (prevents FIFO hangs & OOM).
pub(super) fn validate_regular_file_for_read(path: &Path) -> std::result::Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("Cannot stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "Refusing to read non-regular file `{}`",
            path.display()
        ));
    }
    if meta.len() > MAX_EDITABLE_FILE_BYTES {
        return Err(format!(
            "Refusing to load `{}` ({} bytes exceeds {} byte edit safety limit)",
            path.display(),
            meta.len(),
            MAX_EDITABLE_FILE_BYTES
        ));
    }
    Ok(())
}

/// Enforces the same `.git` read-only invariant as `carnot-sandbox` for in-process `Edit`/`Write`
/// tools so hooks (`core.hooksPath`, `.git/hooks/*`) and `.git/config` cannot be modified.
pub(super) fn reject_protected_git_write(
    workspace_root: &Path,
    resolved_target: &Path,
) -> std::result::Result<(), String> {
    let is_dot_git = |c: std::path::Component<'_>| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case(".git"))
    };
    let ws_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
    if let Ok(rel) = resolved_target.strip_prefix(&ws_canon)
        && rel.components().any(is_dot_git)
    {
        return Err(format!(
            "refusing to write inside protected `.git` metadata path `{}`",
            resolved_target.display()
        ));
    }
    if resolved_target.components().any(is_dot_git) {
        return Err(format!(
            "refusing to write inside protected `.git` metadata path `{}`",
            resolved_target.display()
        ));
    }
    Ok(())
}

/// Symlink-safe, permission-preserving atomic write with temp cleanup on failure.
pub(super) fn atomic_write_confined(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    path: &Path,
    content: &str,
) -> std::result::Result<(), String> {
    // If `path` already exists and is a symlink, resolve its final target and re-check confinement!
    let target = if path.symlink_metadata().is_ok() {
        let canon = fs::canonicalize(path)
            .map_err(|e| format!("cannot resolve {}: {e}", path.display()))?;
        resolve_confined_path(workspace_root, extra_roots, &canon.to_string_lossy())?
    } else {
        path.to_path_buf()
    };
    reject_protected_git_write(workspace_root, &target)?;

    let existing_perms = fs::metadata(&target).ok().map(|m| m.permissions());

    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }

    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = target.with_file_name(format!(".{file_name}.carnot-tmp-{}", uuid::Uuid::new_v4()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
        if let Some(perms) = existing_perms {
            fs::set_permissions(&tmp, perms)?;
        }
        fs::rename(&tmp, &target)?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("atomic write {}: {e}", target.display()));
    }
    Ok(())
}

/// Atomic byte write (`tmp + sync_all + rename`) preserving permissions (used by CAS undo).
pub(crate) fn atomic_write_raw_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let existing_perms = fs::metadata(target).ok().map(|m| m.permissions());
    let tmp = parent.join(format!(".carnot-undo-{}.tmp", uuid::Uuid::new_v4()));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Some(p) = existing_perms {
        let _ = fs::set_permissions(&tmp, p);
    }
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}
