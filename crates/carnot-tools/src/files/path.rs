//! Workspace path confinement, magic-byte image detection, and atomic permission-preserving writes.

use carnot_core::Result;
use carnot_sandbox::WorkspaceDenyPolicy;
use serde_json::Value;
use std::fs;
use std::io::{Read as _, Write};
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

/// Resolves `raw` relative to `workspace_root` and enforces confinement within
/// `workspace_root` or `extra_roots` (resolving symlinks, including dangling symlinks,
/// on the longest existing ancestor).
pub fn resolve_confined_path(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    raw: &str,
) -> std::result::Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("invalid empty or NUL path".into());
    }
    let ws_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
    let mut allowed_roots = vec![ws_canon.clone()];
    for r in extra_roots {
        allowed_roots.push(fs::canonicalize(r).unwrap_or_else(|_| normalize_lexical(r)));
    }

    let candidate = {
        let p = Path::new(raw);
        if p.is_absolute() {
            normalize_lexical(p)
        } else {
            normalize_lexical(&ws_canon.join(p))
        }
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

/// Enforces opt-in `deny_workspace_paths` on both the lexical workspace-relative path and the
/// symlink-resolved canonical target so symlinks and case-variant aliases cannot bypass denies.
pub(crate) fn reject_denied_workspace_path(
    workspace_root: &Path,
    deny: &WorkspaceDenyPolicy,
    raw_path: &str,
    resolved_target: &Path,
) -> std::result::Result<(), String> {
    if let Some(err) = deny.compile_error() {
        return Err(format!(
            "workspace deny policy failed to compile ({err}); failing closed"
        ));
    }
    if deny.is_empty() {
        return Ok(());
    }
    let is_dir = resolved_target.is_dir();
    if let Some(pat) = deny.matching_deny_pattern(workspace_root, resolved_target, is_dir)? {
        return Err(format!(
            "access to `{raw_path}` is denied by workspace deny policy (`{pat}`)"
        ));
    }
    let ws_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| normalize_lexical(workspace_root));
    let lexical = {
        let p = Path::new(raw_path);
        if p.is_absolute() {
            normalize_lexical(p)
        } else {
            normalize_lexical(&ws_canon.join(p))
        }
    };
    if let Some(pat) = deny.matching_deny_pattern(&ws_canon, &lexical, is_dir)? {
        return Err(format!(
            "access to `{raw_path}` is denied by workspace deny policy (`{pat}`)"
        ));
    }
    Ok(())
}

/// Opens a regular file strictly confined inside `workspace_root` and allowed by `deny`,
/// preventing symlink-swap races and FIFO hangs, then reads at most `max_bytes` of UTF-8 text
/// from that same open descriptor.
pub fn read_confined_utf8_bounded(
    workspace_root: &Path,
    deny: &WorkspaceDenyPolicy,
    raw_path: &str,
    max_bytes: u64,
) -> Option<(PathBuf, String)> {
    let path = resolve_confined_path(workspace_root, &[], raw_path).ok()?;
    reject_denied_workspace_path(workspace_root, deny, raw_path, &path).ok()?;
    let ws_canon = fs::canonicalize(workspace_root).ok()?;
    let rel = path.strip_prefix(&ws_canon).ok()?;

    let file = open_confined_nofollow(&ws_canon, &path, rel)?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > max_bytes {
        return None;
    }

    let cap = usize::try_from(meta.len()).unwrap_or(0).min(64 * 1024);
    let mut bytes = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if (bytes.len() as u64) > max_bytes || bytes[..bytes.len().min(8_192)].contains(&0) {
        return None;
    }
    String::from_utf8(bytes).ok().map(|text| (path, text))
}

#[cfg(target_vendor = "apple")]
fn open_confined_nofollow(_ws_canon: &Path, path: &Path, rel: &Path) -> Option<fs::File> {
    use rustix::fs::{Mode, OFlags, open};

    if rel.as_os_str().is_empty() || rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return None;
    }
    // `O_NOFOLLOW_ANY` rejects symlinks in EVERY path component from `/` to leaf in one syscall,
    // without requiring read permission on execute-only (`0111`) ancestor directories.
    // `NONBLOCK` ensures a concurrently swapped FIFO cannot stall the open before `is_file()`.
    let fd = open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW_ANY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    Some(fs::File::from(fd))
}

#[cfg(all(unix, not(target_vendor = "apple")))]
fn open_confined_nofollow(ws_canon: &Path, _path: &Path, rel: &Path) -> Option<fs::File> {
    use rustix::fs::{Mode, OFlags, open, openat};

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    let dir_flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
    let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;

    let mut ws_comps = Vec::new();
    let mut saw_root = false;
    for c in ws_canon.components() {
        match c {
            Component::RootDir => saw_root = true,
            Component::Normal(seg) => ws_comps.push(seg),
            _ => return None,
        }
    }
    if !saw_root {
        return None;
    }

    let mut rel_comps = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(seg) => rel_comps.push(seg),
            _ => return None,
        }
    }
    let (leaf, rel_parents) = rel_comps.split_last()?;

    // Walk from `/` with `O_NOFOLLOW` (and `O_PATH` where supported, allowing execute-only `0111`
    // ancestors) across every component of `ws_canon` and `rel` so no symlink swap can redirect.
    let mut dir_fd = open(Path::new("/"), dir_flags, Mode::empty()).ok()?;
    for seg in ws_comps.into_iter().chain(rel_parents.iter().copied()) {
        dir_fd = openat(&dir_fd, seg, dir_flags, Mode::empty()).ok()?;
    }
    // `NONBLOCK` ensures a concurrently swapped FIFO cannot stall the open before `is_file()`.
    let fd = openat(
        &dir_fd,
        *leaf,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    Some(fs::File::from(fd))
}

#[cfg(windows)]
fn open_confined_nofollow(ws_canon: &Path, path: &Path, rel: &Path) -> Option<fs::File> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    // `FILE_LIST_DIRECTORY` (`FILE_READ_DATA`) ensures MS-FSA enforces `share_mode` (unlike
    // `FILE_READ_ATTRIBUTES` alone), so omitting `FILE_SHARE_DELETE` blocks concurrent renames.
    const FILE_LIST_DIRECTORY: u32 = 0x0001;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_SHARE_READ: u32 = 0x0001;
    const FILE_SHARE_WRITE: u32 = 0x0002;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let mut comps = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(seg) => comps.push(seg),
            _ => return None,
        }
    }
    let (leaf, parents) = comps.split_last()?;

    let open_pinned_dir = |dir: &Path| -> Option<fs::File> {
        let h = fs::OpenOptions::new()
            .access_mode(FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(dir)
            .ok()?;
        let m = h.metadata().ok()?;
        if !m.is_dir() || (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return None;
        }
        Some(h)
    };

    let mut pinned = Vec::with_capacity(parents.len() + 1);
    let mut cur = ws_canon.to_path_buf();
    pinned.push(open_pinned_dir(&cur)?);
    for parent in parents {
        cur.push(parent);
        pinned.push(open_pinned_dir(&cur)?);
    }
    cur.push(leaf);
    let file = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&cur)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
        return None;
    }
    if fs::canonicalize(&cur).ok().as_deref() != Some(path) {
        return None;
    }
    drop(pinned);
    Some(file)
}

#[cfg(not(any(unix, windows)))]
fn open_confined_nofollow(ws_canon: &Path, path: &Path, rel: &Path) -> Option<fs::File> {
    let mut comps = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(seg) => comps.push(seg),
            _ => return None,
        }
    }
    let (leaf, parents) = comps.split_last()?;
    let mut cur = ws_canon.to_path_buf();
    for parent in parents {
        cur.push(parent);
        if !fs::symlink_metadata(&cur).ok()?.file_type().is_dir() {
            return None;
        }
    }
    cur.push(leaf);
    if !fs::symlink_metadata(&cur).ok()?.file_type().is_file() {
        return None;
    }
    let file = fs::File::open(&cur).ok()?;
    if fs::canonicalize(&cur).ok().as_deref() != Some(path) {
        return None;
    }
    Some(file)
}

/// Symlink-safe, permission-preserving atomic write with temp cleanup on failure.
pub(super) fn atomic_write_confined(
    workspace_root: &Path,
    extra_roots: &[PathBuf],
    deny: &WorkspaceDenyPolicy,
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
    reject_denied_workspace_path(workspace_root, deny, &path.to_string_lossy(), &target)?;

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
        carnot_core::fast_fsync(&f)?;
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

/// Atomic byte write (`tmp + fsync + rename`) preserving permissions (used by CAS undo).
pub(crate) fn atomic_write_raw_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let existing_perms = fs::metadata(target).ok().map(|m| m.permissions());
    let tmp = parent.join(format!(".carnot-undo-{}.tmp", uuid::Uuid::new_v4()));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        carnot_core::fast_fsync(&f)?;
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
