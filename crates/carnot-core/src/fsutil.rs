//! Filesystem primitives shared across crates: lexical paths, image sniffing, atomic writes and
//! advisory file locks.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

/// Resolves `.` and `..` components without touching the filesystem.
pub fn normalize_lexical(path: &Path) -> PathBuf {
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

/// Raster image MIME type detected from magic bytes (PNG, JPEG, GIF87a/89a, WebP).
/// SVG stays plain UTF-8 text so models can inspect and edit it directly.
pub fn image_mime_from_magic(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xFF\xD8\xFF") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Raster image MIME type for a file extension, case-insensitively.
pub fn image_mime_from_ext(ext: &str) -> Option<&'static str> {
    match ext.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

/// Raster image MIME type of a file: its magic bytes win, its extension is the fallback.
pub fn image_mime_for_path(path: &Path, bytes: &[u8]) -> Option<&'static str> {
    image_mime_from_magic(bytes).or_else(|| {
        path.extension()
            .and_then(|e| e.to_str())
            .and_then(image_mime_from_ext)
    })
}

/// Permissions an [`atomic_write`] gives the file it installs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileMode {
    /// Owner-only (`0o600` on Unix) whatever the previous file allowed: credentials and tokens.
    Private,
    /// The permissions of the file being replaced, or the process default for a new file.
    PreserveExisting,
}

/// How far an [`atomic_write`] pushes the bytes toward the storage device before the rename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// No flush: for content the reader verifies and can rewrite.
    None,
    /// [`crate::fast_fsync`]: survives a process or OS crash; a failed flush aborts the write.
    Fast,
    /// `File::sync_all` (the full drive barrier on Apple), best effort so filesystems that
    /// reject the barrier still take the write.
    Full,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_sibling(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    // The stem is clipped so a name near the 255-byte limit still leaves room for the suffix.
    path.with_file_name(format!(
        ".{}.{}.{nanos}.{seq}.tmp",
        crate::clip_utf8(&name, 96),
        std::process::id()
    ))
}

/// Replaces `path` with `bytes` through a sibling temp file and a rename, so readers see the old
/// content or the new one, never a partial write. The temp file is removed on failure. The parent
/// directory must exist.
pub fn atomic_write(
    path: &Path,
    bytes: &[u8],
    mode: FileMode,
    durability: Durability,
) -> io::Result<()> {
    let existing_perms = match mode {
        FileMode::PreserveExisting => fs::metadata(path).ok().map(|m| m.permissions()),
        FileMode::Private => None,
    };
    let tmp = temp_sibling(path);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    if mode == FileMode::Private || existing_perms.is_some() {
        // Create owner-only while writing so replacing a private file never briefly exposes
        // content under a wider umask; `PreserveExisting` restores the target mode before rename.
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    // Open before installing cleanup so an `AlreadyExists` error never removes someone else's file.
    let mut file = opts.open(&tmp)?;
    let written = (|| {
        file.write_all(bytes)?;
        match durability {
            Durability::None => {}
            Durability::Fast => crate::fast_fsync(&file)?,
            Durability::Full => {
                let _ = file.sync_all();
            }
        }
        drop(file);
        if let Some(perms) = existing_perms {
            fs::set_permissions(&tmp, perms)?;
        }
        fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

/// Advisory lock on a lockfile (exclusive or shared), released when the guard drops.
#[derive(Debug)]
pub struct FileLock {
    file: File,
}

impl FileLock {
    fn open_lockfile(lock_path: &Path) -> io::Result<File> {
        if let Ok(meta) = fs::symlink_metadata(lock_path)
            && meta.file_type().is_symlink()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing to lock symlink",
            ));
        }
        let mut opts = OpenOptions::new();
        opts.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(lock_path)
    }

    /// Opens (creating it owner-only if missing) and exclusively locks `lock_path`, blocking
    /// until the lock is free. The parent directory must exist.
    pub fn acquire(lock_path: &Path) -> io::Result<Self> {
        let file = Self::open_lockfile(lock_path)?;
        file.lock()?;
        Ok(Self { file })
    }

    /// Opens (creating it owner-only if missing) and takes a shared lock on `lock_path`,
    /// blocking while an exclusive holder owns it. The parent directory must exist.
    pub fn acquire_shared(lock_path: &Path) -> io::Result<Self> {
        let file = Self::open_lockfile(lock_path)?;
        file.lock_shared()?;
        Ok(Self { file })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Opens (or creates) a private (`0o600`) regular file `file_name` inside `parent_dir` (and
/// optional private `0o700` subdirectory `sub_dir`) without following symlinks on `sub_dir` or
/// `file_name`, verifying owner UID, regular file type, and non-shared write permissions on Unix.
pub fn open_private_nofollow(
    parent_dir: &Path,
    sub_dir: Option<&str>,
    file_name: &str,
) -> io::Result<File> {
    if file_name.is_empty()
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name == "."
        || file_name == ".."
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid lock file name",
        ));
    }
    if let Some(sub) = sub_dir
        && (sub.is_empty() || sub.contains('/') || sub.contains('\\') || sub == "." || sub == "..")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid lock subdirectory name",
        ));
    }

    #[cfg(unix)]
    {
        use rustix::fs::{CWD, Mode, OFlags, fstat, mkdirat, openat};
        use std::os::unix::fs::MetadataExt as _;

        let parent_fd = openat(
            CWD,
            parent_dir,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(io::Error::from)?;

        let my_uid = rustix::process::getuid().as_raw();
        let dir_fd = if let Some(sub) = sub_dir {
            match mkdirat(&parent_fd, sub, Mode::RWXU) {
                Ok(()) | Err(rustix::io::Errno::EXIST) => {}
                Err(e) => return Err(io::Error::from(e)),
            }
            let fd = openat(
                &parent_fd,
                sub,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(io::Error::from)?;
            let st = fstat(&fd).map_err(io::Error::from)?;
            if st.st_uid != my_uid || (st.st_mode & 0o022) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("private directory `{sub}` has unsafe ownership or permissions"),
                ));
            }
            fd
        } else {
            parent_fd
        };

        let file_fd = openat(
            &dir_fd,
            file_name,
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )
        .map_err(io::Error::from)?;
        let file = File::from(file_fd);
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{file_name}` is not a regular file"),
            ));
        }
        if meta.uid() != my_uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("`{file_name}` is not owned by current user"),
            ));
        }
        Ok(file)
    }

    #[cfg(not(unix))]
    {
        let canon_parent = fs::canonicalize(parent_dir)?;
        let dir = match sub_dir {
            Some(sub) => {
                let d = canon_parent.join(sub);
                if let Ok(meta) = fs::symlink_metadata(&d)
                    && (meta.file_type().is_symlink() || !meta.file_type().is_dir())
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("`{sub}` is not a real directory"),
                    ));
                }
                if !d.exists() {
                    fs::create_dir(&d)?;
                }
                let canon_d = fs::canonicalize(&d)?;
                if canon_d.parent() != Some(canon_parent.as_path()) {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("`{sub}` resolves outside `{}`", canon_parent.display()),
                    ));
                }
                canon_d
            }
            None => canon_parent,
        };
        let path = dir.join(file_name);
        if let Ok(meta) = fs::symlink_metadata(&path)
            && (meta.file_type().is_symlink() || !meta.file_type().is_file())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{file_name}` is not a regular file"),
            ));
        }
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            // `FILE_FLAG_OPEN_REPARSE_POINT` prevents following a final-component symlink/reparse
            // point so the handle check below inspects the entry itself.
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
        let file = opts.open(&path)?;
        // Verify on the opened handle itself (never by re-statting the path) that it is a real
        // regular file and not a reparse point / symlink.
        let handle_meta = file.metadata()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt as _;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            if (handle_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("`{file_name}` is a reparse point"),
                ));
            }
        }
        if handle_meta.file_type().is_symlink() || !handle_meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{file_name}` is not a regular file"),
            ));
        }
        Ok(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "carnot-core-{tag}-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn normalize_lexical_folds_dot_segments() {
        assert_eq!(
            normalize_lexical(Path::new("/ws/a/./b/../c")),
            PathBuf::from("/ws/a/c")
        );
        assert_eq!(normalize_lexical(Path::new("/../x")), PathBuf::from("/x"));
    }

    #[test]
    fn image_mime_prefers_magic_bytes_over_extension() {
        let png = b"\x89PNG\r\n\x1a\n....";
        assert_eq!(
            image_mime_for_path(Path::new("x.jpg"), png),
            Some("image/png")
        );
        assert_eq!(
            image_mime_for_path(Path::new("x.JPEG"), b"??"),
            Some("image/jpeg")
        );
        assert_eq!(image_mime_for_path(Path::new("x.txt"), b"hello"), None);
        assert_eq!(
            image_mime_from_magic(b"RIFF\0\0\0\0WEBPVP8 "),
            Some("image/webp")
        );
        assert_eq!(image_mime_from_ext("svg"), None);
    }

    #[test]
    fn atomic_write_replaces_content_and_leaves_no_temp_file() {
        let dir = scratch_dir("atomic");
        let target = dir.join("state.json");
        atomic_write(&target, b"one", FileMode::Private, Durability::Fast).expect("first write");
        atomic_write(&target, b"two", FileMode::Private, Durability::None).expect("second write");
        assert_eq!(fs::read(&target).expect("read back"), b"two");
        let names: Vec<_> = fs::read_dir(&dir)
            .expect("list")
            .map(|e| e.expect("entry").file_name())
            .collect();
        assert_eq!(names, ["state.json"], "no temp file may remain");

        let missing = dir.join("absent").join("x");
        assert!(atomic_write(&missing, b"x", FileMode::Private, Durability::None).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_applies_private_or_existing_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| fs::metadata(p).expect("stat").permissions().mode() & 0o777;
        let dir = scratch_dir("perms");

        let secret = dir.join("auth.json");
        fs::write(&secret, "old").expect("seed");
        fs::set_permissions(&secret, fs::Permissions::from_mode(0o644)).expect("chmod");
        atomic_write(&secret, b"new", FileMode::Private, Durability::Full).expect("private");
        assert_eq!(mode(&secret), 0o600, "private mode replaces a wider one");

        let script = dir.join("run.sh");
        fs::write(&script, "old").expect("seed");
        fs::set_permissions(&script, fs::Permissions::from_mode(0o750)).expect("chmod");
        atomic_write(
            &script,
            b"new",
            FileMode::PreserveExisting,
            Durability::Fast,
        )
        .expect("preserve");
        assert_eq!(mode(&script), 0o750, "the executable bit survives");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_lock_excludes_a_second_holder_until_dropped() {
        let dir = scratch_dir("lock");
        let path = dir.join("auth.json.lock");
        let held = FileLock::acquire(&path).expect("first lock");
        let probe = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("open lockfile");
        assert!(probe.try_lock().is_err(), "lock must be held");
        drop(held);
        assert!(probe.try_lock().is_ok(), "lock must be released on drop");
        let _ = fs::remove_dir_all(&dir);
    }
}
