use carnot_core::fsutil::{Durability, FileLock, FileMode, atomic_write};
use carnot_core::{CarnotError, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, SystemTime};

/// How long a spilled blob is kept. Blobs are raw tool output that may hold secrets, and a
/// session only reads back what it spilled recently.
pub const CAS_RETENTION: Duration = Duration::from_secs(7 * 24 * 3600);

/// Metadata for an immutable text blob stored under `.carnot/h/<blake3>.log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasHandle {
    /// Full 64-char hex BLAKE3 digest (256-bit, collision-free).
    pub hash: String,
    /// Absolute path on disk (readable via `Read{offset,limit}` or `Bash rg`).
    pub path: PathBuf,
    /// Relative display path inside workspace (`.carnot/h/<hash>.log`).
    pub rel_path: String,
    pub bytes: usize,
    pub lines: usize,
}

#[derive(Debug, Clone)]
struct CasLocation {
    root: PathBuf,
    display_prefix: String,
    is_fallback: bool,
}

/// Atomic, read-verified, 256-bit BLAKE3 file-handle store.
///
/// Initialization is lazy: `CasStore::open()` performs zero filesystem syscalls so clean
/// workspaces are never polluted with an empty `.carnot/` folder unless a spill actually occurs.
#[derive(Debug, Clone)]
pub struct CasStore {
    workspace_root: PathBuf,
    location: Arc<OnceLock<CasLocation>>,
    /// Serializes GC passes against concurrent `put_bytes` dedup refreshes in the same process.
    io_gate: Arc<RwLock<()>>,
}

impl CasStore {
    /// Deterministic temp fallback path for read-only / non-writable workspaces (zero syscalls).
    pub fn fallback_root(workspace_root: &Path) -> PathBuf {
        let ws_hash = blake3::hash(workspace_root.to_string_lossy().as_bytes())
            .to_hex()
            .to_string();
        std::env::temp_dir()
            .join(format!("carnot-cas-{}", &ws_hash[..12]))
            .join("h")
    }

    /// Creates a lazy `CasStore` handle bound to `workspace_root` (zero startup I/O).
    /// On first actual write or `root()` probe, initializes `.carnot/h/` (and `.git/info/exclude`)
    /// or falls back transparently to `$TMPDIR/carnot-cas-<hash>/h` if `workspace_root` is read-only.
    pub fn open(workspace_root: &Path) -> Result<Self> {
        Ok(Self {
            workspace_root: workspace_root.to_path_buf(),
            location: Arc::new(OnceLock::new()),
            io_gate: Arc::new(RwLock::new(())),
        })
    }

    fn resolve_location(&self) -> Result<&CasLocation> {
        if let Some(loc) = self.location.get() {
            return Ok(loc);
        }
        let local_parent = self.workspace_root.join(".carnot");
        let local_root = local_parent.join("h");
        let no_symlink = !is_symlink(&local_parent) && !is_symlink(&local_root);
        let already_existed = no_symlink && is_real_dir(&local_root);
        let probe_nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let probe = local_root.join(format!(
            ".carnot-probe-{}-{probe_nonce}",
            std::process::id()
        ));
        let local_ok = no_symlink
            && fs::create_dir_all(&local_root).is_ok()
            && is_real_dir(&local_parent)
            && is_real_dir(&local_root)
            && fs::File::create(&probe)
                .map(|_| {
                    let _ = fs::remove_file(&probe);
                })
                .is_ok();
        let computed = if local_ok {
            ensure_git_exclude(&self.workspace_root);
            if already_existed {
                // Lazy one-shot hygiene so `.carnot/h/` never grows unbounded.
                let _guard = self
                    .io_gate
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                gc_dir_older_than(&local_root, CAS_RETENTION, false);
            }
            CasLocation {
                root: local_root,
                display_prefix: ".carnot/h".to_string(),
                is_fallback: false,
            }
        } else {
            let fallback_root = Self::fallback_root(&self.workspace_root);
            let fb_existed = is_real_dir(&fallback_root);
            fs::create_dir_all(&fallback_root)?;
            if fb_existed {
                let _guard = self
                    .io_gate
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                gc_dir_older_than(&fallback_root, CAS_RETENTION, true);
            }
            let display_prefix = fallback_root.to_string_lossy().to_string();
            CasLocation {
                root: fallback_root,
                display_prefix,
                is_fallback: true,
            }
        };
        let _ = self.location.set(computed);
        Ok(self.location.get().expect("cas location initialized"))
    }

    pub fn root(&self) -> &Path {
        self.resolve_location()
            .map_or_else(|_| self.workspace_root.as_path(), |l| l.root.as_path())
    }

    /// Stores raw bytes atomically (`tmp + rename`) under their full 256-bit BLAKE3 key.
    /// Supports both UTF-8 logs and arbitrary binary snapshots (used by atomic CAS Undo!).
    pub fn put_bytes(&self, bytes: &[u8]) -> Result<CasHandle> {
        let loc = self.resolve_location()?;
        let hash = blake3::hash(bytes).to_hex().to_string();
        let file_name = format!("{hash}.log");
        let path = loc.root.join(&file_name);
        let rel_path = format!("{}/{file_name}", loc.display_prefix);
        #[expect(
            clippy::naive_bytecount,
            reason = "LLVM auto-vectorizes in release; avoids extra crate dependency"
        )]
        let lines = bytes.iter().filter(|&&b| b == b'\n').count()
            + usize::from(!bytes.is_empty() && !bytes.ends_with(b"\n"));

        // Hold the shared in-process and cross-process CAS locks while verifying/refreshing or
        // installing the blob so concurrent GC can never unlink a blob we just reused or wrote.
        let _inproc = self
            .io_gate
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _cross = FileLock::acquire_shared(&loc.root.join(".cas.lock"))?;

        // Dedup only on a verified digest: a truncated, torn or tampered blob of the right
        // length must be replaced, or a later verified read (Undo) would fail.
        if let Ok(mut existing) = open_for_mtime_refresh(&path)
            && existing
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64)
            && file_has_digest(&mut existing, &hash)
        {
            // Refresh mtime so the age-based GC never prunes a blob that is still being produced.
            let _ = existing.set_modified(SystemTime::now());
            return Ok(CasHandle {
                hash,
                path,
                rel_path,
                bytes: bytes.len(),
                lines,
            });
        }

        // No fsync: a blob lost on power failure fails verification on read and is rewritten on the
        // next put, so a disk barrier per spill buys nothing. The rename also atomically replaces
        // a corrupt blob without a window where readers see no file.
        atomic_write(&path, bytes, FileMode::PreserveExisting, Durability::None)?;

        Ok(CasHandle {
            hash,
            path,
            rel_path,
            bytes: bytes.len(),
            lines,
        })
    }

    /// Stores UTF-8 text atomically (`tmp + rename`) under its full 256-bit BLAKE3 key.
    pub fn put_text(&self, text: &str) -> Result<CasHandle> {
        let mut h = self.put_bytes(text.as_bytes())?;
        h.lines = text.lines().count();
        Ok(h)
    }

    /// Reads back raw bytes and verifies their 256-bit BLAKE3 digest.
    pub fn get_bytes_verified(&self, hash: &str) -> Result<Vec<u8>> {
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CarnotError::Session(format!(
                "invalid CAS hash key (expected 64 hex chars): {hash}"
            )));
        }
        let loc = self.resolve_location()?;
        let path = loc.root.join(format!("{hash}.log"));
        let raw = fs::read(&path)?;
        let actual = blake3::hash(&raw).to_hex().to_string();
        if actual != hash {
            return Err(CarnotError::Session(format!(
                "CAS integrity mismatch for {hash}: got {actual}"
            )));
        }
        Ok(raw)
    }

    /// Reads back a UTF-8 blob and verifies its 256-bit BLAKE3 digest.
    pub fn get_verified(&self, hash: &str) -> Result<String> {
        let raw = self.get_bytes_verified(hash)?;
        String::from_utf8(raw).map_err(|e| CarnotError::Session(format!("CAS non-UTF8 blob: {e}")))
    }

    /// Removes handle blobs older than `max_age` (hygiene for logs that may contain secrets).
    /// A store that has not spilled yet is not created: its workspace directory and its temp
    /// fallback are pruned only where real, non-symlink directories already exist.
    pub fn gc_older_than(&self, max_age: Duration) -> Result<usize> {
        let _inproc = self
            .io_gate
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dirs = match self.location.get() {
            Some(loc) => vec![(loc.root.clone(), loc.is_fallback)],
            None => vec![
                (self.workspace_root.join(".carnot").join("h"), false),
                (Self::fallback_root(&self.workspace_root), true),
            ],
        };
        let mut removed = 0;
        for (dir, is_fallback) in &dirs {
            removed += gc_dir_older_than(dir, max_age, *is_fallback);
        }
        Ok(removed)
    }

    /// Removes the blobs that outlived [`CAS_RETENTION`]: the maintenance pass a session runs
    /// at start, since one that never spills would otherwise never prune.
    pub fn gc_expired(&self) -> Result<usize> {
        self.gc_older_than(CAS_RETENTION)
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }
}

/// Opens a blob so its mtime can be set: Windows needs `FILE_WRITE_ATTRIBUTES`, which a
/// read-only handle lacks.
fn open_for_mtime_refresh(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(windows)]
    {
        OpenOptions::new().read(true).write(true).open(path)
    }
    #[cfg(not(windows))]
    {
        fs::File::open(path)
    }
}

fn file_has_digest(file: &mut fs::File, hash: &str) -> bool {
    let mut hasher = blake3::Hasher::new();
    std::io::copy(file, &mut hasher).is_ok() && hasher.finalize().to_hex().as_str() == hash
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir())
}

fn is_lowercase_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Only Carnot-owned CAS blob filenames (`<64-hex>.log`) and their interrupted `atomic_write`
/// temp siblings (`<.<64-hex>.log.<pid>.<nanos>.<seq>.tmp>`) are eligible for GC deletion.
fn is_cas_owned_file_name(name: &str) -> bool {
    if let Some(stem) = name.strip_suffix(".log") {
        return is_lowercase_hex64(stem);
    }
    if let Some(rest) = name.strip_prefix('.').and_then(|s| s.strip_suffix(".tmp"))
        && let Some((hash, _)) = rest.split_once(".log.")
    {
        return is_lowercase_hex64(hash);
    }
    false
}

/// Confined, symlink-safe GC for `<parent>/h` coordinated with `put_bytes` via `.cas.lock`.
#[cfg(unix)]
fn gc_dir_older_than(dir: &Path, max_age: Duration, require_uid_match: bool) -> usize {
    use rustix::fs::{AtFlags, CWD, Dir, FileType, Mode, OFlags, fstat, openat, statat, unlinkat};

    let Some(parent) = dir.parent() else {
        return 0;
    };
    let Some(leaf) = dir.file_name() else {
        return 0;
    };
    let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW;
    let Ok(parent_fd) = openat(CWD, parent, dir_flags, Mode::empty()) else {
        return 0;
    };
    let Ok(h_fd) = openat(&parent_fd, leaf, dir_flags, Mode::empty()) else {
        return 0;
    };
    if require_uid_match {
        let my_uid = rustix::process::geteuid().as_raw();
        let Ok(pst) = fstat(&parent_fd) else {
            return 0;
        };
        let Ok(hst) = fstat(&h_fd) else {
            return 0;
        };
        if pst.st_uid != my_uid || hst.st_uid != my_uid {
            return 0;
        }
    }

    // Exclusive cross-process lock opened relative to the pinned `h_fd` with `O_NOFOLLOW`.
    let Ok(lock_fd) = openat(
        &h_fd,
        ".cas.lock",
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW,
        Mode::from_raw_mode(0o600),
    ) else {
        return 0;
    };
    let lock_file = fs::File::from(lock_fd);
    if lock_file.lock().is_err() {
        return 0;
    }

    let now = SystemTime::now();
    let mut removed = 0usize;
    let Ok(mut entries) = Dir::read_from(&h_fd) else {
        let _ = lock_file.unlock();
        return 0;
    };
    let mut candidates: Vec<String> = Vec::new();
    while let Some(Ok(entry)) = entries.next() {
        let Ok(name) = entry.file_name().to_str() else {
            continue;
        };
        if is_cas_owned_file_name(name) {
            candidates.push(name.to_string());
        }
    }
    drop(entries);

    for name in candidates {
        let Ok(st) = statat(&h_fd, name.as_str(), AtFlags::SYMLINK_NOFOLLOW) else {
            continue;
        };
        if FileType::from_raw_mode(st.st_mode) != FileType::RegularFile {
            continue;
        }
        let Ok(secs) = u64::try_from(st.st_mtime) else {
            continue;
        };
        let nanos = u32::try_from(st.st_mtime_nsec).unwrap_or(0);
        let modified = SystemTime::UNIX_EPOCH + Duration::new(secs, nanos);
        if let Ok(age) = now.duration_since(modified)
            && age > max_age
            && unlinkat(&h_fd, name.as_str(), AtFlags::empty()).is_ok()
        {
            removed += 1;
        }
    }
    let _ = lock_file.unlock();
    removed
}

#[cfg(windows)]
fn gc_dir_older_than(dir: &Path, max_age: Duration, _require_uid_match: bool) -> usize {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    const FILE_LIST_DIRECTORY: u32 = 0x0001;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_SHARE_READ: u32 = 0x0001;
    const FILE_SHARE_WRITE: u32 = 0x0002;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let open_pinned_dir = |p: &Path| -> Option<fs::File> {
        let h = OpenOptions::new()
            .access_mode(FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(p)
            .ok()?;
        let m = h.metadata().ok()?;
        if !m.is_dir() || (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return None;
        }
        Some(h)
    };

    let Some(parent) = dir.parent() else {
        return 0;
    };
    // Pin both `<parent>` and `<parent>/h` without `FILE_SHARE_DELETE` so neither can be renamed
    // or swapped for a directory junction during the GC scan and unlink pass.
    let Some(_pinned_parent) = open_pinned_dir(parent) else {
        return 0;
    };
    let Some(_pinned_dir) = open_pinned_dir(dir) else {
        return 0;
    };
    let Ok(_cross) = FileLock::acquire(&dir.join(".cas.lock")) else {
        return 0;
    };
    let Ok(read_dir) = fs::read_dir(dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for entry in read_dir.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !is_cas_owned_file_name(name) {
            continue;
        }
        let path = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&path)
            && meta.file_type().is_file()
            && (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) == 0
            && let Ok(modified) = meta.modified()
            && let Ok(age) = now.duration_since(modified)
            && age > max_age
            && fs::remove_file(&path).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

#[cfg(not(any(unix, windows)))]
fn gc_dir_older_than(dir: &Path, max_age: Duration, _require_uid_match: bool) -> usize {
    let Some(parent) = dir.parent() else {
        return 0;
    };
    if !is_real_dir(parent) || !is_real_dir(dir) {
        return 0;
    }
    let Ok(_cross) = FileLock::acquire(&dir.join(".cas.lock")) else {
        return 0;
    };
    let Ok(read_dir) = fs::read_dir(dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for entry in read_dir.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !is_cas_owned_file_name(name) {
            continue;
        }
        let path = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&path)
            && meta.file_type().is_file()
            && let Ok(modified) = meta.modified()
            && let Ok(age) = now.duration_since(modified)
            && age > max_age
            && fs::remove_file(&path).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

/// Appends `.carnot/` to the repo's exact git exclude file in pure Rust (0 subprocesses!)
/// (handles normal repos, linked worktrees via `gitdir:` + `commondir`, and submodules).
fn ensure_git_exclude(workspace_root: &Path) {
    let Some(exclude) = resolve_git_exclude_path(workspace_root) else {
        return;
    };
    let existing = fs::read_to_string(&exclude).unwrap_or_default();
    if existing.lines().any(|l| l.trim() == ".carnot/") {
        return;
    }
    if let Some(parent) = exclude.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&exclude) {
        let prefix = if existing.is_empty() || existing.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        let _ = writeln!(f, "{prefix}.carnot/");
    }
}

fn resolve_git_exclude_path(start: &Path) -> Option<PathBuf> {
    let mut cur = start;
    loop {
        let dot_git = cur.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git.join("info").join("exclude"));
        }
        if dot_git.is_file() {
            let content = fs::read_to_string(&dot_git).ok()?;
            let gitdir_raw = content.trim().strip_prefix("gitdir:")?.trim();
            let gitdir = {
                let p = PathBuf::from(gitdir_raw);
                if p.is_absolute() { p } else { cur.join(p) }
            };
            let commondir_file = gitdir.join("commondir");
            let common = if commondir_file.is_file() {
                let rel = fs::read_to_string(&commondir_file).ok()?;
                let rel = rel.trim();
                let cp = PathBuf::from(rel);
                if cp.is_absolute() {
                    cp
                } else {
                    gitdir.join(cp)
                }
            } else {
                gitdir
            };
            return Some(common.join("info").join("exclude"));
        }
        cur = cur.parent()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_put_and_verified_read() {
        let dir = std::env::temp_dir().join(format!("carnot-cas-test-{}", uuid::Uuid::new_v4()));
        let store = CasStore::open(&dir).expect("open cas");
        let h = store.put_text("line1\nline2\n").expect("put");
        assert_eq!(h.hash.len(), 64);
        assert_eq!(h.lines, 2);
        let read_back = store.get_verified(&h.hash).expect("get");
        assert_eq!(read_back, "line1\nline2\n");

        // Corrupt the blob and confirm verification catches it.
        fs::write(&h.path, "tampered").expect("corrupt");
        assert!(store.get_verified(&h.hash).is_err());

        // Re-putting the original text heals the corrupted blob.
        let h2 = store.put_text("line1\nline2\n").expect("heal");
        assert_eq!(h2.hash, h.hash);
        assert_eq!(
            store.get_verified(&h2.hash).expect("healed"),
            "line1\nline2\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn put_repairs_same_size_corrupt_blob_by_atomic_replace() {
        let dir = std::env::temp_dir().join(format!("carnot-cas-same-{}", uuid::Uuid::new_v4()));
        let store = CasStore::open(&dir).expect("open cas");
        let snapshot = b"fn undo_me() {}\n";
        let h = store.put_bytes(snapshot).expect("put");

        // Same length, wrong content: a length-only dedup would keep it.
        let mut corrupt = snapshot.to_vec();
        corrupt[0] ^= 0xff;
        fs::write(&h.path, &corrupt).expect("corrupt");
        assert!(store.get_bytes_verified(&h.hash).is_err());
        assert!(
            h.path.is_file(),
            "a failed verified read leaves the blob for put to replace"
        );
        #[cfg(unix)]
        let corrupt_ino = std::os::unix::fs::MetadataExt::ino(&fs::metadata(&h.path).expect("m"));

        let h2 = store.put_bytes(snapshot).expect("repair");
        assert_eq!(h2.hash, h.hash);
        assert_eq!(fs::read(&h.path).expect("read"), snapshot);
        assert_eq!(store.get_bytes_verified(&h.hash).expect("undo"), snapshot);
        #[cfg(unix)]
        assert_ne!(
            std::os::unix::fs::MetadataExt::ino(&fs::metadata(&h.path).expect("m")),
            corrupt_ino,
            "repair renames a fresh file over the corrupt one"
        );
        let leftovers = fs::read_dir(store.root())
            .expect("ls")
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "tmp"))
            .count();
        assert_eq!(leftovers, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dedup_put_refreshes_mtime_of_verified_blob() {
        let dir = std::env::temp_dir().join(format!("carnot-cas-mtime-{}", uuid::Uuid::new_v4()));
        let store = CasStore::open(&dir).expect("open cas");
        let h = store.put_bytes(b"keep me").expect("put");
        let old = SystemTime::now() - Duration::from_secs(30 * 24 * 3600);
        open_for_mtime_refresh(&h.path)
            .and_then(|f| f.set_modified(old))
            .expect("age blob");
        store.put_bytes(b"keep me").expect("dedup");
        let mtime = fs::metadata(&h.path)
            .and_then(|m| m.modified())
            .expect("mtime");
        assert!(
            mtime > old + Duration::from_secs(24 * 3600),
            "mtime refreshed"
        );
        assert_eq!(
            store.gc_older_than(Duration::from_secs(3600)).expect("gc"),
            0
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_expired_prunes_only_blobs_past_retention_and_never_creates_the_store() {
        let dir = std::env::temp_dir().join(format!("carnot-cas-gc-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let age = |path: &Path, by: Duration| {
            open_for_mtime_refresh(path)
                .and_then(|f| f.set_modified(SystemTime::now() - by))
                .expect("age blob");
        };

        let store = CasStore::open(&dir).expect("open cas");
        assert_eq!(store.gc_expired().expect("gc on a clean workspace"), 0);
        assert!(
            !dir.join(".carnot").exists(),
            "gc must not create the store"
        );

        let stale = store.put_text("token=old-secret\n").expect("put stale");
        let recent = store.put_text("recent output\n").expect("put recent");
        age(&stale.path, CAS_RETENTION + Duration::from_secs(3600));
        age(&recent.path, CAS_RETENTION / 2);
        assert_eq!(store.gc_expired().expect("gc"), 1);
        assert!(!stale.path.exists(), "a blob past retention is removed");
        assert!(recent.path.is_file(), "a blob inside retention is kept");

        // A later session that never spills still prunes what it finds on disk.
        age(&recent.path, CAS_RETENTION + Duration::from_secs(3600));
        let idle_session = CasStore::open(&dir).expect("reopen cas");
        assert_eq!(idle_session.gc_expired().expect("gc without a spill"), 1);
        assert!(!recent.path.exists());

        // Non-CAS `.log`/`.tmp` files and symlinks inside `.carnot/h` must never be removed.
        let h_dir = dir.join(".carnot").join("h");
        let foreign_log = h_dir.join("app.log");
        let foreign_tmp = h_dir.join("notes.tmp");
        let cas_tmp = h_dir.join(format!(".{}.log.1234.5678.0.tmp", "a".repeat(64)));
        fs::write(&foreign_log, "keep").expect("write foreign log");
        fs::write(&foreign_tmp, "keep").expect("write foreign tmp");
        fs::write(&cas_tmp, "leftover").expect("write cas tmp");
        age(&foreign_log, CAS_RETENTION + Duration::from_secs(3600));
        age(&foreign_tmp, CAS_RETENTION + Duration::from_secs(3600));
        age(&cas_tmp, CAS_RETENTION + Duration::from_secs(3600));
        assert_eq!(
            idle_session.gc_expired().expect("gc filters names"),
            1,
            "only the Carnot CAS temp sibling is eligible"
        );
        assert!(foreign_log.is_file(), "foreign .log must stay");
        assert!(foreign_tmp.is_file(), "foreign .tmp must stay");
        assert!(!cas_tmp.exists(), "expired CAS .tmp sibling is removed");

        #[cfg(unix)]
        {
            // A symlinked `.carnot/h` directory must never be traversed or pruned.
            let outside =
                std::env::temp_dir().join(format!("carnot-cas-outside-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&outside).expect("mkdir outside");
            let victim = outside.join(format!("{}.log", "b".repeat(64)));
            fs::write(&victim, "outside").expect("write victim");
            age(&victim, CAS_RETENTION + Duration::from_secs(3600));

            let sym_ws =
                std::env::temp_dir().join(format!("carnot-cas-symws-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(sym_ws.join(".carnot")).expect("mkdir .carnot");
            std::os::unix::fs::symlink(&outside, sym_ws.join(".carnot").join("h"))
                .expect("symlink h");
            let sym_store = CasStore::open(&sym_ws).expect("open sym store");
            assert_eq!(sym_store.gc_expired().expect("gc ignores symlink dir"), 0);
            assert!(victim.is_file(), "file behind symlinked dir must stay");
            let _ = fs::remove_dir_all(&sym_ws);
            let _ = fs::remove_dir_all(&outside);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_is_lazy_and_does_not_pollute_clean_workspace() {
        let dir = std::env::temp_dir().join(format!("carnot-cas-lazy-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let store = CasStore::open(&dir).expect("lazy open");
        assert!(
            !dir.join(".carnot").exists(),
            "CasStore::open must not create .carnot/ until first write"
        );
        let h = store.put_text("first spill\n").expect("put");
        assert!(dir.join(".carnot").join("h").is_dir());
        assert_eq!(store.get_verified(&h.hash).expect("read"), "first spill\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn read_only_workspace_falls_back_to_temp_cas() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("carnot-cas-ro-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("chmod 555");

        // When running as root (CAP_DAC_OVERRIDE), chmod 0555 still allows writes; skip cleanly.
        let probe = dir.join(".ro-probe");
        if fs::write(&probe, b"x").is_ok() {
            let _ = fs::remove_file(&probe);
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
            let _ = fs::remove_dir_all(&dir);
            return;
        }

        let store = CasStore::open(&dir).expect("fallback cas should open cleanly");
        assert!(!store.root().starts_with(&dir));
        let h = store.put_text("hello from ro workspace\n").expect("put");
        assert!(
            h.rel_path
                .starts_with(store.root().to_string_lossy().as_ref())
        );
        assert_eq!(
            store.get_verified(&h.hash).expect("read"),
            "hello from ro workspace\n"
        );

        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(store.root().parent().unwrap_or_else(|| store.root()));
    }
}
