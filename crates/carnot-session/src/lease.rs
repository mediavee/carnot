//! Inter-process exclusive lease for writable JSONL session files.
//!
//! Uses OS advisory file locks (`std::fs::File::try_lock`, Rust 1.89+) on a stable sidecar lock
//! file under `<parent>/.leases/<blake3(canonical_path)>.lock` opened with `O_NOFOLLOW` +
//! `O_CLOEXEC` + owner-only verification so two separate Carnot processes cannot interleave writes
//! (and a symlinked `.leases` or `.lock` can never truncate an unrelated file), while the kernel
//! automatically releases the lock on `SIGKILL`/OOM. Re-opening the same path inside the *same*
//! process shares an intra-process refcount on the held `File` until the last handle drops.

use carnot_core::fsutil::{normalize_lexical, open_private_nofollow};
use carnot_core::process::current_process_start_id;
use carnot_core::{CarnotError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, TryLockError};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const LEASES_SUBDIR: &str = ".leases";
const MAX_OWNER_FILE_BYTES: u64 = 4096;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LeaseOwner {
    pid: u32,
    start_id: Option<String>,
    acquired_at_ms: u64,
}

struct ProcessLeaseSlot {
    refcount: usize,
    /// Keeping the locked `File` open holds the OS advisory lock for the lifetime of the slot.
    _file: File,
}

static PROCESS_LEASES: LazyLock<Mutex<HashMap<PathBuf, ProcessLeaseSlot>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Active inter-process lease for a writable session JSONL file.
#[derive(Debug)]
pub struct SessionLease {
    lock_path: PathBuf,
}

impl SessionLease {
    fn resolve_lock_parts(session_path: &Path) -> (PathBuf, String, PathBuf) {
        let canonical = fs::canonicalize(session_path)
            .or_else(|_| {
                let parent = session_path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
                let canon_parent = fs::canonicalize(&parent)?;
                let name = session_path.file_name().unwrap_or_default();
                Ok::<PathBuf, std::io::Error>(canon_parent.join(name))
            })
            .unwrap_or_else(|_| normalize_lexical(session_path));
        let key = blake3::hash(canonical.to_string_lossy().as_bytes())
            .to_hex()
            .to_string();
        let file_name = format!("{key}.lock");
        let parent_dir = canonical
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let lock_path = parent_dir.join(LEASES_SUBDIR).join(&file_name);
        (parent_dir, file_name, lock_path)
    }

    /// Computes the deterministic sidecar lock file path `<parent>/.leases/<blake3(norm)>.lock`.
    pub fn lock_path_for(session_path: &Path) -> PathBuf {
        Self::resolve_lock_parts(session_path).2
    }

    /// Acquires the exclusive OS advisory lease for `session_path`.
    pub fn acquire(session_path: &Path) -> Result<Self> {
        let (parent_dir, file_name, lock_path) = Self::resolve_lock_parts(session_path);
        let mut table = PROCESS_LEASES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = table.get_mut(&lock_path) {
            slot.refcount += 1;
            return Ok(Self { lock_path });
        }

        fs::create_dir_all(&parent_dir)?;
        let mut file = open_private_nofollow(&parent_dir, Some(LEASES_SUBDIR), &file_name)?;
        // On Unix, a sibling thread's `fork()` before `exec()` can briefly keep an `O_CLOEXEC`
        // duplicate of our just-closed lock fd alive for a few milliseconds. Retry briefly only
        // when the lock file records our own PID; fail immediately for any external process.
        let my_pid = std::process::id();
        let mut retry_delays = [2u64, 5, 10, 20, 40].into_iter();
        loop {
            match file.try_lock() {
                Ok(()) => {
                    // Never truncate or overwrite a pre-existing file whose entire content is not
                    // empty or a valid bounded `LeaseOwner` record (defense-in-depth).
                    let existing_len = file.metadata().map_or(u64::MAX, |m| m.len());
                    if existing_len > MAX_OWNER_FILE_BYTES
                        || (existing_len > 0 && read_owner_from_file(&mut file).is_none())
                    {
                        return Err(CarnotError::Session(format!(
                            "refusing to overwrite unexpected content in session lock `{}`",
                            lock_path.display()
                        )));
                    }
                    let owner = LeaseOwner {
                        pid: my_pid,
                        start_id: current_process_start_id().map(ToOwned::to_owned),
                        acquired_at_ms: now_unix_ms(),
                    };
                    if let Ok(bytes) = serde_json::to_vec(&owner) {
                        let _ = file.set_len(0);
                        let _ = file.seek(SeekFrom::Start(0));
                        let _ = file.write_all(&bytes);
                        let _ = file.flush();
                    }
                    table.insert(
                        lock_path.clone(),
                        ProcessLeaseSlot {
                            refcount: 1,
                            _file: file,
                        },
                    );
                    return Ok(Self { lock_path });
                }
                Err(TryLockError::WouldBlock) => {
                    let owner = read_owner_from_file(&mut file);
                    if owner.as_ref().is_some_and(|o| o.pid == my_pid)
                        && let Some(delay_ms) = retry_delays.next()
                    {
                        std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                        continue;
                    }
                    let holder = owner.map_or_else(
                        || "another active process".to_string(),
                        |o| format!("active process pid {}", o.pid),
                    );
                    return Err(CarnotError::Session(format!(
                        "session `{}` is locked by {holder}",
                        session_path.display()
                    )));
                }
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
        }
    }
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        let mut table = PROCESS_LEASES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = table.get_mut(&self.lock_path) {
            if slot.refcount > 1 {
                slot.refcount -= 1;
            } else {
                // Dropping the `File` closes the descriptor and releases the OS lock atomically.
                table.remove(&self.lock_path);
            }
        }
    }
}

fn read_owner_from_file(file: &mut File) -> Option<LeaseOwner> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut buf = Vec::with_capacity(256);
    std::io::Read::by_ref(file)
        .take(MAX_OWNER_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_OWNER_FILE_BYTES {
        return None;
    }
    serde_json::from_slice::<LeaseOwner>(&buf).ok()
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquires_shares_in_process_and_blocks_external_lock_holder() {
        let dir = std::env::temp_dir().join(format!("carnot-lease-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let session_file = dir.join("sess.jsonl");
        fs::write(&session_file, "").expect("touch");

        // 1. Intra-process handles share one refcounted OS lock; releasing all frees it.
        let l1 = SessionLease::acquire(&session_file).expect("acquire 1");
        let lock_path = l1.lock_path.clone();
        assert!(lock_path.is_file(), "lock sidecar file must exist");
        let l2 = SessionLease::acquire(&session_file).expect("acquire 2 in same process");

        // A separate open file descriptor sees the OS lock while l1/l2 are alive.
        let (parent_dir, file_name, _) = SessionLease::resolve_lock_parts(&session_file);
        let probe =
            open_private_nofollow(&parent_dir, Some(LEASES_SUBDIR), &file_name).expect("probe");
        assert!(
            matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
            "external descriptor must observe WouldBlock while SessionLease is held"
        );
        drop(l1);
        assert!(
            matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
            "OS lock must remain held until the last intra-process handle drops"
        );
        drop(l2);

        // 2. Once all handles drop, another process (or fresh descriptor) acquires cleanly,
        // and `SessionLease::acquire` rejects with a clear diagnostic while held externally.
        probe.try_lock().expect("external acquire after release");
        let err = SessionLease::acquire(&session_file)
            .expect_err("must reject session locked by an external holder");
        assert!(
            err.to_string().contains("is locked by"),
            "unexpected error: {err}"
        );
        drop(probe);

        // 3. Re-acquiring succeeds immediately after the external holder releases/exits.
        let l3 = SessionLease::acquire(&session_file).expect("re-acquire after external drop");
        drop(l3);

        // 4. Symlinked `.lock` sidecar must fail closed without truncating the symlink target.
        #[cfg(unix)]
        {
            let victim = dir.join("victim.txt");
            fs::write(&victim, "precious-data").expect("write victim");
            let _ = fs::remove_file(&lock_path);
            std::os::unix::fs::symlink(&victim, &lock_path).expect("symlink lock");
            assert!(
                SessionLease::acquire(&session_file).is_err(),
                "symlinked lock file must be rejected"
            );
            assert_eq!(
                fs::read_to_string(&victim).expect("read victim"),
                "precious-data",
                "symlink target must never be truncated or overwritten"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
