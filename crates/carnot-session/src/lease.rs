//! Inter-process exclusive lease for writable JSONL session files.
//!
//! Uses OS advisory file locks (`std::fs::File::try_lock`, Rust 1.89+) on a stable sidecar lock
//! file under `<parent>/.leases/<blake3(canonical_path)>.lock` so two separate Carnot processes
//! cannot interleave lines into the same session file, while the kernel automatically releases the
//! lock on `SIGKILL`/OOM with zero stale-lock TOCTOU races. Re-opening the same path inside the
//! *same* process shares an intra-process refcount on the held `File` until the last handle drops.

use carnot_core::fsutil::normalize_lexical;
use carnot_core::process::current_process_start_id;
use carnot_core::{CarnotError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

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
    /// Computes the deterministic sidecar lock file path `<parent>/.leases/<blake3(norm)>.lock`.
    pub fn lock_path_for(session_path: &Path) -> PathBuf {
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
        let leases_dir = canonical
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from(".leases"), |p| p.join(".leases"));
        leases_dir.join(format!("{key}.lock"))
    }

    /// Acquires the exclusive OS advisory lease for `session_path`.
    pub fn acquire(session_path: &Path) -> Result<Self> {
        let lock_path = Self::lock_path_for(session_path);
        let mut table = PROCESS_LEASES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(slot) = table.get_mut(&lock_path) {
            slot.refcount += 1;
            return Ok(Self { lock_path });
        }

        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut file = open_lock_file(&lock_path)?;
        // On Unix, a sibling thread's `fork()` before `exec()` can briefly keep an `O_CLOEXEC`
        // duplicate of our just-closed lock fd alive for a few milliseconds. Retry briefly only
        // when the lock file records our own PID; fail immediately for any external process.
        let my_pid = std::process::id();
        let mut retry_delays = [2u64, 5, 10, 20, 40].into_iter();
        loop {
            match file.try_lock() {
                Ok(()) => {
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
                    let owner = fs::read(&lock_path)
                        .ok()
                        .and_then(|b| serde_json::from_slice::<LeaseOwner>(&b).ok());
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

fn open_lock_file(lock_path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    opts.open(lock_path)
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
        let probe = open_lock_file(&lock_path).expect("open probe");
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

        let _ = fs::remove_dir_all(&dir);
    }
}
