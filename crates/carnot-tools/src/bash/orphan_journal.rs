//! PID-recycling-safe orphan process-group journal for `BashTool`.
//!
//! Linux `bwrap --die-with-parent` already reaps sandboxed descendants when `carnot` receives
//! `SIGKILL`, but macOS Seatbelt, Landlock fallback, and `--no-sandbox` sessions can leave
//! background process groups alive after a hard parent crash. Each long-running `Bash` child gets
//! its own atomic file (`<parent_pid>-<pgid>.json`) inside a private `0700` per-user directory so
//! concurrent Carnot processes never race on a shared journal file; registration verifies both
//! direct parentage (`ppid == current_pid`) and an un-reaped child flag to eliminate PID-recycling
//! races, and reaping verifies directory/file ownership + `0700`/non-shared permissions + a dead
//! parent + a strict positive match on `child_start_id`. Zero `unsafe` code.

#[cfg(unix)]
mod imp {
    use carnot_core::fsutil::{Durability, FileMode, atomic_write};
    use carnot_core::process::{
        current_process_start_id, is_same_live_process, matches_live_process_strict,
        process_ppid_and_start_id,
    };
    use rustix::fs::{CWD, Mode, OFlags, fstat, openat};
    use serde::{Deserialize, Serialize};
    use std::fs::{self, File};
    use std::io::Read as _;
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    pub(super) struct OrphanEntry {
        pub(super) pgid: u32,
        pub(super) parent_pid: u32,
        pub(super) parent_start_id: Option<String>,
        pub(super) child_start_id: String,
    }

    pub(super) fn default_journal_dir() -> PathBuf {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home).join(".carnot").join("orphans");
        }
        let uid = rustix::process::getuid().as_raw();
        std::env::temp_dir().join(format!("carnot-orphans-{uid}"))
    }

    fn has_group_or_other_bits(mode: u32) -> bool {
        (mode & 0o077) != 0
    }

    /// Ensures `dir` exists as a real (non-symlink) directory owned by the current UID with
    /// private `0700` permissions (no group/other bits), failing closed otherwise.
    fn ensure_private_dir(dir: &Path) -> bool {
        let my_uid = rustix::process::getuid().as_raw();
        if let Ok(meta) = fs::symlink_metadata(dir) {
            if !meta.file_type().is_dir() || meta.uid() != my_uid {
                return false;
            }
            if has_group_or_other_bits(meta.mode())
                && fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).is_err()
            {
                return false;
            }
            return fs::symlink_metadata(dir).is_ok_and(|m| {
                m.file_type().is_dir() && m.uid() == my_uid && !has_group_or_other_bits(m.mode())
            });
        }
        if let Some(parent) = dir.parent()
            && fs::create_dir_all(parent).is_err()
        {
            return false;
        }
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        if builder.create(dir).is_err() {
            return fs::symlink_metadata(dir).is_ok_and(|m| {
                m.file_type().is_dir() && m.uid() == my_uid && !has_group_or_other_bits(m.mode())
            });
        }
        true
    }

    fn entry_path(dir: &Path, parent_pid: u32, pgid: u32) -> PathBuf {
        dir.join(format!("{parent_pid}-{pgid}.json"))
    }

    pub(super) fn register_in(dir: &Path, pgid: u32, child_reaped: &AtomicBool) {
        if pgid <= 1 || child_reaped.load(Ordering::SeqCst) || !ensure_private_dir(dir) {
            return;
        }
        let Some((ppid, child_start_id)) = process_ppid_and_start_id(pgid) else {
            return;
        };
        let parent_pid = std::process::id();
        // Verify direct parentage AND that `child.wait()` has not yet reaped this PID, eliminating
        // any chance of recording a recycled PID after the shell already exited.
        if ppid != parent_pid || child_reaped.load(Ordering::SeqCst) {
            return;
        }
        let entry = OrphanEntry {
            pgid,
            parent_pid,
            parent_start_id: current_process_start_id().map(ToOwned::to_owned),
            child_start_id,
        };
        let Ok(bytes) = serde_json::to_vec(&entry) else {
            return;
        };
        let path = entry_path(dir, parent_pid, pgid);
        let _ = atomic_write(&path, &bytes, FileMode::Private, Durability::None);
        if child_reaped.load(Ordering::SeqCst) {
            let _ = fs::remove_file(&path);
        }
    }

    pub(super) fn unregister_in(dir: &Path, pgid: u32) {
        let path = entry_path(dir, std::process::id(), pgid);
        let _ = fs::remove_file(path);
    }

    /// Reaps any recorded child process group whose parent process is dead (or PID-recycled) and
    /// whose own `(pgid, child_start_id)` still positively matches an active process, returning
    /// the count of reaped groups. Refuses any directory or entry file not privately owned by
    /// the current UID (`0700` dir, non-shared writable regular file, opened with `O_NOFOLLOW`).
    pub(super) fn reap_in(dir: &Path) -> usize {
        let my_uid = rustix::process::getuid().as_raw();
        let Ok(dir_fd) = openat(
            CWD,
            dir,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) else {
            return 0;
        };
        let Ok(dir_st) = fstat(&dir_fd) else {
            return 0;
        };
        if dir_st.st_uid != my_uid || (dir_st.st_mode & 0o077) != 0 {
            return 0;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let my_pid = std::process::id();
        let mut reaped = 0usize;

        for item in entries.flatten() {
            let file_name = item.file_name();
            let path = item.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(entry_fd) = openat(
                &dir_fd,
                &file_name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ) else {
                continue;
            };
            let mut file = File::from(entry_fd);
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if !meta.file_type().is_file() || meta.uid() != my_uid || (meta.mode() & 0o022) != 0 {
                continue;
            }
            let mut raw = Vec::with_capacity(512);
            if file.by_ref().take(8192).read_to_end(&mut raw).is_err() {
                continue;
            }
            let Ok(entry) = serde_json::from_slice::<OrphanEntry>(&raw) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            if entry.parent_pid == my_pid
                || is_same_live_process(entry.parent_pid, entry.parent_start_id.as_deref())
            {
                continue;
            }
            // Parent is gone (or its PID was recycled): remove the stale entry and signal the
            // group ONLY if the OS positively confirms the child's exact `child_start_id`.
            let _ = fs::remove_file(&path);
            if matches_live_process_strict(entry.pgid, &entry.child_start_id) {
                super::super::jobs::signal_process_group(entry.pgid, rustix::process::Signal::TERM);
                std::thread::sleep(Duration::from_millis(80));
                if matches_live_process_strict(entry.pgid, &entry.child_start_id) {
                    super::super::jobs::signal_process_group(
                        entry.pgid,
                        rustix::process::Signal::KILL,
                    );
                }
                reaped += 1;
            }
        }
        reaped
    }

    pub(super) fn reap_orphans() -> usize {
        reap_in(&default_journal_dir())
    }

    /// Tracks a live `Bash` process group asynchronously off the critical path: fast commands
    /// (< 50 ms) incur zero disk I/O and zero `/bin/ps` calls, while long-running commands
    /// register and unregister strictly in order without ever recording a recycled PID.
    pub(super) fn spawn_orphan_tracker(
        pgid: u32,
        child_reaped: Arc<AtomicBool>,
        mut exit_rx: tokio::sync::watch::Receiver<Option<i32>>,
    ) {
        tokio::spawn(async move {
            tokio::select! {
                _ = exit_rx.wait_for(Option::is_some) => return,
                () = tokio::time::sleep(Duration::from_millis(50)) => {}
            }
            if child_reaped.load(Ordering::SeqCst) || exit_rx.borrow().is_some() {
                return;
            }
            let reaped_for_reg = Arc::clone(&child_reaped);
            let _ = tokio::task::spawn_blocking(move || {
                register_in(&default_journal_dir(), pgid, &reaped_for_reg);
            })
            .await;
            let _ = exit_rx.wait_for(Option::is_some).await;
            let _ = tokio::task::spawn_blocking(move || {
                unregister_in(&default_journal_dir(), pgid);
            })
            .await;
        });
    }
}

#[cfg(unix)]
pub(super) fn reap_orphans() -> usize {
    imp::reap_orphans()
}

#[cfg(not(unix))]
pub(super) fn reap_orphans() -> usize {
    0
}

#[cfg(unix)]
pub(super) fn spawn_orphan_tracker(
    pgid: u32,
    child_reaped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    exit_rx: tokio::sync::watch::Receiver<Option<i32>>,
) {
    imp::spawn_orphan_tracker(pgid, child_reaped, exit_rx);
}

#[cfg(all(test, unix))]
mod tests {
    use super::imp::{self, OrphanEntry};
    use std::os::unix::fs::PermissionsExt as _;
    use std::os::unix::process::CommandExt as _;

    #[test]
    fn reaps_dead_parent_orphan_and_rejects_unsafe_dirs_and_mismatched_start_id() {
        let dir = std::env::temp_dir().join(format!("carnot-orphan-dir-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).expect("chmod 0700");

        // Spawn a detached sleep in its own process group.
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "sleep 30"])
            .process_group(0)
            .spawn()
            .expect("spawn sleep");
        let pgid = child.id();
        let child_start =
            carnot_core::process::process_start_id(pgid).expect("child start id on unix");

        // 1. World/group-writable journal directory must refuse to reap.
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).expect("chmod 0755");
        let exact = OrphanEntry {
            pgid,
            parent_pid: 999_999,
            parent_start_id: Some("dead:0".into()),
            child_start_id: child_start,
        };
        let exact_file = dir.join(format!("999999-{pgid}.json"));
        std::fs::write(&exact_file, serde_json::to_vec(&exact).expect("json")).expect("write");
        std::fs::set_permissions(&exact_file, std::fs::Permissions::from_mode(0o600))
            .expect("chmod entry 0600");
        assert_eq!(imp::reap_in(&dir), 0, "non-0700 directory must not reap");
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "child must stay alive when directory permissions are unsafe"
        );
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).expect("chmod 0700");
        let _ = std::fs::remove_file(&exact_file);

        // 2. Wrong child_start_id must NOT be killed even when parent_pid is dead.
        let bogus = OrphanEntry {
            pgid,
            parent_pid: 999_999,
            parent_start_id: Some("dead:0".into()),
            child_start_id: "wrong:start-id".into(),
        };
        let bogus_file = dir.join(format!("999999-{pgid}.json"));
        std::fs::write(&bogus_file, serde_json::to_vec(&bogus).expect("json")).expect("write");
        std::fs::set_permissions(&bogus_file, std::fs::Permissions::from_mode(0o600))
            .expect("chmod bogus 0600");
        assert_eq!(imp::reap_in(&dir), 0, "mismatched start_id must not kill");
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "child must still be alive after mismatched start_id"
        );
        assert!(!bogus_file.exists(), "stale bogus entry must be cleaned up");

        // 3. Exact child_start_id in private 0700 dir with dead parent IS reaped cleanly.
        std::fs::write(&exact_file, serde_json::to_vec(&exact).expect("json")).expect("write");
        std::fs::set_permissions(&exact_file, std::fs::Permissions::from_mode(0o600))
            .expect("chmod exact 0600");
        assert_eq!(imp::reap_in(&dir), 1, "dead-parent orphan must be reaped");
        let _ = child.wait();
        assert!(!exact_file.exists(), "reaped entry must be cleaned up");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
