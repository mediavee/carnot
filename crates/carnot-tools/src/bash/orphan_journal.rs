//! PID-recycling-safe orphan process-group journal for `BashTool`.
//!
//! Linux `bwrap --die-with-parent` already reaps sandboxed descendants when `carnot` receives
//! `SIGKILL`, but macOS Seatbelt, Landlock fallback, and `--no-sandbox` sessions can leave
//! background process groups alive after a hard parent crash. Each long-running `Bash` child gets
//! its own atomic file (`<parent_pid>-<pgid>.json`) inside a private `0700` per-user directory so
//! concurrent Carnot processes never race on a shared journal file, and reaping requires BOTH a
//! dead/recycled parent AND a strict positive match on `child_start_id`. Zero `unsafe` code.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct OrphanEntry {
    pub(super) pgid: u32,
    pub(super) parent_pid: u32,
    pub(super) parent_start_id: Option<String>,
    pub(super) child_start_id: String,
}

#[cfg(unix)]
mod imp {
    use super::OrphanEntry;
    use carnot_core::fsutil::{Durability, FileMode, atomic_write};
    use carnot_core::process::{
        current_process_start_id, is_same_live_process, matches_live_process_strict,
        process_start_id,
    };
    use std::fs;
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    pub(super) fn default_journal_dir() -> PathBuf {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home).join(".carnot").join("orphans");
        }
        let uid = rustix::process::getuid().as_raw();
        std::env::temp_dir().join(format!("carnot-orphans-{uid}"))
    }

    /// Ensures `dir` exists as a real (non-symlink) directory owned by the current UID with
    /// private `0700` permissions, failing closed if a symlink or foreign-owned directory is found.
    fn ensure_private_dir(dir: &Path) -> bool {
        if let Ok(meta) = fs::symlink_metadata(dir) {
            if !meta.file_type().is_dir() {
                return false;
            }
            if meta.uid() != rustix::process::getuid().as_raw() {
                return false;
            }
            if (meta.mode() & 0o077) != 0 {
                let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
            }
            return true;
        }
        if let Some(parent) = dir.parent()
            && fs::create_dir_all(parent).is_err()
        {
            return false;
        }
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        if builder.create(dir).is_err() {
            // Re-verify if a sibling Carnot process won the create race.
            return fs::symlink_metadata(dir).is_ok_and(|m| {
                m.file_type().is_dir() && m.uid() == rustix::process::getuid().as_raw()
            });
        }
        true
    }

    fn entry_path(dir: &Path, parent_pid: u32, pgid: u32) -> PathBuf {
        dir.join(format!("{parent_pid}-{pgid}.json"))
    }

    pub(super) fn register_in(dir: &Path, pgid: u32) {
        if pgid <= 1 || !ensure_private_dir(dir) {
            return;
        }
        let Some(child_start_id) = process_start_id(pgid) else {
            return;
        };
        let parent_pid = std::process::id();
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
    }

    pub(super) fn unregister_in(dir: &Path, pgid: u32) {
        let path = entry_path(dir, std::process::id(), pgid);
        let _ = fs::remove_file(path);
    }

    /// Reaps any recorded child process group whose parent process is dead (or PID-recycled) and
    /// whose own `(pgid, child_start_id)` still positively matches an active process, returning
    /// the count of reaped groups.
    pub(super) fn reap_in(dir: &Path) -> usize {
        let Ok(meta) = fs::symlink_metadata(dir) else {
            return 0;
        };
        if !meta.file_type().is_dir() || meta.uid() != rustix::process::getuid().as_raw() {
            return 0;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let my_pid = std::process::id();
        let mut reaped = 0usize;

        for item in entries.flatten() {
            let path = item.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if !fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
                continue;
            }
            let Ok(raw) = fs::read(&path) else {
                continue;
            };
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
}

#[cfg(not(unix))]
mod imp {
    use std::path::{Path, PathBuf};

    pub(super) fn default_journal_dir() -> PathBuf {
        std::env::temp_dir().join("carnot-orphans")
    }

    pub(super) fn register_in(_dir: &Path, _pgid: u32) {}

    pub(super) fn unregister_in(_dir: &Path, _pgid: u32) {}

    pub(super) fn reap_in(_dir: &Path) -> usize {
        0
    }
}

pub(super) fn default_journal_dir() -> PathBuf {
    imp::default_journal_dir()
}

pub(super) fn register_child(pgid: u32) {
    imp::register_in(&default_journal_dir(), pgid);
}

pub(super) fn unregister_child(pgid: u32) {
    imp::unregister_in(&default_journal_dir(), pgid);
}

pub(super) fn reap_orphans() -> usize {
    imp::reap_in(&default_journal_dir())
}

/// Tracks a live `Bash` process group asynchronously off the critical path: fast commands (< 50 ms)
/// incur zero disk I/O and zero `/bin/ps` calls, while long-running commands register and unregister
/// strictly in order without ever delaying command exit delivery.
#[cfg(unix)]
pub(super) fn spawn_orphan_tracker(
    pgid: u32,
    mut exit_rx: tokio::sync::watch::Receiver<Option<i32>>,
) {
    tokio::spawn(async move {
        tokio::select! {
            _ = exit_rx.wait_for(Option::is_some) => return,
            () = tokio::time::sleep(std::time::Duration::from_millis(50)) => {}
        }
        if exit_rx.borrow().is_some() {
            return;
        }
        let _ = tokio::task::spawn_blocking(move || register_child(pgid)).await;
        let _ = exit_rx.wait_for(Option::is_some).await;
        let _ = tokio::task::spawn_blocking(move || unregister_child(pgid)).await;
    });
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt as _;

    #[test]
    fn reaps_dead_parent_orphan_and_ignores_mismatched_start_id() {
        let dir = std::env::temp_dir().join(format!("carnot-orphan-dir-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");

        // Spawn a detached sleep in its own process group.
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "sleep 30"])
            .process_group(0)
            .spawn()
            .expect("spawn sleep");
        let pgid = child.id();
        let child_start =
            carnot_core::process::process_start_id(pgid).expect("child start id on unix");

        // 1. Wrong child_start_id must NOT be killed even when parent_pid is dead.
        let bogus = OrphanEntry {
            pgid,
            parent_pid: 999_999,
            parent_start_id: Some("dead:0".into()),
            child_start_id: "wrong:start-id".into(),
        };
        let bogus_file = dir.join(format!("999999-{pgid}.json"));
        std::fs::write(&bogus_file, serde_json::to_vec(&bogus).expect("json")).expect("write");
        assert_eq!(imp::reap_in(&dir), 0, "mismatched start_id must not kill");
        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "child must still be alive after mismatched start_id"
        );
        assert!(!bogus_file.exists(), "stale bogus entry must be cleaned up");

        // 2. Exact child_start_id with dead parent IS reaped cleanly.
        let exact = OrphanEntry {
            pgid,
            parent_pid: 999_999,
            parent_start_id: Some("dead:0".into()),
            child_start_id: child_start,
        };
        let exact_file = dir.join(format!("999999-{pgid}.json"));
        std::fs::write(&exact_file, serde_json::to_vec(&exact).expect("json")).expect("write");
        assert_eq!(imp::reap_in(&dir), 1, "dead-parent orphan must be reaped");
        let _ = child.wait();
        assert!(!exact_file.exists(), "reaped entry must be cleaned up");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
