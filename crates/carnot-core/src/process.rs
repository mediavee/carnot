//! Cross-platform process liveness and PID-recycling-safe start-time identity helpers.
//!
//! Used by both inter-process session leases (`carnot-session`) and PID-safe orphan process
//! reaping (`carnot-tools`) so a dead process's PID recycled by the OS is never confused with
//! the original owner. Zero `unsafe` code.

use std::sync::OnceLock;

/// Returns `true` if a process with `pid` currently exists on the host.
#[cfg(unix)]
pub fn is_process_alive(pid: u32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    let Some(pid) = rustix::process::Pid::from_raw(raw) else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) | Err(rustix::io::Errno::PERM) => true,
        Err(_) => false,
    }
}

/// Conservative fallback on non-Unix platforms: treats our own PID as alive and avoids
/// spawning external inspection processes on every check.
#[cfg(not(unix))]
pub fn is_process_alive(pid: u32) -> bool {
    pid > 0 && pid == std::process::id()
}

/// Parses `(ppid, starttime)` (fields 4 and 22) from a Linux `/proc/<pid>/stat` line.
/// Handles process names containing spaces or nested parentheses by anchoring at the last `')'`.
pub fn parse_linux_proc_stat_ppid_and_starttime(stat_line: &str) -> Option<(u32, &str)> {
    let close_paren = stat_line.rfind(')')?;
    let after_comm = stat_line.get(close_paren + 1..)?.trim_start();
    // After `comm`: index 0 = state (field 3), index 1 = ppid (field 4), index 19 = starttime (field 22).
    let mut iter = after_comm.split_whitespace();
    let _state = iter.next()?;
    let ppid_tok = iter.next()?;
    let ppid: u32 = ppid_tok.parse().ok()?;
    let start_tok = iter.nth(17)?;
    (!start_tok.is_empty() && start_tok.bytes().all(|b| b.is_ascii_digit()))
        .then_some((ppid, start_tok))
}

/// Parses field 22 (`starttime` in clock ticks since boot) from a Linux `/proc/<pid>/stat` line.
/// Handles process names containing spaces or nested parentheses by anchoring at the last `')'`.
pub fn parse_linux_proc_stat_starttime(stat_line: &str) -> Option<&str> {
    parse_linux_proc_stat_ppid_and_starttime(stat_line).map(|(_, start)| start)
}

/// Returns `(ppid, start_id)` for `pid` in a single OS query so callers can verify both direct
/// parentage and process start identity atomically.
#[cfg(target_os = "linux")]
pub fn process_ppid_and_start_id(pid: u32) -> Option<(u32, String)> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (ppid, ticks) = parse_linux_proc_stat_ppid_and_starttime(&raw)?;
    Some((ppid, format!("proc:{ticks}")))
}

#[cfg(target_vendor = "apple")]
pub fn process_ppid_and_start_id(pid: u32) -> Option<(u32, String)> {
    let out = std::process::Command::new("/bin/ps")
        .args(["-p", &pid.to_string(), "-o", "ppid=,lstart="])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let trimmed = text.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let ppid: u32 = parts.next()?.trim().parse().ok()?;
    let lstart = parts.next()?.trim();
    (!lstart.is_empty()).then(|| (ppid, format!("ps:{lstart}")))
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub fn process_ppid_and_start_id(_pid: u32) -> Option<(u32, String)> {
    None
}

/// Returns a stable per-process start-time identifier for `pid` to defeat PID recycling.
pub fn process_start_id(pid: u32) -> Option<String> {
    process_ppid_and_start_id(pid).map(|(_, start)| start)
}

/// Cached start-time identifier for the current process.
pub fn current_process_start_id() -> Option<&'static str> {
    static CURRENT: OnceLock<Option<String>> = OnceLock::new();
    CURRENT
        .get_or_init(|| process_start_id(std::process::id()))
        .as_deref()
}

/// Returns `true` if `pid` is still alive and (when `expected_start_id` is known) still matches
/// the original process start identity rather than a recycled PID.
///
/// Fails safe (`true`) when the PID exists but its start-time cannot be read (e.g. `EPERM`), so
/// lock checks and parent-liveness checks never assume an unreadable live process is dead.
pub fn is_same_live_process(pid: u32, expected_start_id: Option<&str>) -> bool {
    if !is_process_alive(pid) {
        return false;
    }
    match expected_start_id {
        Some(expected) => match process_start_id(pid) {
            Some(actual) => actual == expected,
            None => true,
        },
        None => true,
    }
}

/// Fail-closed variant of [`is_same_live_process`] for destructive operations (e.g. orphan
/// reaping): returns `true` ONLY when `pid > 1`, the process is alive, and the OS positively
/// confirms `process_start_id(pid) == Some(expected_start_id)`.
pub fn matches_live_process_strict(pid: u32, expected_start_id: &str) -> bool {
    pid > 1 && is_process_alive(pid) && process_start_id(pid).as_deref() == Some(expected_start_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_proc_stat_with_spaces_and_parens_in_comm() {
        let line = "12345 (my (weird) proc) S 1 12345 12345 0 -1 4194304 100 0 0 0 5 2 0 0 20 0 1 0 987654321 1024 50 18446744073709551615";
        assert_eq!(parse_linux_proc_stat_starttime(line), Some("987654321"));
        assert_eq!(parse_linux_proc_stat_starttime("12345 broken"), None);
    }

    #[test]
    fn current_process_is_alive_and_matches_start_id() {
        let pid = std::process::id();
        assert!(is_process_alive(pid), "current process must be alive");
        let start = current_process_start_id();
        assert!(
            is_same_live_process(pid, start),
            "current process must match its own start id"
        );
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        {
            assert!(
                start.is_some(),
                "Linux and macOS must yield a process start id"
            );
            assert!(
                !is_same_live_process(pid, Some("fake:different-start")),
                "mismatched start id must detect PID recycling"
            );
        }
    }
}
