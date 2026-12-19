//! A job's state, read from the files its directory holds.

use crate::record::{
    ExitOutcome, JobExit, JobRequest, JobSupervisorRecord, CANCEL_FILE, EXIT_FILE, REQUEST_FILE,
    SUPERVISOR_FILE,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// What a job directory holds, as far as it was read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JobFiles {
    pub request: Option<JobRequest>,
    pub supervisor: Option<JobSupervisorRecord>,
    pub exit: Option<JobExit>,
    /// Whether the supervisor process is alive, where that could be asked; `None` where the
    /// host cannot say (another host's pid, a platform without the probe).
    pub supervisor_alive: Option<bool>,
    pub cancel_requested: bool,
    /// Files present that could not be parsed, by name and error.
    pub unreadable: Vec<(String, String)>,
    /// A job run at another site: its submission record and the last observation of it there.
    pub remote: Option<crate::remote::RemoteRecord>,
    pub remote_status: Option<crate::remote::RemoteObservation>,
}

/// The execution state. It is never the scientific status: a `completed` job's result still
/// says whether its fit converged, and a `partial` one still holds every captured failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// `request.json` only: the supervisor has not started the command.
    Submitted,
    /// The supervisor record is present, no exit record, and the supervisor is alive.
    Running,
    /// Running, with a cancellation requested that has not yet ended the command.
    Cancelling,
    /// Exit 0 and the live feed ended in `run_completed`.
    Completed,
    /// Exit 0 and the live feed ended in `run_partial`: the result records captured failures.
    Partial,
    /// A non-zero exit, a signal that was not a cancellation, or a feed that ended in
    /// `run_failed`.
    Failed,
    /// Ended after a cancellation request.
    Cancelled,
    /// A supervisor record with no exit record, and the supervisor is dead or cannot be asked:
    /// a crash, a power loss, another host. Never coerced to success or failure.
    Unknown,
}

impl JobState {
    pub fn word(self) -> &'static str {
        match self {
            Self::Submitted => "submitted",
            Self::Running => "running",
            Self::Cancelling => "cancelling",
            Self::Completed => "completed",
            Self::Partial => "partial",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Unknown => "unknown",
        }
    }

    /// The command has ended, one way or another.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Partial | Self::Failed | Self::Cancelled
        )
    }
}

/// The state the files imply. Pure: every input is in `files`.
pub fn job_state(files: &JobFiles) -> JobState {
    use crate::progress_event::Status;
    if let Some(exit) = &files.exit {
        if exit.cancelled {
            return JobState::Cancelled;
        }
        return match &exit.outcome {
            ExitOutcome::Exited { code: 0 } => {
                match exit.last_progress.as_ref().map(|p| p.status) {
                    Some(Status::Completed) => JobState::Completed,
                    Some(Status::Partial) => JobState::Partial,
                    // A zero exit whose feed did not end in a completed run is not a success.
                    Some(Status::Failed) | Some(Status::Running) | None => JobState::Failed,
                }
            }
            ExitOutcome::Exited { .. } | ExitOutcome::Signaled { .. } => JobState::Failed,
            ExitOutcome::Lost { .. } => JobState::Unknown,
        };
    }
    // A job at another site is what the site says of it, until its exit record is mirrored.
    if let Some(remote) = &files.remote {
        use crate::remote::{RemoteState, SubmissionOutcome};
        return match remote.submission {
            SubmissionOutcome::Refused => JobState::Failed,
            SubmissionOutcome::Uncertain => JobState::Unknown,
            // Waiting for the site to take it; a cancellation ends that wait here.
            SubmissionOutcome::NotAccepted if files.cancel_requested => JobState::Cancelling,
            SubmissionOutcome::NotAccepted => JobState::Submitted,
            SubmissionOutcome::Acknowledged => {
                match files.remote_status.as_ref().map(|o| o.state) {
                    Some(RemoteState::Running) | Some(RemoteState::Queued)
                        if files.cancel_requested =>
                    {
                        JobState::Cancelling
                    }
                    Some(RemoteState::Queued) | None => JobState::Submitted,
                    Some(RemoteState::Running) => JobState::Running,
                    // Ended without its exit record retrieved, absent, unreachable, unmapped: not
                    // known, and never read as a success or a failure.
                    Some(_) => JobState::Unknown,
                }
            }
        };
    }
    if files.supervisor.is_some() {
        return match files.supervisor_alive {
            Some(true) if files.cancel_requested => JobState::Cancelling,
            Some(true) => JobState::Running,
            Some(false) | None => JobState::Unknown,
        };
    }
    JobState::Submitted
}

impl JobFiles {
    /// Reads a job directory. A missing file is absent, an unparsable one is named in
    /// `unreadable` and treated as absent for the state (so a half-written `exit.json` reads as
    /// unknown, never as a success).
    pub fn read(dir: &Path) -> Self {
        let mut files = Self::default();
        fn load<T: for<'de> Deserialize<'de>>(
            dir: &Path,
            name: &str,
            unreadable: &mut Vec<(String, String)>,
        ) -> Option<T> {
            let path = dir.join(name);
            let bytes = fs::read(&path).ok()?;
            match serde_json::from_slice(&bytes) {
                Ok(value) => Some(value),
                Err(error) => {
                    unreadable.push((name.to_string(), error.to_string()));
                    None
                }
            }
        }
        files.request = load(dir, REQUEST_FILE, &mut files.unreadable);
        files.supervisor = load(dir, SUPERVISOR_FILE, &mut files.unreadable);
        files.exit = load(dir, EXIT_FILE, &mut files.unreadable);
        files.cancel_requested = dir.join(CANCEL_FILE).exists();
        files.remote = load(dir, crate::remote::REMOTE_FILE, &mut files.unreadable);
        if files.remote.is_some() {
            files.remote_status = crate::remote::last_observation(dir);
        }
        files.supervisor_alive = files
            .supervisor
            .as_ref()
            .and_then(|record| process_alive(record.supervisor_pid, &record.hostname));
        files
    }
}

/// Whether `pid` is alive on this host; `None` when the record names another host or the
/// platform has no probe. A pid that was reused by another process reads as alive; that
/// refinement (comparing the process start time) is a later stage's.
pub fn process_alive(pid: u32, hostname: &str) -> Option<bool> {
    if hostname != local_hostname() {
        return None;
    }
    alive(pid)
}

#[cfg(unix)]
fn alive(pid: u32) -> Option<bool> {
    // SAFETY: kill with signal 0 performs no action beyond the permission and existence check.
    let result = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if result == 0 {
        return Some(true);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Some(false),
        // The process exists but is another user's.
        Some(libc::EPERM) => Some(true),
        _ => None,
    }
}

#[cfg(windows)]
fn alive(pid: u32) -> Option<bool> {
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, STILL_ACTIVE,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: OpenProcess and GetExitCodeProcess only read; the handle is closed before return.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return match GetLastError() {
                // No process has this id.
                ERROR_INVALID_PARAMETER => Some(false),
                // The process exists but is another user's.
                ERROR_ACCESS_DENIED => Some(true),
                _ => None,
            };
        }
        let mut code = 0u32;
        let read = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        if read == 0 {
            return None;
        }
        // A process that has exited but whose handle another process still holds can be
        // opened; its exit code says it has ended. A process that exits with 259 itself reads
        // as alive, the documented ambiguity of STILL_ACTIVE.
        Some(code == STILL_ACTIVE as u32)
    }
}

#[cfg(not(any(unix, windows)))]
fn alive(_pid: u32) -> Option<bool> {
    None
}

/// The host's name as the records store it.
pub fn local_hostname() -> String {
    #[cfg(unix)]
    {
        let mut buffer = [0u8; 256];
        // SAFETY: the buffer is valid for its length; gethostname NUL-terminates within it.
        let result =
            unsafe { libc::gethostname(buffer.as_mut_ptr() as *mut libc::c_char, buffer.len()) };
        if result == 0 {
            let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
            return String::from_utf8_lossy(&buffer[..end]).into_owned();
        }
    }
    hostname_from_environment(|name| std::env::var(name).ok())
}

/// The host the environment names, where the system call is not used or fails: Windows names it
/// in COMPUTERNAME, the shells elsewhere in HOSTNAME; unset or empty is `localhost`.
fn hostname_from_environment(lookup: impl Fn(&str) -> Option<String>) -> String {
    let name = if cfg!(windows) {
        "COMPUTERNAME"
    } else {
        "HOSTNAME"
    };
    lookup(name)
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "localhost".to_string())
}

#[cfg(test)]
mod environment_tests {
    use super::hostname_from_environment;

    /// The fallback reads the platform's own variable, and an unset or empty one is `localhost`,
    /// never an empty name that every host would share.
    #[test]
    fn the_fallback_host_is_the_platform_variable_or_localhost() {
        let expected = if cfg!(windows) {
            "COMPUTERNAME"
        } else {
            "HOSTNAME"
        };
        let named = hostname_from_environment(|name| (name == expected).then(|| "node-7".into()));
        assert_eq!(named, "node-7");
        assert_eq!(
            hostname_from_environment(|_| Some(String::new())),
            "localhost"
        );
        assert_eq!(hostname_from_environment(|_| None), "localhost");
    }
}

#[cfg(all(test, unix))]
mod tests {
    #[test]
    fn a_process_of_another_user_is_alive_and_a_free_pid_is_not() {
        // pid 1 always exists; to anyone but root it is another user's (EPERM).
        assert_eq!(super::alive(1), Some(true));
        assert_eq!(super::alive(std::process::id()), Some(true));
        // The largest pid the kernel would never hand out.
        assert_eq!(super::alive(i32::MAX as u32), Some(false));
    }
}
