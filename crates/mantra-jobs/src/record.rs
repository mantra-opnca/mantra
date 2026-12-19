//! The three records of a job directory and the job id.

use crate::progress_event::{EventKind, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

pub const JOB_REQUEST_SCHEMA: &str = "mantra.job-request/v1alpha1";
pub const JOB_SUPERVISOR_SCHEMA: &str = "mantra.job-supervisor/v1alpha1";
pub const JOB_EXIT_SCHEMA: &str = "mantra.job-exit/v1alpha1";

/// The file names inside a job directory.
pub const REQUEST_FILE: &str = "request.json";
pub const SUPERVISOR_FILE: &str = "supervisor.json";
pub const EXIT_FILE: &str = "exit.json";
pub const PROGRESS_FILE: &str = "progress.jsonl";
pub const STDOUT_FILE: &str = "stdout.log";
pub const STDERR_FILE: &str = "stderr.log";
pub const CANCEL_FILE: &str = "cancel";
/// The job directories a driver job started, one absolute path per line, each written before its
/// supervisor is started (issue #176): cancelling the driver cancels every one of them, since
/// each runs in its own session where the driver's process group does not reach.
pub const CHILDREN_FILE: &str = "children";

/// A job's identity and its directory name: `<command>-<yyyymmdd>-<hhmmss>-<4 hex>`
/// (`fit-20261017-141832-9c3f`). Readable, time-sortable within one root, and the whole string
/// is the identity: a project's attempt of the same job carries the same id.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct JobId(String);

impl JobId {
    /// A new id for `command` at `now`, salted with `salt` (the submitter's pid and a counter are
    /// enough: two submissions of one command in the same second from one process differ).
    pub fn new(command: &str, now: SystemTime, salt: u64) -> Self {
        let seconds = now
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let nanos = now
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let (date, time) = civil(seconds);
        // A mix of the sub-second time and the salt; uniqueness within a root is what the id
        // promises, and a collision is refused by the directory creation, not by this value. Every
        // bit of each input reaches the suffix: the clock's sub-second part is often whole
        // microseconds, and a multiply kept only its low bits, which dropped the salt and left
        // about 8192 suffixes within a second.
        let mixed = finalize(seconds ^ finalize(nanos ^ finalize(salt)));
        Self(format!("{command}-{date}-{time}-{:04x}", mixed >> 48))
    }

    /// Accepts a string in the id's form.
    pub fn parse(text: &str) -> Result<Self, String> {
        let parts: Vec<&str> = text.rsplitn(4, '-').collect();
        if parts.len() != 4 {
            return Err(format!(
                "job id `{text}` is not <command>-<yyyymmdd>-<hhmmss>-<4 hex>"
            ));
        }
        let (hex, time, date, command) = (parts[0], parts[1], parts[2], parts[3]);
        let ok = command
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            && !command.is_empty()
            && date.len() == 8
            && date.chars().all(|c| c.is_ascii_digit())
            && time.len() == 6
            && time.chars().all(|c| c.is_ascii_digit())
            && hex.len() == 4
            && hex.chars().all(|c| c.is_ascii_hexdigit());
        if ok {
            Ok(Self(text.to_string()))
        } else {
            Err(format!(
                "job id `{text}` is not <command>-<yyyymmdd>-<hhmmss>-<4 hex>"
            ))
        }
    }

    /// The subcommand the id was made for.
    pub fn command(&self) -> &str {
        let text = self.0.as_str();
        let mut end = text.len();
        for _ in 0..3 {
            end = text[..end].rfind('-').unwrap_or(0);
        }
        &text[..end]
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// `yyyymmdd` and `hhmmss` of a Unix time, UTC (Howard Hinnant's civil-from-days).
fn civil(seconds: u64) -> (String, String) {
    let days = (seconds / 86_400) as i64;
    let rem = seconds % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (
        format!("{y:04}{m:02}{d:02}"),
        format!("{:02}{:02}{:02}", rem / 3600, (rem % 3600) / 60, rem % 60),
    )
}

/// Where the command's result goes. stdout never carries a job's result: a job is submitted
/// with `--bundle` or `--output`, and the submitter refuses one with neither; a project job's
/// result is a run record in the project (`docs/project-contract.md` section 7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum JobResult {
    /// A run bundle directory (`--bundle PATH`).
    Bundle { path: String },
    /// A single result file (`--output PATH`), for a command that writes no bundle.
    Output { path: String },
    /// A `mantra.run-record/v1alpha1` in a project's store: `run-<job id>`, so the record's name
    /// is known before the command runs and a registrar finds it without a search. `project` is
    /// the root the submitter resolved, a locator and never the identity.
    RunRecord { project: String, run_id: String },
}

impl JobResult {
    /// The path of a bundle or output result; the record's manifest path, relative to the
    /// project root, for a run record.
    pub fn path(&self) -> String {
        match self {
            Self::Bundle { path } | Self::Output { path } => path.clone(),
            Self::RunRecord { project, run_id } => {
                format!("{project}/manifests/runs/{run_id}.json")
            }
        }
    }

    /// Whether the result exists on disk.
    pub fn is_present(&self) -> bool {
        std::path::Path::new(&self.path()).exists()
    }
}

impl LastProgress {
    /// The last event a feed holds, as the exit record states it.
    pub fn of_event(event: &crate::progress_event::ProgressEvent) -> Self {
        Self {
            status: event.status,
            sequence: event.sequence,
            event: event.event,
        }
    }
}

/// Who submitted the job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Submitter {
    /// `mantra`, `mantra-ui`, `mantra-r`, ...
    pub frontend: String,
    pub pid: u32,
    pub hostname: String,
}

/// The project a job belongs to, when it has one: its analysis identity (issue #274). A one-off
/// job carries none.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectBinding {
    /// The project root the submitter resolved; a locator, never the identity.
    pub root: String,
    /// `mantra.analysis/v1alpha1` id.
    pub analysis_id: String,
    /// The project activity this job is one member of, where it is one (issue #176: a tuning
    /// sweep's trial). The registrar copies it onto the attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activity: Option<ProjectActivity>,
}

/// Where a job sits in a project activity that runs many jobs (issue #176): the activity's
/// record, the member of it the job serves and the job's role for that member. It is provenance
/// a reader follows from the attempt to the activity; it is never part of an identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectActivity {
    /// The kind of activity: `tuning`.
    pub kind: String,
    /// The activity's record, by id (a tuning inventory, `tinv:<64 hex>`).
    pub record: String,
    /// The member of the activity the job serves (a tuning candidate's key).
    pub member: String,
    /// The job's role for that member (`full`, `train`, `score`).
    pub role: String,
    /// The fold of a held-out role, counted from zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<u32>,
    /// An earlier attempt of the same member and role that this job runs again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerun_of: Option<String>,
}

/// An external project manager's own identifiers for a piece of work (a project manager or a
/// workflow engine), kept namespaced beside MANTRA's and never used as identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExternalIds {
    pub manager: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

/// `request.json`: written once by the submitter, before the supervisor is started.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra job request")]
pub struct JobRequest {
    /// Always `mantra.job-request/v1alpha1`.
    pub schema_version: String,
    pub job_id: JobId,
    /// RFC 3339 UTC.
    pub created_at: String,
    /// The user's argv, `mantra` first, every path made absolute. No `--progress*`, `-q` or
    /// `-v` flag: the supervisor injects the live feed's and refuses a request that carries one.
    pub argv: Vec<String>,
    pub cwd: String,
    pub result: JobResult,
    pub submitted_by: Submitter,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<ProjectBinding>,
    /// The ids the submitting manager gave this work, as it gave them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<ExternalIds>,
}

/// `supervisor.json`: written once by the supervisor after it started the command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra job supervisor record")]
pub struct JobSupervisorRecord {
    /// Always `mantra.job-supervisor/v1alpha1`.
    pub schema_version: String,
    pub supervisor_pid: u32,
    pub child_pid: u32,
    /// The command's process group on unix; absent where there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_pgid: Option<i64>,
    /// RFC 3339 UTC.
    pub started_at: String,
    pub hostname: String,
    pub mantra_version: String,
}

/// How the command ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExitOutcome {
    Exited {
        code: i32,
    },
    Signaled {
        signal: i32,
    },
    /// Written by an explicit reconcile, never by a reader: the supervisor died without an exit
    /// record and the reason the reconciler gives is kept.
    Lost {
        reason: String,
    },
}

/// The last event the supervisor saw on the live feed when the command ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LastProgress {
    pub status: Status,
    pub sequence: u64,
    pub event: EventKind,
}

/// `exit.json`: written last, once, by the supervisor (or by a reconcile, as `lost`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra job exit record")]
pub struct JobExit {
    /// Always `mantra.job-exit/v1alpha1`.
    pub schema_version: String,
    /// RFC 3339 UTC.
    pub ended_at: String,
    pub outcome: ExitOutcome,
    /// A cancellation was requested before the command ended.
    pub cancelled: bool,
    /// The request's result path existed when the command ended.
    pub result_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_progress: Option<LastProgress>,
}

/// SplitMix64's finalizer: a bijection on 64 bits in which every input bit moves every output bit.
fn finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_id_is_readable_sortable_and_names_its_command() {
        let at = UNIX_EPOCH + std::time::Duration::from_secs(1_792_000_000);
        let id = JobId::new("fit-group", at, 7);
        assert!(id.as_str().starts_with("fit-group-20261014-"), "{id}");
        assert_eq!(id.command(), "fit-group");
        assert_eq!(JobId::parse(id.as_str()).unwrap(), id);
        let later = JobId::new("fit-group", at + std::time::Duration::from_secs(1), 7);
        assert!(later > id);
        assert!(JobId::parse("fit-2026-017").is_err());
        assert!(JobId::parse("fit-20261017-141832-9c3f").is_ok());
    }

    #[test]
    fn the_salt_and_every_sub_second_bit_reach_the_suffix() {
        use std::collections::BTreeSet;
        // A clock that reads whole microseconds, as macOS's does, at one instant.
        let at = UNIX_EPOCH + std::time::Duration::from_micros(1_792_000_000_123_456);
        let by_salt: BTreeSet<_> = (0..512u64)
            .map(|pid| JobId::new("import", at, 40_000 + pid))
            .collect();
        assert!(
            by_salt.len() > 500,
            "{} suffixes of 512 salts",
            by_salt.len()
        );
        // The job directory's retry step moves the suffix.
        let first = JobId::new("import", at, 40_000);
        let retried = JobId::new("import", at, 40_000u64.wrapping_add(0x9E37_79B9));
        assert_ne!(first, retried);
        let by_micros: BTreeSet<_> = (0..4096u64)
            .map(|us| JobId::new("import", at + std::time::Duration::from_micros(us), 7))
            .filter(|id| id.as_str().contains("-20261014-"))
            .map(|id| id.as_str().rsplit('-').next().unwrap().to_string())
            .collect();
        assert!(
            by_micros.len() > 3900,
            "{} suffixes of 4096 microseconds",
            by_micros.len()
        );
    }

    #[test]
    fn civil_dates_are_right_across_a_leap_day() {
        assert_eq!(civil(0), ("19700101".into(), "000000".into()));
        // 2024-02-29T23:59:59Z
        assert_eq!(civil(1_709_251_199), ("20240229".into(), "235959".into()));
        assert_eq!(civil(1_709_251_200), ("20240301".into(), "000000".into()));
    }
}
