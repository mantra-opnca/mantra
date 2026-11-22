//! A job directory from the outside: creating one under a root, listing a root, resolving a
//! job by id or path, requesting a cancellation and reconciling a lost one. Nothing here runs a
//! command or writes `supervisor.json`; those are the supervisor's (`docs/job-contract.md`
//! section 3).

use crate::atomic::write_json_atomically;
use crate::record::{
    ExitOutcome, JobExit, JobId, JobRequest, JobResult, CANCEL_FILE, EXIT_FILE, JOB_EXIT_SCHEMA,
    PROGRESS_FILE, REQUEST_FILE,
};
use crate::state::{job_state, JobFiles, JobState};
use crate::tail::ProgressTail;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const JOB_STATUS_SCHEMA: &str = "mantra.job-status/v1alpha1";

/// Creates `<root>/<job id>/` for `command` at the current time, salting the id until a free
/// directory name is found: the directory creation is what makes an id unique within a root.
pub fn create_job_directory(root: &Path, command: &str) -> std::io::Result<(JobId, PathBuf)> {
    create_job_directory_at(root, command, SystemTime::now)
}

/// [`create_job_directory`] with the clock supplied, so that two jobs created at one instant
/// (which the salt separates) can be made on purpose.
pub fn create_job_directory_at(
    root: &Path,
    command: &str,
    now: impl Fn() -> SystemTime,
) -> std::io::Result<(JobId, PathBuf)> {
    fs::create_dir_all(root)?;
    let mut salt = u64::from(std::process::id());
    loop {
        let id = JobId::new(command, now(), salt);
        let dir = root.join(id.as_str());
        match fs::create_dir(&dir) {
            Ok(()) => return Ok((id, dir)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                salt = salt.wrapping_add(0x9E37_79B9);
            }
            Err(error) => return Err(error),
        }
    }
}

/// The flags a request's argv may not carry: the supervisor injects the live feed's own.
pub const RESERVED_FLAGS: &[&str] = &[
    "--progress",
    "--progress-format",
    "--progress-file",
    "--progress-interval",
    "--progress-destination",
    "--progress-color",
    "--verbosity",
    "--quiet",
    "--verbose",
    "-q",
    "-v",
];

/// The first reserved flag an argv carries, if any (`--flag` and `--flag=value` alike).
pub fn reserved_flag(argv: &[String]) -> Option<&str> {
    argv.iter().find_map(|arg| {
        let name = arg.split_once('=').map(|(n, _)| n).unwrap_or(arg);
        RESERVED_FLAGS.iter().copied().find(|flag| *flag == name)
    })
}

/// The feed flags the supervisor injects after the request's argv.
pub fn injected_flags(progress_file: &Path) -> Vec<String> {
    vec![
        "--progress".into(),
        "on".into(),
        "--progress-format".into(),
        "jsonl".into(),
        "--progress-file".into(),
        progress_file.display().to_string(),
        "--progress-interval".into(),
        "500ms".into(),
        "--verbosity".into(),
        "verbose".into(),
    ]
}

/// Resolves `JOB` to a job directory: a path to a directory holding `request.json`, else
/// `<root>/<JOB>`. The error names both places looked.
pub fn resolve_job(root: &Path, job: &str) -> Result<PathBuf, String> {
    let as_path = Path::new(job);
    if as_path.is_dir() && as_path.join(REQUEST_FILE).is_file() {
        return Ok(as_path.to_path_buf());
    }
    let under_root = root.join(job);
    if under_root.is_dir() && under_root.join(REQUEST_FILE).is_file() {
        return Ok(under_root);
    }
    Err(format!(
        "`{job}` is neither a job directory (holding {REQUEST_FILE}) nor a job under {}",
        root.display()
    ))
}

/// Requests a cancellation: creates `cancel`. Idempotent. The supervisor acts on it; a job that
/// has already ended is reported as such and the file is still left, so the record says a
/// cancellation was asked for.
pub fn request_cancel(dir: &Path) -> std::io::Result<JobState> {
    let files = JobFiles::read(dir);
    let before = job_state(&files);
    if !dir.join(CANCEL_FILE).exists() {
        fs::write(dir.join(CANCEL_FILE), b"")?;
    }
    Ok(before)
}

/// Writes an `exit.json` with `lost {reason}` for a job whose supervisor is gone without one
/// (`docs/job-contract.md` section 2). Refuses, by state, a job that is running or already has
/// an exit record: a reader never overwrites what the supervisor wrote.
pub fn reconcile_lost(dir: &Path, reason: &str, ended_at: String) -> Result<JobExit, String> {
    let files = JobFiles::read(dir);
    let state = job_state(&files);
    if files.exit.is_some() {
        return Err(format!(
            "{}: exit.json is present ({}); nothing to reconcile",
            dir.display(),
            state.word()
        ));
    }
    if let Some((name, error)) = files.unreadable.iter().find(|(name, _)| name == EXIT_FILE) {
        return Err(format!(
            "{}: {name} is present but does not parse ({error}); move it aside before reconciling",
            dir.display()
        ));
    }
    match state {
        JobState::Unknown => {}
        other => {
            return Err(format!(
                "{}: the job is {}; only an unknown job (a supervisor record and no exit record, the supervisor dead or elsewhere) is reconciled",
                dir.display(),
                other.word()
            ))
        }
    }
    let mut tail = ProgressTail::new(1);
    let _ = tail.read_from(&dir.join(PROGRESS_FILE));
    let exit = JobExit {
        schema_version: JOB_EXIT_SCHEMA.into(),
        ended_at,
        outcome: ExitOutcome::Lost {
            reason: reason.to_string(),
        },
        cancelled: files.cancel_requested,
        result_present: files
            .request
            .as_ref()
            .map(|r| r.result.is_present())
            .unwrap_or(false),
        last_progress: tail
            .last_event
            .as_ref()
            .map(crate::record::LastProgress::of_event),
    };
    write_json_atomically(&dir.join(EXIT_FILE), &exit).map_err(|e| e.to_string())?;
    Ok(exit)
}

/// What `mantra job status` and `mantra job list` print for one job: the three records as read,
/// the state they imply, what the feed last said and what could not be read. A report, never a
/// stored field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra job status")]
pub struct JobStatus {
    /// Always `mantra.job-status/v1alpha1`.
    pub schema_version: String,
    pub directory: String,
    pub state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<JobRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supervisor: Option<crate::record::JobSupervisorRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<JobExit>,
    /// Whether the supervisor is alive on this host; absent where it cannot be asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supervisor_alive: Option<bool>,
    pub cancel_requested: bool,
    /// The request's result path exists now.
    pub result_present: bool,
    /// The feed's last event, phases completed and iterations seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<ProgressSummary>,
    /// Files present that did not parse, by name and error.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreadable: Vec<UnreadableFile>,
    /// A job at another site: its submission record and the last observation of it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote: Option<crate::remote::RemoteRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_status: Option<crate::remote::RemoteObservation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnreadableFile {
    pub file: String,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProgressSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    pub phases_completed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_phase: Option<String>,
    pub iterations_seen: u64,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<crate::record::LastProgress>,
    pub warnings: usize,
    pub unparsed_lines: u64,
}

impl JobStatus {
    /// Reads a job directory into its report.
    pub fn read(dir: &Path) -> Self {
        let files = JobFiles::read(dir);
        let progress_file = dir.join(PROGRESS_FILE);
        let progress = if progress_file.exists() {
            let mut tail = ProgressTail::new(1);
            let _ = tail.read_from(&progress_file);
            Some(ProgressSummary {
                command: tail.command.clone(),
                phases_completed: tail
                    .phases
                    .iter()
                    .filter(|p| p.completed_ms.is_some())
                    .count(),
                current_phase: tail.current_phase().map(|p| p.name.clone()),
                iterations_seen: tail.iterations_seen,
                elapsed_ms: tail.elapsed_ms(),
                last: tail
                    .last_event
                    .as_ref()
                    .map(crate::record::LastProgress::of_event),
                warnings: tail.warnings.len(),
                unparsed_lines: tail.unparsed_lines,
            })
        } else {
            None
        };
        Self {
            schema_version: JOB_STATUS_SCHEMA.into(),
            directory: dir.display().to_string(),
            state: job_state(&files),
            result_present: files
                .request
                .as_ref()
                .map(|r| r.result.is_present())
                .unwrap_or(false),
            remote: files.remote,
            remote_status: files.remote_status,
            request: files.request,
            supervisor: files.supervisor,
            exit: files.exit,
            supervisor_alive: files.supervisor_alive,
            cancel_requested: files.cancel_requested,
            progress,
            unreadable: files
                .unreadable
                .into_iter()
                .map(|(file, error)| UnreadableFile { file, error })
                .collect(),
        }
    }

    pub fn job_id(&self) -> Option<&JobId> {
        self.request.as_ref().map(|r| &r.job_id)
    }

    pub fn result(&self) -> Option<&JobResult> {
        self.request.as_ref().map(|r| &r.result)
    }
}

/// Every job directory one level under `root` (a directory holding `request.json`), oldest
/// first by name, which is by time for ids of one command. A root that does not exist lists
/// nothing; a directory under it that is not a job is left out.
pub fn list_jobs(root: &Path) -> std::io::Result<Vec<JobStatus>> {
    let mut dirs: Vec<PathBuf> = match fs::read_dir(root) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.join(REQUEST_FILE).is_file())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error),
    };
    dirs.sort();
    Ok(dirs.iter().map(|dir| JobStatus::read(dir)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantra-jobs-directory-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_job_directory_is_created_under_the_root_with_its_id_as_name() {
        let root = scratch("create").join("jobs");
        let (id, dir) = create_job_directory(&root, "simulate").unwrap();
        assert_eq!(dir, root.join(id.as_str()));
        assert!(dir.is_dir());
        assert_eq!(id.command(), "simulate");
        // A second one in the same second gets another name.
        let (other, _) = create_job_directory(&root, "simulate").unwrap();
        assert_ne!(other, id);
        let _ = fs::remove_dir_all(root.parent().unwrap());
    }

    #[test]
    fn a_reserved_flag_is_found_in_either_spelling() {
        let argv = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(reserved_flag(&argv(&["mantra", "fit", "m", "e"])), None);
        assert_eq!(
            reserved_flag(&argv(&["mantra", "fit", "--progress=on"])),
            Some("--progress")
        );
        assert_eq!(reserved_flag(&argv(&["mantra", "fit", "-v"])), Some("-v"));
        assert_eq!(
            reserved_flag(&argv(&["mantra", "fit", "--quiet"])),
            Some("--quiet")
        );
    }

    #[test]
    fn a_job_is_resolved_by_path_or_under_the_root_and_a_missing_one_names_both() {
        let root = scratch("resolve");
        let dir = root.join("fit-20261017-141832-9c3f");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(REQUEST_FILE), b"{}").unwrap();
        assert_eq!(resolve_job(&root, "fit-20261017-141832-9c3f").unwrap(), dir);
        assert_eq!(resolve_job(&root, &dir.display().to_string()).unwrap(), dir);
        let error = resolve_job(&root, "fit-20261017-141832-0000").unwrap_err();
        assert!(error.contains(REQUEST_FILE) && error.contains(&root.display().to_string()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reconcile_writes_a_lost_exit_only_for_an_unknown_job() {
        let root = scratch("reconcile");
        let dir = root.join("fit-20261017-141832-9c3f");
        fs::create_dir_all(&dir).unwrap();
        // Submitted only: nothing to reconcile.
        let request = crate::fixtures_request(&dir);
        write_json_atomically(&dir.join(REQUEST_FILE), &request).unwrap();
        let refused =
            reconcile_lost(&dir, "power loss", "2026-10-18T00:00:00Z".into()).unwrap_err();
        assert!(refused.contains("submitted"), "{refused}");
        // A supervisor record naming another host: unknown, reconciled with the reason kept.
        let supervisor = crate::record::JobSupervisorRecord {
            schema_version: crate::record::JOB_SUPERVISOR_SCHEMA.into(),
            supervisor_pid: 1,
            child_pid: 2,
            child_pgid: None,
            started_at: "2026-10-17T14:18:33Z".into(),
            hostname: "another-host".into(),
            mantra_version: "0".into(),
        };
        write_json_atomically(&dir.join(crate::record::SUPERVISOR_FILE), &supervisor).unwrap();
        assert_eq!(job_state(&JobFiles::read(&dir)), JobState::Unknown);
        let exit = reconcile_lost(&dir, "power loss", "2026-10-18T00:00:00Z".into()).unwrap();
        assert_eq!(
            exit.outcome,
            ExitOutcome::Lost {
                reason: "power loss".into()
            }
        );
        // Still unknown, never a failure, and a second reconcile is refused.
        let status = JobStatus::read(&dir);
        assert_eq!(status.state, JobState::Unknown);
        assert!(reconcile_lost(&dir, "again", "2026-10-18T00:00:00Z".into())
            .unwrap_err()
            .contains("nothing to reconcile"));
        // A half-written exit record is named and blocks a reconcile.
        fs::write(
            dir.join(EXIT_FILE),
            b"{\"schema_version\": \"mantra.job-exit/v1alpha1\", \"ended",
        )
        .unwrap();
        let status = JobStatus::read(&dir);
        assert_eq!(status.state, JobState::Unknown);
        assert_eq!(status.unreadable.len(), 1);
        assert_eq!(status.unreadable[0].file, EXIT_FILE);
        assert!(reconcile_lost(&dir, "x", "2026-10-18T00:00:00Z".into())
            .unwrap_err()
            .contains("does not parse"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn listing_a_root_reads_each_job_and_skips_what_is_not_one() {
        let root = scratch("list");
        for name in ["fit-20261017-141832-9c3f", "fit-20261017-141900-0001"] {
            let dir = root.join(name);
            fs::create_dir_all(&dir).unwrap();
            write_json_atomically(&dir.join(REQUEST_FILE), &crate::fixtures_request(&dir)).unwrap();
        }
        fs::create_dir_all(root.join("not-a-job")).unwrap();
        let listed = list_jobs(&root).unwrap();
        assert_eq!(listed.len(), 2);
        assert!(listed[0].directory.ends_with("fit-20261017-141832-9c3f"));
        assert_eq!(listed[0].state, JobState::Submitted);
        assert!(list_jobs(&root.join("absent")).unwrap().is_empty());
        let before = request_cancel(&root.join("fit-20261017-141832-9c3f")).unwrap();
        assert_eq!(before, JobState::Submitted);
        assert!(JobStatus::read(&root.join("fit-20261017-141832-9c3f")).cancel_requested);
        let _ = fs::remove_dir_all(&root);
    }
}
