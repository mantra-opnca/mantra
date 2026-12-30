//! The job contract (issue #189, `docs/job-contract.md`): what a submitted analysis leaves on disk,
//! how its state is read back, and the live feed a reader tails.
//!
//! A job is a directory. Its records are written once each (`request.json` by the submitter,
//! `supervisor.json` and `exit.json` by the supervisor), its live feed is the command's own
//! `mantra.progress-event/v1alpha1` stream, and its state is a function of the files present,
//! never a field something keeps up to date. Nothing here runs a job: the supervisor arm is the
//! `mantra` binary's, and this crate is what it and every reader agree on.

pub mod atomic;
pub mod checkpoint;
pub mod directory;
pub mod preview;
pub mod progress_event;
pub mod record;
pub mod remote;
pub mod root;
pub mod state;
pub mod tail;

pub use atomic::{write_file_atomically, write_json_atomically};
pub use checkpoint::Checkpoint;
pub use directory::{
    create_job_directory, create_job_directory_at, injected_flags, list_jobs, reconcile_lost,
    request_cancel, reserved_flag, resolve_job, JobStatus, ProgressSummary, UnreadableFile,
    JOB_STATUS_SCHEMA, RESERVED_FLAGS,
};
pub use preview::{
    FitPreview, PreviewInput, PreviewSetting, PreviewStatus, RequestPreview, REQUEST_PREVIEW_SCHEMA,
};
pub use record::{
    ExitOutcome, ExternalIds, JobExit, JobId, JobRequest, JobResult, JobSupervisorRecord,
    LastProgress, ProjectActivity, ProjectBinding, Submitter, JOB_EXIT_SCHEMA, JOB_REQUEST_SCHEMA,
    JOB_SUPERVISOR_SCHEMA,
};
pub use remote::{
    last_observation, observations, record_observation, JobResources, RemoteObservation,
    RemoteRecord, RemoteState, SubmissionOutcome, SubmitAttempt, JOB_REMOTE_SCHEMA, REMOTE_FILE,
    REMOTE_SCRIPT_FILE, REMOTE_STATUS_FILE, RESOLVED_PROFILE_FILE,
};
pub use root::{jobs_root, JobsRootSource, ResolvedJobsRoot};
pub use state::{job_state, JobFiles, JobState};
pub use tail::{PhaseRecord, ProgressTail};

/// A request record for the crate's own tests: a `simulate` of two paths under `dir`.
#[cfg(test)]
pub(crate) fn fixtures_request(dir: &std::path::Path) -> JobRequest {
    JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse(dir.file_name().unwrap().to_str().unwrap()).unwrap(),
        created_at: "2026-10-17T14:18:32Z".into(),
        argv: vec![
            "mantra".into(),
            "simulate".into(),
            "m.json".into(),
            "e.json".into(),
        ],
        cwd: dir.display().to_string(),
        result: JobResult::Output {
            path: dir.join("out.json").display().to_string(),
        },
        submitted_by: Submitter {
            frontend: "test".into(),
            pid: 1,
            hostname: "test".into(),
        },
        project: None,
        external: None,
    }
}
