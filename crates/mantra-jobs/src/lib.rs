//! The job contract (issue #189, `docs/job-contract.md`): what a submitted analysis leaves on disk,
//! how its state is read back, and the live feed a reader tails.
//!
//! A job is a directory. Its records are written once each (`request.json` by the submitter,
//! `supervisor.json` and `exit.json` by the supervisor), its live feed is the command's own
//! `mantra.progress-event/v1alpha1` stream, and its state is a function of the files present,
//! never a field something keeps up to date. Nothing here runs a job: the supervisor arm is the
//! `mantra` binary's, and this crate is what it and every reader agree on.

pub mod atomic;
pub mod progress_event;
pub mod record;
pub mod root;
pub mod state;
pub mod tail;

pub use atomic::{write_file_atomically, write_json_atomically};
pub use record::{
    ExitOutcome, JobExit, JobId, JobRequest, JobResult, JobSupervisorRecord, LastProgress,
    ProjectBinding, Submitter, JOB_EXIT_SCHEMA, JOB_REQUEST_SCHEMA, JOB_SUPERVISOR_SCHEMA,
};
pub use root::{jobs_root, JobsRootSource, ResolvedJobsRoot};
pub use state::{job_state, JobFiles, JobState};
pub use tail::{PhaseRecord, ProgressTail};
