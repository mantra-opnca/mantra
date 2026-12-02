//! Branches of the job directory, state, root and tail modules the other tests leave unreached:
//! the status report's accessors, the listing and creation refusals, a foreign host's liveness,
//! the process environment, a completed phase that names none, and two jobs created at one instant.

// Off Unix the tests that use some of these are compiled out (issue #294).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_jobs::progress_event::{EventKind, Level, ProgressEvent, Status};
use mantra_jobs::record::REQUEST_FILE;
use mantra_jobs::root::process_env;
use mantra_jobs::state::{local_hostname, process_alive};
use mantra_jobs::{
    create_job_directory, create_job_directory_at, list_jobs, write_json_atomically, JobId,
    JobRequest, JobResult, JobStatus, ProgressTail, Submitter, JOB_REQUEST_SCHEMA,
};
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-jobs-directory-branches-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn request(dir: &Path, id: &str) -> JobRequest {
    JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse(id).unwrap(),
        created_at: "2026-10-17T14:18:32Z".into(),
        argv: vec!["mantra".into(), "simulate".into()],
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

#[test]
fn a_status_report_names_its_request_id_and_result_and_a_bare_directory_names_neither() {
    let root = scratch("accessors");
    let id = "simulate-20261017-141832-9c3f";
    let dir = root.join(id);
    fs::create_dir_all(&dir).unwrap();
    write_json_atomically(&dir.join(REQUEST_FILE), &request(&dir, id)).unwrap();

    let status = JobStatus::read(&dir);
    assert_eq!(status.job_id().map(JobId::as_str), Some(id));
    assert_eq!(
        status.result(),
        Some(&JobResult::Output {
            path: dir.join("out.json").display().to_string()
        })
    );
    assert!(!status.result_present);

    let bare = root.join("bare");
    fs::create_dir_all(&bare).unwrap();
    let empty = JobStatus::read(&bare);
    assert_eq!(empty.job_id(), None);
    assert_eq!(empty.result(), None);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_jobs_root_that_is_a_file_is_an_error_not_an_empty_listing() {
    let root = scratch("listing");
    let file = root.join("not-a-directory");
    fs::write(&file, b"x").unwrap();
    let error = list_jobs(&file).unwrap_err();
    assert_ne!(error.kind(), std::io::ErrorKind::NotFound);
    // A root that does not exist lists nothing.
    assert!(list_jobs(&root.join("absent")).unwrap().is_empty());
    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn a_job_directory_that_cannot_be_created_returns_the_creation_error() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("readonly").join("jobs");
    fs::create_dir_all(&root).unwrap();
    fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).unwrap();
    let outcome = create_job_directory(&root, "simulate");
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
    // A process allowed to write anywhere (root) creates the directory; anyone else is refused.
    match outcome {
        Err(error) => {
            assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
            assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        }
        Ok((id, dir)) => assert_eq!(dir, root.join(id.as_str())),
    }
    let _ = fs::remove_dir_all(root.parent().unwrap());
}

#[test]
fn a_process_on_another_host_cannot_be_asked_whether_it_is_alive() {
    let own = std::process::id();
    assert_eq!(process_alive(own, &local_hostname()), Some(true));
    let foreign = format!("{}-elsewhere", local_hostname());
    assert_eq!(process_alive(own, &foreign), None);
}

#[test]
fn the_process_environment_reads_a_set_variable_and_not_an_unset_one() {
    assert_eq!(process_env("PATH"), std::env::var("PATH").ok());
    assert!(process_env("PATH").is_some());
    assert_eq!(
        process_env("MANTRA_JOBS_DIRECTORY_BRANCHES_SURELY_UNSET_VARIABLE"),
        None
    );
}

#[test]
fn a_completed_phase_that_names_no_phase_leaves_the_phases_and_is_the_last_event() {
    let mut tail = ProgressTail::new(2);
    let mut started = ProgressEvent::new(
        EventKind::PhaseStarted,
        Level::Normal,
        Status::Running,
        "fit",
    );
    started.phase = Some("fit".into());
    started.sequence = 1;
    let mut unnamed = ProgressEvent::new(
        EventKind::PhaseCompleted,
        Level::Normal,
        Status::Running,
        "fit",
    );
    unnamed.sequence = 2;
    unnamed.elapsed_ms = 200;
    let lines = format!(
        "{}\n{}\n",
        serde_json::to_string(&started).unwrap(),
        serde_json::to_string(&unnamed).unwrap()
    );
    assert_eq!(tail.feed(lines.as_bytes()), 2);
    assert_eq!(tail.phases.len(), 1);
    assert_eq!(tail.phases[0].completed_ms, None);
    assert_eq!(tail.current_phase().map(|p| p.name.as_str()), Some("fit"));
    assert_eq!(tail.last_event.as_ref().map(|e| e.sequence), Some(2));
}

#[test]
fn two_jobs_created_at_one_instant_get_different_directories() {
    let root = scratch("one-instant");
    let instant = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_790_000_000);
    let (first, first_dir) = create_job_directory_at(&root, "fit", || instant).unwrap();
    let (second, second_dir) = create_job_directory_at(&root, "fit", || instant).unwrap();
    assert_ne!(
        first, second,
        "the salt separates two ids made at one instant"
    );
    assert_ne!(first_dir, second_dir);
    assert!(first_dir.is_dir() && second_dir.is_dir());
    let _ = fs::remove_dir_all(&root);
}
