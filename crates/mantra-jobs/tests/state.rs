use mantra_jobs::progress_event::{EventKind, Level, ProgressEvent, Status};
use mantra_jobs::{
    job_state, ExitOutcome, JobExit, JobFiles, JobId, JobRequest, JobResult, JobState,
    JobSupervisorRecord, LastProgress, ProgressTail, Submitter, JOB_EXIT_SCHEMA,
    JOB_REQUEST_SCHEMA, JOB_SUPERVISOR_SCHEMA,
};

fn request() -> JobRequest {
    JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse("fit-20261017-141832-9c3f").unwrap(),
        created_at: "2026-10-17T14:18:32Z".into(),
        argv: vec![
            "mantra".into(),
            "fit".into(),
            "/m.json".into(),
            "/e.json".into(),
        ],
        cwd: "/work".into(),
        result: JobResult::Bundle {
            path: "/work/run".into(),
        },
        submitted_by: Submitter {
            frontend: "mantra".into(),
            pid: 4242,
            hostname: "h".into(),
        },
        project: None,
        external: None,
    }
}

fn supervisor() -> JobSupervisorRecord {
    JobSupervisorRecord {
        schema_version: JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: 4243,
        child_pid: 4244,
        child_pgid: Some(4244),
        started_at: "2026-10-17T14:18:33Z".into(),
        hostname: "h".into(),
        mantra_version: "0.1.0".into(),
    }
}

fn exit(outcome: ExitOutcome, cancelled: bool, status: Option<Status>) -> JobExit {
    JobExit {
        schema_version: JOB_EXIT_SCHEMA.into(),
        ended_at: "2026-10-17T14:30:00Z".into(),
        outcome,
        cancelled,
        result_present: true,
        last_progress: status.map(|status| LastProgress {
            status,
            sequence: 9,
            event: match status {
                Status::Completed => EventKind::RunCompleted,
                Status::Partial => EventKind::RunPartial,
                Status::Failed => EventKind::RunFailed,
                Status::Running => EventKind::Progress,
            },
        }),
    }
}

#[test]
fn job_state_is_a_function_of_the_files_present() {
    let table: Vec<(JobFiles, JobState)> = vec![
        (JobFiles::default(), JobState::Submitted),
        (
            JobFiles {
                request: Some(request()),
                ..Default::default()
            },
            JobState::Submitted,
        ),
        (
            JobFiles {
                request: Some(request()),
                supervisor: Some(supervisor()),
                supervisor_alive: Some(true),
                ..Default::default()
            },
            JobState::Running,
        ),
        (
            JobFiles {
                request: Some(request()),
                supervisor: Some(supervisor()),
                supervisor_alive: Some(true),
                cancel_requested: true,
                ..Default::default()
            },
            JobState::Cancelling,
        ),
        (
            JobFiles {
                request: Some(request()),
                supervisor: Some(supervisor()),
                exit: Some(exit(
                    ExitOutcome::Exited { code: 0 },
                    false,
                    Some(Status::Completed),
                )),
                supervisor_alive: Some(false),
                ..Default::default()
            },
            JobState::Completed,
        ),
        (
            JobFiles {
                exit: Some(exit(
                    ExitOutcome::Exited { code: 1 },
                    false,
                    Some(Status::Failed),
                )),
                ..Default::default()
            },
            JobState::Failed,
        ),
        (
            JobFiles {
                exit: Some(exit(ExitOutcome::Signaled { signal: 15 }, true, None)),
                cancel_requested: true,
                ..Default::default()
            },
            JobState::Cancelled,
        ),
        (
            JobFiles {
                exit: Some(exit(ExitOutcome::Signaled { signal: 9 }, false, None)),
                ..Default::default()
            },
            JobState::Failed,
        ),
        (
            JobFiles {
                exit: Some(exit(
                    ExitOutcome::Lost {
                        reason: "host rebooted".into(),
                    },
                    false,
                    None,
                )),
                ..Default::default()
            },
            JobState::Unknown,
        ),
    ];
    for (files, expected) in table {
        assert_eq!(job_state(&files), expected, "{files:?}");
    }
}

#[test]
fn a_zero_exit_with_run_partial_is_partial_not_completed() {
    let files = JobFiles {
        request: Some(request()),
        supervisor: Some(supervisor()),
        exit: Some(exit(
            ExitOutcome::Exited { code: 0 },
            false,
            Some(Status::Partial),
        )),
        ..Default::default()
    };
    assert_eq!(job_state(&files), JobState::Partial);
    // A zero exit whose feed never said the run completed is not a success either.
    let silent = JobFiles {
        exit: Some(exit(ExitOutcome::Exited { code: 0 }, false, None)),
        ..Default::default()
    };
    assert_eq!(job_state(&silent), JobState::Failed);
}

#[test]
fn a_missing_exit_record_with_a_dead_supervisor_is_unknown_not_failed() {
    for alive in [Some(false), None] {
        let files = JobFiles {
            request: Some(request()),
            supervisor: Some(supervisor()),
            supervisor_alive: alive,
            ..Default::default()
        };
        assert_eq!(job_state(&files), JobState::Unknown);
        assert!(!JobState::Unknown.is_terminal());
    }
}

#[test]
fn a_job_directory_reads_back_its_records_and_names_an_unreadable_one() {
    let dir = std::env::temp_dir().join(format!("mantra-jobs-state-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("request.json"),
        serde_json::to_vec_pretty(&request()).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("supervisor.json"), b"{ not json").unwrap();
    let files = JobFiles::read(&dir);
    assert_eq!(files.request, Some(request()));
    assert!(files.supervisor.is_none());
    assert_eq!(files.unreadable.len(), 1);
    assert_eq!(files.unreadable[0].0, "supervisor.json");
    assert_eq!(job_state(&files), JobState::Submitted);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn event(kind: EventKind, sequence: u64, status: Status) -> ProgressEvent {
    let mut event = ProgressEvent::new(kind, Level::Normal, status, "fit");
    event.sequence = sequence;
    event.elapsed_ms = sequence * 100;
    event
}

#[test]
fn the_progress_tail_keeps_a_bounded_window_and_the_last_lifecycle_event() {
    let mut tail = ProgressTail::new(3);
    let mut lines = String::new();
    let mut started = event(EventKind::RunStarted, 1, Status::Running);
    started.started_unix_ms = Some(1_000);
    lines += &serde_json::to_string(&started).unwrap();
    lines += "\n";
    let mut phase = event(EventKind::PhaseStarted, 2, Status::Running);
    phase.phase = Some("fit".into());
    lines += &serde_json::to_string(&phase).unwrap();
    lines += "\n";
    for i in 0..5u64 {
        let mut iteration = event(EventKind::FitIteration, 3 + i, Status::Running);
        iteration.completed = Some(i);
        iteration.unit = Some("outer_iteration".into());
        lines += &serde_json::to_string(&iteration).unwrap();
        lines += "\n";
    }
    lines += "this is not json\n";
    // Feed in two pieces that split a line.
    let bytes = lines.as_bytes();
    let split = bytes.len() / 2;
    let first = tail.feed(&bytes[..split]);
    let second = tail.feed(&bytes[split..]);
    assert_eq!(first + second, 7);
    assert_eq!(tail.unparsed_lines, 1);
    assert_eq!(tail.command.as_deref(), Some("fit"));
    assert_eq!(tail.started_unix_ms, Some(1_000));
    assert_eq!(tail.iterations_seen, 5);
    assert_eq!(tail.iterations.len(), 3);
    assert_eq!(tail.iterations.front().unwrap().completed, Some(2));
    assert_eq!(tail.current_phase().map(|p| p.name.as_str()), Some("fit"));
    assert_eq!(tail.status(), Status::Running);
    assert!(tail.outcome.is_none());

    let mut done = event(EventKind::PhaseCompleted, 8, Status::Running);
    done.phase = Some("fit".into());
    let partial = event(EventKind::RunPartial, 9, Status::Partial);
    let more = format!(
        "{}\n{}\n",
        serde_json::to_string(&done).unwrap(),
        serde_json::to_string(&partial).unwrap()
    );
    tail.feed(more.as_bytes());
    assert!(tail.current_phase().is_none());
    assert_eq!(tail.phases[0].completed_ms, Some(800));
    assert_eq!(tail.status(), Status::Partial);
    assert_eq!(tail.outcome.as_ref().unwrap().event, EventKind::RunPartial);
    assert_eq!(tail.last_event.as_ref().unwrap().sequence, 9);
}

#[test]
fn the_progress_tail_reads_a_file_incrementally() {
    let dir = std::env::temp_dir().join(format!("mantra-jobs-tail-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("progress.jsonl");
    let mut tail = ProgressTail::new(10);
    assert_eq!(
        tail.read_from(&path).unwrap(),
        0,
        "a missing feed reads as empty"
    );
    let started = serde_json::to_string(&event(EventKind::RunStarted, 1, Status::Running)).unwrap();
    std::fs::write(&path, format!("{started}\n")).unwrap();
    assert_eq!(tail.read_from(&path).unwrap(), 1);
    assert_eq!(tail.read_from(&path).unwrap(), 0);
    let completed =
        serde_json::to_string(&event(EventKind::RunCompleted, 2, Status::Completed)).unwrap();
    std::fs::write(&path, format!("{started}\n{completed}\n")).unwrap();
    assert_eq!(tail.read_from(&path).unwrap(), 1);
    assert_eq!(tail.status(), Status::Completed);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_job_state_has_the_word_the_contract_names() {
    // The words are the contract (`docs/job-contract.md`); a live job's state depends on when
    // it is observed, so the vocabulary is held here, for every state at once.
    let words: Vec<&str> = [
        JobState::Submitted,
        JobState::Running,
        JobState::Cancelling,
        JobState::Completed,
        JobState::Partial,
        JobState::Failed,
        JobState::Cancelled,
        JobState::Unknown,
    ]
    .into_iter()
    .map(JobState::word)
    .collect();
    assert_eq!(
        words,
        [
            "submitted",
            "running",
            "cancelling",
            "completed",
            "partial",
            "failed",
            "cancelled",
            "unknown"
        ]
    );
}

#[test]
fn a_job_id_outside_the_grammar_is_refused_with_the_shape_it_needs() {
    for text in [
        "fit-2026-x",
        "fit-20261018-120000-zzzz",
        "20261018-120000-0001",
        "",
    ] {
        let error = JobId::parse(text).unwrap_err();
        assert!(
            error.contains("is not <command>-<yyyymmdd>-<hhmmss>-<4 hex>"),
            "{text}: {error}"
        );
    }
    assert!(JobId::parse("fit-20261018-120000-0a1f").is_ok());
}

#[test]
fn the_progress_tail_skips_blank_lines_closes_an_unseen_phase_and_restarts_on_truncation() {
    let mut tail = ProgressTail::new(4);
    // A blank line between records is not a record and not an error.
    let started = serde_json::to_string(&event(EventKind::RunStarted, 1, Status::Running)).unwrap();
    assert_eq!(tail.feed(format!("{started}\n\n   \n").as_bytes()), 1);
    // A phase that completes without its start having been seen (a tail that attached late)
    // is recorded as a phase whose start is its completion.
    let mut completed = event(EventKind::PhaseCompleted, 2, Status::Running);
    completed.phase = Some("fit".into());
    assert_eq!(
        tail.feed(format!("{}\n", serde_json::to_string(&completed).unwrap()).as_bytes()),
        1
    );
    assert_eq!(tail.phases.len(), 1);
    assert_eq!(tail.phases[0].name, "fit");
    assert_eq!(
        tail.phases[0].started_ms,
        tail.phases[0].completed_ms.unwrap()
    );

    // A feed rewritten shorter than what was read is read again from its start.
    let dir =
        std::env::temp_dir().join(format!("mantra-jobs-tail-truncated-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("progress.jsonl");
    let mut tail = ProgressTail::new(4);
    let long = format!(
        "{started}\n{}\n",
        serde_json::to_string(&event(EventKind::RunCompleted, 2, Status::Completed)).unwrap()
    );
    std::fs::write(&path, &long).unwrap();
    assert_eq!(tail.read_from(&path).unwrap(), 2);
    assert_eq!(tail.status(), Status::Completed);
    std::fs::write(&path, format!("{started}\n")).unwrap();
    assert_eq!(
        tail.read_from(&path).unwrap(),
        1,
        "read again from the start"
    );
    assert_eq!(tail.status(), Status::Running);
    assert_eq!(tail.offset, started.len() as u64 + 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn remote(submission: mantra_jobs::SubmissionOutcome) -> mantra_jobs::RemoteRecord {
    mantra_jobs::RemoteRecord {
        schema_version: mantra_jobs::JOB_REMOTE_SCHEMA.into(),
        profile: "site".into(),
        profile_path: "/profiles/site.json".into(),
        profile_sha256: "0".repeat(64),
        hooks_sha256: None,
        resolved_profile_sha256: None,
        resources: None,
        adapter: "mantra-sites/0.1.0".into(),
        site: "cluster via `ssh` (slurm)".into(),
        remote_dir: "/stage/fit-20261017-141832-9c3f".into(),
        manager: "slurm".into(),
        manager_job_id: Some("4242".into()),
        submission,
        submitted_at: "2026-10-17T14:18:33Z".into(),
        detail: None,
        reconciled: None,
        attempts: Vec::new(),
        next_attempt_unix: None,
        retry_until_unix: None,
    }
}

fn seen(state: mantra_jobs::RemoteState) -> mantra_jobs::RemoteObservation {
    mantra_jobs::RemoteObservation {
        observed_at: "2026-10-17T14:20:00Z".into(),
        state,
        raw: "raw".into(),
        source: "status".into(),
    }
}

#[test]
fn a_job_at_another_site_is_what_the_site_says_until_its_exit_record_is_here() {
    use mantra_jobs::{RemoteState as R, SubmissionOutcome as S};
    let at = |submission, observed: Option<R>, cancel: bool, exited: bool| JobFiles {
        request: Some(request()),
        // The site's supervisor record names the site's host: never read as alive or dead here.
        supervisor: Some(JobSupervisorRecord {
            hostname: "site-node-7".into(),
            ..supervisor()
        }),
        exit: exited.then(|| {
            exit(
                ExitOutcome::Exited { code: 0 },
                false,
                Some(Status::Completed),
            )
        }),
        cancel_requested: cancel,
        remote: Some(remote(submission)),
        remote_status: observed.map(seen),
        ..Default::default()
    };
    let table = [
        (at(S::Acknowledged, None, false, false), JobState::Submitted),
        (
            at(S::Acknowledged, Some(R::Queued), false, false),
            JobState::Submitted,
        ),
        (
            at(S::Acknowledged, Some(R::Running), false, false),
            JobState::Running,
        ),
        (
            at(S::Acknowledged, Some(R::Running), true, false),
            JobState::Cancelling,
        ),
        (
            at(S::Acknowledged, Some(R::Queued), true, false),
            JobState::Cancelling,
        ),
        // The manager's word for the end is not the job's outcome.
        (
            at(S::Acknowledged, Some(R::Ended), false, false),
            JobState::Unknown,
        ),
        (
            at(S::Acknowledged, Some(R::Absent), false, false),
            JobState::Unknown,
        ),
        (
            at(S::Acknowledged, Some(R::Unreachable), false, false),
            JobState::Unknown,
        ),
        (
            at(S::Acknowledged, Some(R::Unknown), false, false),
            JobState::Unknown,
        ),
        (at(S::Uncertain, None, false, false), JobState::Unknown),
        (at(S::Refused, None, false, false), JobState::Failed),
        // Not taken yet by an elastic site: waiting, never failed.
        (at(S::NotAccepted, None, false, false), JobState::Submitted),
        (at(S::NotAccepted, None, true, false), JobState::Cancelling),
        // The exit record, once mirrored, says how it ended, whatever the site last said.
        (
            at(S::Acknowledged, Some(R::Unreachable), false, true),
            JobState::Completed,
        ),
    ];
    for (index, (files, expected)) in table.iter().enumerate() {
        assert_eq!(job_state(files), *expected, "row {index}");
    }
}

/// A population search's events and a library stage are kept as the latest of each (issue #417):
/// a generation, a run's stop and a polish all replace the search line, and a stage names the
/// work inside the current phase, without touching the iteration window.
#[test]
fn the_progress_tail_keeps_the_latest_search_event_and_stage() {
    let mut tail = ProgressTail::new(2);
    let mut stage = event(EventKind::StageStarted, 1, Status::Running);
    stage.stage = Some("multistart".into());
    let generation = event(EventKind::SearchGeneration, 2, Status::Running);
    let stopped = event(EventKind::SearchStopped, 3, Status::Running);
    let polish = event(EventKind::PolishStarted, 4, Status::Running);
    let mut lines = String::new();
    for e in [&stage, &generation] {
        lines += &serde_json::to_string(e).unwrap();
        lines += "\n";
    }
    assert_eq!(tail.feed(lines.as_bytes()), 2);
    assert_eq!(tail.latest_stage.as_deref(), Some("multistart"));
    assert_eq!(
        tail.latest_search.as_ref().map(|e| e.event),
        Some(EventKind::SearchGeneration)
    );
    for (e, kind) in [
        (&stopped, EventKind::SearchStopped),
        (&polish, EventKind::PolishStarted),
    ] {
        tail.feed(format!("{}\n", serde_json::to_string(e).unwrap()).as_bytes());
        assert_eq!(tail.latest_search.as_ref().map(|e| e.event), Some(kind));
    }
    // A later stage replaces the earlier one; none of this counts as an iteration.
    let mut next = event(EventKind::StageStarted, 5, Status::Running);
    next.stage = Some("polish".into());
    tail.feed(format!("{}\n", serde_json::to_string(&next).unwrap()).as_bytes());
    assert_eq!(tail.latest_stage.as_deref(), Some("polish"));
    assert_eq!(tail.iterations_seen, 0);
    assert_eq!(tail.status(), Status::Running);
}
