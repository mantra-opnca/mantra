//! Detached local jobs (issue #189, Stage 2; `docs/job-contract.md`): a submitted command runs
//! under a supervisor that outlives the submitter, its state is read from its files, a
//! cancellation ends it through the `cancel` file, a dead supervisor is `unknown` until
//! reconciled, a half-written exit record is named, and a project job's attempt is registered
//! by the supervisor itself.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-jobs-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "mantra {} printed no JSON: {e}\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded:\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn status(jobs: &Path, id: &str) -> Value {
    json(&["job", "status", id, "--jobs-root", &s(jobs)])
}

fn wait_until(jobs: &Path, id: &str, wanted: &[&str], limit: Duration) -> Value {
    let started = Instant::now();
    loop {
        let report = status(jobs, id);
        let state = report["state"].as_str().unwrap().to_string();
        if wanted.contains(&state.as_str()) {
            return report;
        }
        assert!(
            started.elapsed() < limit,
            "job {id} is still {state} after {:?}; wanted one of {wanted:?}",
            limit
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Whether `pid` names a live process, asked of the operating system's own tools rather than
/// of the code under test.
fn pid_alive(pid: u32) -> bool {
    if cfg!(windows) {
        Command::new("tasklist")
            .args(["/NH", "/FO", "CSV", "/FI", &format!("PID eq {pid}")])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\"")))
            .unwrap_or(false)
    } else {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }
}

/// The pid of a short-lived process that has ended and been reaped.
fn dead_pid() -> u32 {
    let mut command = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", "exit"]);
        c
    } else {
        Command::new("true")
    };
    let child = command.spawn().unwrap();
    let pid = child.id();
    let _ = child.wait_with_output();
    pid
}

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const BASIC_MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const BASIC_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

#[test]
fn a_submitted_job_runs_detached_and_its_records_say_how_it_ended() {
    let dir = scratch("detached");
    let jobs = dir.join("jobs");
    let output = dir.join("sim.json");
    // The submitter returns at once with the request written; the supervisor does the rest.
    let submitted = json(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "simulate",
        MODEL,
        EVENTS,
        "--output",
        &s(&output),
        "--seed",
        "3",
    ]);
    let id = submitted["request"]["job_id"].as_str().unwrap().to_string();
    assert!(id.starts_with("simulate-"), "{id}");
    assert!(matches!(
        submitted["state"].as_str().unwrap(),
        "submitted" | "running" | "completed"
    ));
    // The request records absolute input paths and the result, and no status flag.
    let argv: Vec<&str> = submitted["request"]["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    assert_eq!(argv[0], "mantra");
    // Absolute, and the same file (Windows spells a canonical path `\\?\C:\...`).
    assert!(Path::new(argv[2]).is_absolute(), "{}", argv[2]);
    assert_eq!(
        Path::new(argv[2]).canonicalize().unwrap(),
        root().join(MODEL).canonicalize().unwrap()
    );
    assert!(!argv.iter().any(|a| a.starts_with("--progress")));
    assert_eq!(submitted["request"]["result"]["kind"], "output");

    let done = wait_until(&jobs, &id, &["completed"], Duration::from_secs(60));
    assert_eq!(done["exit"]["outcome"]["code"], 0);
    assert_eq!(done["exit"]["last_progress"]["event"], "run_completed");
    assert_eq!(done["result_present"], true);
    assert_eq!(done["progress"]["command"], "simulate");
    assert!(output.is_file(), "the result is where the request named it");
    let job_dir = jobs.join(&id);
    for file in [
        "request.json",
        "supervisor.json",
        "exit.json",
        "progress.jsonl",
        "stdout.log",
        "stderr.log",
    ] {
        assert!(job_dir.join(file).exists(), "{file}");
    }
    // The feed the supervisor injected carries the lifecycle and the run's phases.
    let feed = fs::read_to_string(job_dir.join("progress.jsonl")).unwrap();
    assert!(feed.contains("\"run_started\"") && feed.contains("\"run_completed\""));
    // The result is byte-identical to the same command run directly, with no feed.
    let direct = dir.join("direct.json");
    mantra(&[
        "simulate",
        MODEL,
        EVENTS,
        "--output",
        &s(&direct),
        "--seed",
        "3",
    ]);
    assert_eq!(fs::read(&output).unwrap(), fs::read(&direct).unwrap());
    // The list names it with its state; attach returns at once on an ended job.
    let listed = json(&["job", "list", "--jobs-root", &s(&jobs)]);
    assert_eq!(listed["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(listed["jobs"][0]["state"], "completed");
    let attached = json(&["job", "attach", &id, "--jobs-root", &s(&jobs)]);
    assert_eq!(attached["state"], "completed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_submission_is_refused_without_a_result_destination_or_with_a_status_flag() {
    let dir = scratch("refused");
    let jobs = dir.join("jobs");
    let text = failure(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "simulate",
        MODEL,
        EVENTS,
    ]);
    assert!(text.contains("never on stdout"), "{text}");
    let text = failure(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "simulate",
        MODEL,
        EVENTS,
        "--output",
        "x.json",
        "--progress",
        "off",
    ]);
    assert!(text.contains("`--progress`"), "{text}");
    let text = failure(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "project",
        "ls",
        "--project",
        "x",
    ]);
    assert!(text.contains("not an analysis"), "{text}");
    // Nothing was written for a refused submission.
    assert!(!jobs.exists() || fs::read_dir(&jobs).unwrap().next().is_none());
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #430, item 5: a job that does not exist is an error with a nonzero exit, never a
/// status report, whether it is named under a jobs root, under a project or by a path; and so
/// for every arm that reads one job.
#[test]
fn a_job_that_does_not_exist_exits_nonzero_on_every_arm_that_reads_one() {
    let dir = scratch("missing");
    let jobs = dir.join("jobs");
    let project = dir.join("project");
    fs::create_dir_all(&jobs).unwrap();
    fs::create_dir_all(project.join("jobs")).unwrap();
    let stray = dir.join("not-a-job");
    fs::create_dir_all(&stray).unwrap();
    for arm in ["status", "attach", "cancel"] {
        let text = failure(&[
            "job",
            arm,
            "fit-20261218-000000-dead",
            "--jobs-root",
            &s(&jobs),
        ]);
        assert!(text.contains("is neither a job directory"), "{arm}: {text}");
        let text = failure(&["job", arm, "nope", "--project", &s(&project)]);
        assert!(text.contains("is neither a job directory"), "{arm}: {text}");
        // A directory without a request record is not a job.
        let text = failure(&["job", arm, &s(&stray), "--jobs-root", &s(&jobs)]);
        assert!(text.contains("is neither a job directory"), "{arm}: {text}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cancelled_job_is_ended_by_its_supervisor_and_leaves_no_result() {
    let dir = scratch("cancel");
    let jobs = dir.join("jobs");
    let output = dir.join("information.json");
    let submitted = json(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "information",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--kind",
        "monte_carlo_expected_fim",
        "--samples",
        "2000000",
        "--output",
        &s(&output),
    ]);
    let id = submitted["request"]["job_id"].as_str().unwrap().to_string();
    let running = wait_until(&jobs, &id, &["running"], Duration::from_secs(30));
    let supervisor_pid = running["supervisor"]["supervisor_pid"].as_u64().unwrap() as u32;
    let child_pid = running["supervisor"]["child_pid"].as_u64().unwrap() as u32;
    assert!(pid_alive(supervisor_pid) && pid_alive(child_pid));
    // Cancellation is one file; the supervisor ends the command and writes the exit record.
    let cancelled = json(&["job", "cancel", &id, "--jobs-root", &s(&jobs), "--wait"]);
    assert_eq!(cancelled["state"], "cancelled");
    assert_eq!(cancelled["exit"]["cancelled"], true);
    if cfg!(windows) {
        // No signals: the job object is terminated with STATUS_CONTROL_C_EXIT.
        assert_eq!(cancelled["exit"]["outcome"]["kind"], "exited");
        assert_eq!(cancelled["exit"]["outcome"]["code"], 0xC000_013A_u32 as i32);
    } else {
        assert_eq!(cancelled["exit"]["outcome"]["kind"], "signaled");
    }
    assert_eq!(cancelled["exit"]["result_present"], false);
    assert!(!output.exists());
    assert!(jobs.join(&id).join("cancel").exists());
    let gone = Instant::now();
    while pid_alive(child_pid) || pid_alive(supervisor_pid) {
        assert!(gone.elapsed() < Duration::from_secs(10), "processes linger");
        std::thread::sleep(Duration::from_millis(50));
    }
    // Attaching to a cancelled job fails by exit status and still prints the status.
    let output = mantra(&["job", "attach", &id, "--jobs-root", &s(&jobs)]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["state"], "cancelled");
    // A second cancel of an ended job is reported, not an error.
    let output = mantra(&["job", "cancel", &id, "--jobs-root", &s(&jobs)]);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("already ended"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_dead_supervisor_is_unknown_until_reconciled_and_a_half_written_exit_record_is_named() {
    let dir = scratch("unknown");
    let jobs = dir.join("jobs");
    let job = jobs.join("fit-20261018-120000-0001");
    fs::create_dir_all(&job).unwrap();
    // The host as the records name it (`hostname` and COMPUTERNAME differ in case on Windows).
    let hostname = mantra_api::jobs::state::local_hostname();
    // A pid that is certainly dead: a short-lived process that has been reaped.
    let dead = dead_pid();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "fit-20261018-120000-0001",
            "created_at": "2026-10-18T12:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json", "--bundle", s(&dir.join("bundle"))],
            "cwd": s(&dir),
            "result": {"kind": "bundle", "path": s(&dir.join("bundle"))},
            "submitted_by": {"frontend": "test", "pid": 1, "hostname": hostname}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        job.join("supervisor.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-supervisor/v1alpha1",
            "supervisor_pid": dead,
            "child_pid": dead,
            "started_at": "2026-10-18T12:00:01Z",
            "hostname": hostname,
            "mantra_version": "0"
        }))
        .unwrap(),
    )
    .unwrap();
    let report = status(&jobs, "fit-20261018-120000-0001");
    assert_eq!(report["state"], "unknown");
    assert_eq!(report["supervisor_alive"], false);
    // Attach does not wait on an unknown job, and fails by status.
    let output = mantra(&[
        "job",
        "attach",
        "fit-20261018-120000-0001",
        "--jobs-root",
        &s(&jobs),
    ]);
    assert!(!output.status.success());
    // A half-written exit record is named and the job stays unknown, never a success.
    fs::write(
        job.join("exit.json"),
        b"{\"schema_version\": \"mantra.job-exit/v1alpha1\", \"ended_at\": \"2026-10-18T12:0",
    )
    .unwrap();
    let report = status(&jobs, "fit-20261018-120000-0001");
    assert_eq!(report["state"], "unknown");
    assert_eq!(report["unreadable"][0]["file"], "exit.json");
    let text = failure(&[
        "job",
        "reconcile",
        "fit-20261018-120000-0001",
        "--jobs-root",
        &s(&jobs),
        "--reason",
        "the node was rebooted",
    ]);
    assert!(text.contains("does not parse"), "{text}");
    fs::remove_file(job.join("exit.json")).unwrap();
    // Reconciled: the reason is kept and the job is still unknown, by name.
    let reconciled = json(&[
        "job",
        "reconcile",
        "fit-20261018-120000-0001",
        "--jobs-root",
        &s(&jobs),
        "--reason",
        "the node was rebooted",
    ]);
    assert_eq!(reconciled["state"], "unknown");
    assert_eq!(reconciled["exit"]["outcome"]["kind"], "lost");
    assert_eq!(
        reconciled["exit"]["outcome"]["reason"],
        "the node was rebooted"
    );
    let text = failure(&[
        "job",
        "reconcile",
        "fit-20261018-120000-0001",
        "--jobs-root",
        &s(&jobs),
        "--reason",
        "again",
    ]);
    assert!(text.contains("nothing to reconcile"), "{text}");
    // A job that is neither a directory nor under the root is named with both places.
    let text = failure(&[
        "job",
        "status",
        "fit-20261018-120000-0002",
        "--jobs-root",
        &s(&jobs),
    ]);
    assert!(
        text.contains("request.json") && text.contains(&s(&jobs)),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_supervisor_refuses_a_request_that_carries_a_status_flag_as_a_failed_job() {
    // The submitter never writes one; a hand-written request is held to the same rule by the
    // supervisor, which ends it as a failed job with the reason in its stderr log.
    let dir = scratch("supervisor-refuses");
    let job = dir.join("simulate-20261018-120000-0001");
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "simulate-20261018-120000-0001",
            "created_at": "2026-10-18T12:00:00Z",
            "argv": ["mantra", "simulate", s(&root().join(MODEL)), s(&root().join(EVENTS)), "--output", s(&dir.join("sim.json")), "-q"],
            "cwd": s(&root()),
            "result": {"kind": "output", "path": s(&dir.join("sim.json"))},
            "submitted_by": {"frontend": "test", "pid": 1, "hostname": "h"}
        }))
        .unwrap(),
    )
    .unwrap();
    let output = mantra(&["supervise-job", "--job-dir", &s(&job)]);
    assert!(!output.status.success());
    let report = status(&dir, &s(&job));
    assert_eq!(report["state"], "failed");
    assert_eq!(report["exit"]["outcome"]["code"], 2);
    assert!(report["supervisor"].is_null(), "no command started");
    let stderr = fs::read_to_string(job.join("stderr.log")).unwrap();
    assert!(stderr.contains("`-q`"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_jobs_root_from_the_environment_or_a_project_is_used_by_every_arm() {
    let dir = scratch("roots");
    let project = dir.join("project");
    json(&["project", "init", &s(&project), "--name", "roots"]);
    let listed = json(&["job", "list", "--project", &s(&project)]);
    assert_eq!(listed["jobs_root"], s(&project.join("jobs")));
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .env("MANTRA_JOBS_ROOT", dir.join("env-jobs"))
        .args(["job", "list"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let listed: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(listed["jobs_root"], s(&dir.join("env-jobs")));
    assert_eq!(listed["jobs"].as_array().unwrap().len(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_running_job_can_be_attached_with_a_timeout_and_cancelled_with_a_wait() {
    let dir = scratch("attach-timeout");
    let jobs = dir.join("jobs");
    let submitted = json(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&jobs),
        "--",
        "information",
        BASIC_MODEL,
        BASIC_EVENTS,
        "--kind",
        "monte_carlo_expected_fim",
        "--samples",
        "2000000",
        "--output",
        &s(&dir.join("information.json")),
    ]);
    let id = submitted["request"]["job_id"].as_str().unwrap().to_string();
    wait_until(&jobs, &id, &["running"], Duration::from_secs(30));
    // Attach gives up after the timeout with the job still running, the feed echoed to stderr.
    let output = mantra(&[
        "job",
        "attach",
        &id,
        "--jobs-root",
        &s(&jobs),
        "--timeout",
        "1s",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["state"], "running");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("\"run_started\""),
        "the feed is echoed"
    );
    let cancelled = json(&["job", "cancel", &id, "--jobs-root", &s(&jobs), "--wait"]);
    assert_eq!(cancelled["state"], "cancelled");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_submission_with_wait_returns_the_ended_job_and_a_project_root_is_used() {
    let dir = scratch("submit-wait");
    let project = dir.join("project");
    json(&["project", "init", &s(&project), "--name", "wait"]);
    let output = dir.join("sim.json");
    let done = json(&[
        "job",
        "submit",
        "--project",
        &s(&project),
        "--wait",
        "--",
        "simulate",
        MODEL,
        EVENTS,
        "--output",
        &s(&output),
    ]);
    assert_eq!(done["state"], "completed");
    assert!(done["directory"]
        .as_str()
        .unwrap()
        .starts_with(&s(&project.join("jobs"))));
    assert!(output.is_file());
    // A failed job fails the waiting submission by exit status.
    let failing = mantra(&[
        "job",
        "submit",
        "--project",
        &s(&project),
        "--wait",
        "--",
        "simulate",
        MODEL,
        "no-such-events.json",
        "--output",
        &s(&dir.join("never.json")),
    ]);
    assert!(!failing.status.success());
    let report: Value = serde_json::from_slice(&failing.stdout).unwrap();
    assert_eq!(report["state"], "failed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_supervisor_refuses_a_request_without_a_subcommand_or_an_executable_that_cannot_start() {
    let dir = scratch("supervisor-start");
    let write_request = |name: &str, argv: Vec<String>| -> PathBuf {
        let job = dir.join(name);
        fs::create_dir_all(&job).unwrap();
        fs::write(
            job.join("request.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema_version": "mantra.job-request/v1alpha1",
                "job_id": name,
                "created_at": "2026-10-18T12:00:00Z",
                "argv": argv,
                "cwd": s(&root()),
                "result": {"kind": "output", "path": s(&job.join("o.json"))},
                "submitted_by": {"frontend": "test", "pid": 1, "hostname": "h"}
            }))
            .unwrap(),
        )
        .unwrap();
        job
    };
    let bare = write_request("simulate-20261018-120000-0002", vec!["mantra".into()]);
    let output = mantra(&["supervise-job", "--job-dir", &s(&bare)]);
    assert!(!output.status.success());
    assert!(fs::read_to_string(bare.join("stderr.log"))
        .unwrap()
        .contains("names no subcommand"));
    assert_eq!(status(&dir, &s(&bare))["state"], "failed");
    // MANTRA_CLI naming a file that is not executable: the command cannot be started.
    let not_executable = dir.join("not-mantra");
    fs::write(&not_executable, b"").unwrap();
    let job = write_request(
        "simulate-20261018-120000-0003",
        vec![
            "mantra".into(),
            "simulate".into(),
            s(&root().join(MODEL)),
            s(&root().join(EVENTS)),
        ],
    );
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .env("MANTRA_CLI", &not_executable)
        .args(["supervise-job", "--job-dir", &s(&job)])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = fs::read_to_string(job.join("stderr.log")).unwrap();
    assert!(stderr.contains("could not be started"), "{stderr}");
    assert!(!job.join("supervisor.json").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_cancel_that_cannot_write_its_file_fails_by_name() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("cancel-readonly");
    let job = dir.join("fit-20261018-120000-0007");
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "fit-20261018-120000-0007",
            "created_at": "2026-10-18T12:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json", "--bundle", s(&dir.join("bundle"))],
            "cwd": s(&dir),
            "result": {"kind": "bundle", "path": s(&dir.join("bundle"))},
            "submitted_by": {"frontend": "test", "pid": 1, "hostname": "h"}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::set_permissions(&job, fs::Permissions::from_mode(0o555)).unwrap();
    let text = failure(&["job", "cancel", &s(&job)]);
    assert!(text.contains("create") && text.contains("cancel"), "{text}");
    fs::set_permissions(&job, fs::Permissions::from_mode(0o755)).unwrap();
    let _ = fs::remove_dir_all(&dir);
}
