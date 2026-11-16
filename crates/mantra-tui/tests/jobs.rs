//! The monitor over detached jobs (issue #189, Stage 2): a running job's controls, a cancel
//! request that is one file, a detach that leaves the job running, quitting that leaves it
//! running, a jobs root and a project's `jobs/` opened as one, and a job whose supervisor is
//! gone shown as unknown. The job here is a stand-in process the test owns; the real
//! supervisor is covered by `crates/mantra-cli/tests/jobs_cli.rs`.

use mantra_tui::action::Action;
use mantra_tui::command::Availability;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-jobs-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn harness(paths: Vec<PathBuf>) -> (App, Terminal<TestBackend>) {
    let app = App::open(
        paths,
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    let terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    (app, terminal)
}

/// The monitor's inspector text, past what the screen's height shows.
fn inspector_text(app: &App) -> String {
    mantra_tui::views::monitor::inspector_lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The host as the records name it (`hostname` and COMPUTERNAME differ in case on Windows).
fn hostname() -> String {
    mantra_api::jobs::state::local_hostname()
}

fn progress_line(sequence: u64, event: &str, extra: &str) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"{event}\",\"command\":\"fit\",\"status\":\"running\"{extra}}}\n",
        sequence * 250
    )
}

/// A job directory whose supervisor is `supervisor_pid` on this host, with a feed that has
/// started; `request.json` names a bundle under `dir`.
fn running_job(root: &Path, id: &str, supervisor_pid: u32) -> PathBuf {
    let dir = root.join(id);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("request.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": id,
            "created_at": "2026-10-18T12:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json", "--bundle", dir.join("bundle").display().to_string()],
            "cwd": root.display().to_string(),
            "result": {"kind": "bundle", "path": dir.join("bundle").display().to_string()},
            "submitted_by": {"frontend": "mantra", "pid": 1, "hostname": hostname()}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("supervisor.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-supervisor/v1alpha1",
            "supervisor_pid": supervisor_pid,
            "child_pid": supervisor_pid,
            "child_pgid": supervisor_pid,
            "started_at": "2026-10-18T12:00:01Z",
            "hostname": hostname(),
            "mantra_version": "0"
        }))
        .unwrap(),
    )
    .unwrap();
    let mut feed = progress_line(0, "run_started", ",\"started_unix_ms\":1760789000000");
    feed.push_str(&progress_line(1, "phase_started", ",\"phase\":\"fit\""));
    feed.push_str(&progress_line(
        2,
        "fit_iteration",
        ",\"completed\":1,\"total\":400,\"metrics\":{\"objective\":120.5,\"gradient_norm\":3.2}",
    ));
    fs::write(dir.join("progress.jsonl"), feed).unwrap();
    dir
}

/// A process that stands in for a supervisor: alive until the test kills it.
fn stand_in() -> Child {
    if cfg!(windows) {
        // One process, no console input needed (unlike `timeout`).
        Command::new("ping")
            .args(["-n", "300", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    } else {
        Command::new("sleep").arg("300").spawn().unwrap()
    }
}

/// Whether `pid` names a live process, asked of the operating system's own tools rather than
/// of the code under test.
fn alive(pid: u32) -> bool {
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

#[test]
fn a_running_job_has_its_controls_and_a_cancel_is_one_file_the_supervisor_acts_on() {
    let root = scratch("controls");
    let mut supervisor = stand_in();
    let job = running_job(&root, "fit-20261018-120000-0001", supervisor.id());
    let (mut app, mut terminal) = harness(vec![job.clone()]);
    assert_eq!(app.view, MainView::Monitor);
    assert_eq!(app.selected_entry().unwrap().status_word(), "running");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("~ running"), "{shown}");
    assert!(shown.contains("JOB CONTROLS"), "{shown}");
    assert!(shown.contains("c cancel"), "{shown}");
    let controls = inspector_text(&app);
    assert!(
        controls.contains("d detach (the job keeps running)"),
        "{controls}"
    );
    assert!(controls.contains("(alive)"), "{controls}");
    assert_eq!(app.availability("cancel"), Availability::Available);
    // Cancel: the file appears, the state reads cancelling, the control says so, and the
    // stand-in (the supervisor's job to end the command) is untouched by the workspace.
    app.focus = Focus::Plot;
    app.handle(Action::Char('c'));
    assert!(job.join("cancel").exists());
    assert_eq!(app.selected_entry().unwrap().status_word(), "cancelling");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("cancel requested for fit-20261018-120000-0001"),
        "{shown}"
    );
    assert!(shown.contains("cancel       ! requested"), "{shown}");
    assert!(
        matches!(app.availability("cancel"), Availability::Unavailable(ref r) if r.contains("already requested")),
        "{:?}",
        app.availability("cancel")
    );
    assert!(alive(supervisor.id()));
    // When the supervisor writes the exit record, the monitor reads it on its tick.
    fs::write(
        job.join("exit.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-exit/v1alpha1",
            "ended_at": "2026-10-18T12:01:00Z",
            "outcome": {"kind": "signaled", "signal": 15},
            "cancelled": true,
            "result_present": false
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(app.tick());
    assert_eq!(app.selected_entry().unwrap().status_word(), "cancelled");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("x cancelled"), "{shown}");
    assert!(shown.contains("cancel unavailable: the job is"), "{shown}");
    assert!(shown.contains("d detach (close it here)"), "{shown}");
    let _ = supervisor.kill();
    let _ = supervisor.wait();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn detaching_and_quitting_leave_the_job_running() {
    let root = scratch("detach");
    let mut supervisor = stand_in();
    let job = running_job(&root, "fit-20261018-120000-0002", supervisor.id());
    let feed = root.join("feed.jsonl");
    fs::write(&feed, progress_line(0, "run_started", "")).unwrap();
    let (mut app, mut terminal) = harness(vec![job.clone(), feed.clone()]);
    assert_eq!(app.opened.len(), 2);
    // Detach: the entry and its path leave the workspace, nothing in the job directory moves.
    let before: Vec<String> = fs::read_dir(&job)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    app.focus = Focus::Runs;
    app.handle(Action::Char('d'));
    assert_eq!(app.opened.len(), 1);
    assert!(app.paths.iter().all(|p| p != &job));
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("detached from fit-20261018-120000-0002; the job keeps running"),
        "{shown}"
    );
    let after: Vec<String> = fs::read_dir(&job)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(before, after);
    assert!(alive(supervisor.id()));
    // A progress file is not a job: cancel says so, detach only closes it.
    assert!(matches!(
        app.availability("cancel"),
        Availability::Unavailable(ref r) if r.contains("progress file")
    ));
    assert_eq!(app.run_command("detach", "").unwrap(), "closed feed.jsonl");
    assert!(app.opened.is_empty());
    assert!(matches!(
        app.availability("detach"),
        Availability::Unavailable(_)
    ));
    // Quit: the workspace ends, the job's process does not.
    let (mut app, _) = harness(vec![job.clone()]);
    app.handle(Action::Quit);
    assert!(app.quit);
    drop(app);
    assert!(alive(supervisor.id()));
    assert!(!job.join("cancel").exists());
    let _ = supervisor.kill();
    let _ = supervisor.wait();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_jobs_root_and_a_projects_jobs_open_as_one_with_each_jobs_own_state() {
    let root = scratch("roots");
    let user_jobs = root.join("user-jobs");
    let project = root.join("project");
    fs::create_dir_all(project.join("jobs")).unwrap();
    fs::write(project.join("project.json"), b"{}").unwrap();
    let mut supervisor = stand_in();
    running_job(&user_jobs, "fit-20261018-120000-0003", supervisor.id());
    // A dead supervisor: a reaped process's pid.
    let dead = dead_pid();
    running_job(&project.join("jobs"), "fit-20261018-120000-0004", dead);
    // A submitted job with nothing else yet.
    let submitted = project.join("jobs/simulate-20261018-120000-0005");
    fs::create_dir_all(&submitted).unwrap();
    fs::write(
        submitted.join("request.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "simulate-20261018-120000-0005",
            "created_at": "2026-10-18T12:00:00Z",
            "argv": ["mantra", "simulate", "m.json", "e.json", "--output", "o.json"],
            "cwd": "/",
            "result": {"kind": "output", "path": submitted.join("o.json").display().to_string()},
            "submitted_by": {"frontend": "mantra", "pid": 1, "hostname": "h"}
        }))
        .unwrap(),
    )
    .unwrap();
    let mut app = App::open(
        Vec::new(),
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    app.jobs_root = Some(user_jobs.clone());
    app.project = Some(project.clone());
    // `jobs` with the explicit root, then the project's root by path.
    let message = app.run_command("jobs", "").unwrap();
    assert!(message.contains("(1 entries)"), "{message}");
    let message = app
        .run_command("jobs", &project.join("jobs").display().to_string())
        .unwrap();
    assert!(message.contains("(2 entries)"), "{message}");
    let error = app.run_command("jobs", "").unwrap_err();
    assert!(error.contains("already opened"), "{error}");
    let error = app
        .run_command("jobs", &root.join("absent").display().to_string())
        .unwrap_err();
    assert!(error.contains("does not exist yet"), "{error}");
    let states: Vec<String> = app.opened.iter().map(|e| e.status_word()).collect();
    assert_eq!(states, ["running", "unknown", "submitted"]);
    let mut terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    // Opening the project's root selected its first job, the unknown one.
    assert_eq!(app.selected_entry().unwrap().status_word(), "unknown");
    app.focus = Focus::Runs;
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("unknown"), "{shown}");
    let controls = inspector_text(&app);
    assert!(
        controls.contains("(gone, with no exit record)"),
        "{controls}"
    );
    assert!(
        matches!(app.availability("cancel"), Availability::Unavailable(ref r) if r.contains("unknown")),
        "{:?}",
        app.availability("cancel")
    );
    app.handle(Action::Down);
    assert_eq!(app.selected_entry().unwrap().status_word(), "submitted");
    assert_eq!(app.availability("cancel"), Availability::Available);
    assert!(matches!(app.selected_entry(), Some(Opened::Progress(_))));
    let _ = supervisor.kill();
    let _ = supervisor.wait();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_half_written_exit_record_reads_as_unknown_and_is_named() {
    let root = scratch("half");
    let mut supervisor = stand_in();
    let job = running_job(&root, "fit-20261018-120000-0006", supervisor.id());
    let _ = supervisor.kill();
    let _ = supervisor.wait();
    fs::write(
        job.join("exit.json"),
        b"{\"schema_version\": \"mantra.job-exit/v1alpha1\", \"ended",
    )
    .unwrap();
    let (mut app, mut terminal) = harness(vec![job]);
    assert_eq!(app.selected_entry().unwrap().status_word(), "unknown");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("exit.json: EOF") || shown.contains("exit.json:"),
        "{shown}"
    );
    let _ = fs::remove_dir_all(&root);
}
