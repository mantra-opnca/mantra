//! The continuous path of issue #189's 11 November workflow comment (sections 3 and 6), typed
//! into the palette from nothing: a model from a template, data bound from a CSV by its
//! declared profile, a project, a fit of the revision, a revision of the fitted run's model
//! committed through the compile gate, a fit of that revision, a comparison of the two
//! attempts and a decision. What the workspace records is what the CLI records for the same
//! steps: the revision's bytes and operations, and an attempt of each revision on the view.
//!
//! Submissions and supervisors are the `mantra` executable of this build (`target/debug/mantra`,
//! which `just check` builds with the workspace).

use mantra_tui::action::Action;
use mantra_tui::theme::Theme;
use mantra_tui::{App, MainView};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra_executable() -> PathBuf {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(
        exe.is_file(),
        "{} is not built: `cargo build -p mantra-cli` (just check builds it with the workspace)",
        exe.display()
    );
    exe
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-workflow-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn run(app: &mut App, command: &str, argument: &str) -> String {
    assert!(
        app.dispatch(command, argument, "palette"),
        "{command} {argument}: {}",
        app.status
    );
    app.status.clone()
}

fn wait_for_end(app: &mut App) -> String {
    let start = Instant::now();
    loop {
        app.handle(Action::Tick);
        let state = app.selected_entry().unwrap().status_word();
        if !matches!(state.as_str(), "submitted" | "running") {
            return state;
        }
        assert!(
            start.elapsed() < Duration::from_secs(180),
            "the job did not end"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn project_runs(app: &App) -> Vec<usize> {
    (0..app.opened.len())
        .filter(|&i| app.opened[i].project_run().is_some())
        .collect()
}

fn cli(args: &[&str]) -> Value {
    let output = Command::new(mantra_executable())
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
}

fn manifest(project: &Path, kind: &str, id: &str) -> Value {
    let name = id.replacen(':', "-", 1);
    serde_json::from_slice(
        &fs::read(
            project
                .join("manifests")
                .join(kind)
                .join(format!("{name}.json")),
        )
        .unwrap(),
    )
    .unwrap()
}

/// A model from a template and the data bound by its declared profile, then a project with the
/// model as the revision `base` and the data as the view `all`.
fn workflow_project(dir: &Path) -> (App, PathBuf) {
    let csv = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/workflow.csv");
    let profile = root().join("fixtures/one_compartment_oral.binding.json");
    let project = dir.join("project");
    let mut app = App::open(Vec::new(), Theme::plain());
    app.mantra = Ok(mantra_executable());

    // A model from a template, and the data bound by its declared profile.
    run(
        &mut app,
        "model",
        &format!(
            "new {} --template one_compartment_oral",
            s(&dir.join("model.json"))
        ),
    );
    let bound = run(&mut app, "bind", &format!("{} {}", s(&csv), s(&profile)));
    assert!(bound.contains("source rows became"), "{bound}");
    run(
        &mut app,
        "bind",
        &format!(
            "save {} {}",
            s(&dir.join("events.json")),
            s(&dir.join("report.json"))
        ),
    );

    // The project, with the model as a revision and the data as a view.
    run(
        &mut app,
        "project",
        &format!("init {} --name workflow", s(&project)),
    );
    run(
        &mut app,
        "project",
        &format!(
            "add-model --project {} {} --name base",
            s(&project),
            s(&dir.join("model.json"))
        ),
    );
    run(
        &mut app,
        "project",
        &format!(
            "add-data --project {} {} --source {} --binding {} --report {} --name all",
            s(&project),
            s(&dir.join("events.json")),
            s(&csv),
            s(&profile),
            s(&dir.join("report.json"))
        ),
    );

    (app, project)
}

#[test]
fn template_bind_fit_revise_fit_compare_decide_from_the_palette() {
    let dir = scratch("path");
    let (mut app, project) = workflow_project(&dir);

    // A fit of the base revision on the whole view, previewed, then submitted once.
    let previewed = run(&mut app, "fit", "revision base all --max-iterations 3");
    assert!(previewed.contains("ready"), "{previewed}");
    let page = app.request.as_ref().unwrap().text(false);
    assert!(page.contains("an attempt in the project"), "{page}");
    assert!(
        page.contains("objective        LaplaceContinuous"),
        "{page}"
    );
    assert!(
        page.contains("--bundle <the attempt's job directory>/bundle") && !page.contains("ATTEMPT"),
        "{page}"
    );
    assert!(!app.dispatch("set", "--bundle /tmp/x", "palette"));
    assert!(app.status.contains("run record"), "{}", app.status);
    run(&mut app, "submit", "");
    assert_eq!(app.view, MainView::Monitor);
    assert_eq!(wait_for_end(&mut app), "completed");

    // The project's run, its model revised as a draft and committed as a revision.
    run(&mut app, "open", &s(&project));
    let runs = project_runs(&app);
    assert_eq!(runs.len(), 1);
    run(&mut app, "select", &(runs[0] + 1).to_string());
    assert!(!app.dispatch("model", "set-parameter CL --value 3", "palette"));
    assert!(app.status.contains("`model revise`"), "{}", app.status);
    let revised = run(&mut app, "model", "revise");
    assert!(revised.contains("never edited"), "{revised}");
    run(&mut app, "model", "set-parameter CL --value 3");
    assert!(!app.dispatch("model", "save", "palette"));
    assert!(app.status.contains("model commit"), "{}", app.status);
    let committed = run(
        &mut app,
        "model",
        "commit --note \"CL starts at 3\" --name revised",
    );
    assert!(committed.contains("recorded revision rev:"), "{committed}");
    let (_, revision, _) = app.committed.clone().unwrap();

    // What the CLI records for the same operations on the same source revision.
    let base = cli(&["project", "show", "--project", &s(&project), "base"])["manifest"].clone();
    let base_id = base["revision_id"]
        .as_str()
        .or_else(|| base["id"].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| {
            let refs: Value =
                serde_json::from_slice(&fs::read(project.join("refs.json")).unwrap()).unwrap();
            refs["refs"]["base"]["id"].as_str().unwrap().to_string()
        });
    let ours = manifest(&project, "revisions", &revision);
    assert_eq!(ours["derivation"]["kind"], "transformed_from", "{ours:#}");
    assert_eq!(ours["derivation"]["source"], base_id);
    let operations = ours["derivation"]["operations"].as_array().unwrap().clone();
    assert_eq!(operations.len(), 1);
    let other = dir.join("cli-project");
    cli(&["project", "init", &s(&other), "--name", "workflow"]);
    cli(&[
        "project",
        "add-model",
        "--project",
        &s(&other),
        &s(&dir.join("model.json")),
        "--name",
        "base",
    ]);
    let theirs = cli(&[
        "project",
        "transform",
        "--project",
        &s(&other),
        "base",
        "--op",
        &operations[0].to_string(),
    ]);
    let theirs_id = theirs["revision_id"].as_str().unwrap();
    let theirs = manifest(&other, "revisions", theirs_id);
    assert_eq!(ours["model"], theirs["model"], "the same bytes and hashes");
    // The source is each project's own root revision; the operations and diff are the same.
    for key in ["kind", "operations", "diff"] {
        assert_eq!(ours["derivation"][key], theirs["derivation"][key], "{key}");
    }

    // A fit of the committed revision on the same view.
    let previewed = run(&mut app, "fit", "revision --max-iterations 3");
    assert!(previewed.contains("ready"), "{previewed}");
    assert!(app
        .request
        .as_ref()
        .unwrap()
        .text(false)
        .contains(&format!("revision   {revision}")));
    run(&mut app, "submit", "");
    assert!(!app.dispatch("submit", "", "palette"), "once only");
    assert_eq!(wait_for_end(&mut app), "completed");

    // Both attempts compared, the reference first, and a decision recorded.
    run(&mut app, "refresh", "");
    let runs = project_runs(&app);
    assert_eq!(runs.len(), 2, "both attempts are the project's runs");
    run(&mut app, "select", &(runs[0] + 1).to_string());
    run(&mut app, "mark", "");
    run(&mut app, "select", &(runs[1] + 1).to_string());
    run(&mut app, "mark", "");
    run(&mut app, "compare", "");
    let pair = app.comparison.as_ref().unwrap().pair();
    assert!(pair.contains('A') && pair.contains('B'), "{pair}");
    let decided = run(&mut app, "decide", "A the base revision is the reference");
    assert!(decided.contains("dec:"), "{decided}");
    // A revision from the comparison: the candidate's model as a draft, the comparison kept.
    let revised = run(&mut app, "compare", "revise B");
    assert!(revised.contains("a draft of revision"), "{revised}");
    assert!(app.comparison.is_some());
}

/// Submits a fit of `base` on `all` from the palette, waits for its job to end and returns its
/// job directory.
fn submit_fit(app: &mut App) -> PathBuf {
    let previewed = run(app, "fit", "revision base all --max-iterations 3");
    assert!(previewed.contains("ready"), "{previewed}");
    run(app, "submit", "");
    assert_eq!(wait_for_end(app), "completed");
    app.selected_entry().unwrap().job().unwrap().0.to_path_buf()
}

/// Waits for a job's supervisor to exit: until then it may still be running its registrar.
fn wait_for_supervisor(job: &Path) {
    let start = Instant::now();
    while mantra_api::jobs::JobFiles::read(job).supervisor_alive == Some(true) {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the supervisor did not exit"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn inspector_text(app: &App) -> String {
    mantra_tui::views::monitor::inspector_lines(app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn attempt_file(project: &Path, job: &Path) -> PathBuf {
    project
        .join("manifests/attempts")
        .join(job.file_name().unwrap())
        .with_extension("json")
}

/// Issue #358: the supervisor writes a job's exit record, and only then registers its attempt.
/// A reader that saw the job end in that gap listed its run (the run record is the command's)
/// and then found no attempt to compare. The workspace is a reader that registers: a project
/// job reads ended only once its attempt is recorded (`docs/project-contract.md` section 10).
#[test]
fn a_project_job_reads_ended_only_once_its_attempt_is_recorded() {
    let dir = scratch("registrar");
    let (mut app, project) = workflow_project(&dir);
    let first = submit_fit(&mut app);
    let second = submit_fit(&mut app);
    assert!(attempt_file(&project, &first).is_file());

    // The gap, made to last: the exit record not yet written, the attempt not yet registered,
    // the run record already the command's. The supervisor has gone first, so nothing else
    // writes the attempt.
    wait_for_supervisor(&second);
    let exit = second.join("exit.json");
    let held = second.join("exit.json.held");
    fs::rename(&exit, &held).unwrap();
    fs::remove_file(attempt_file(&project, &second)).unwrap();
    let mut reader = App::open(Vec::new(), Theme::plain());
    reader.mantra = Ok(mantra_executable());
    run(&mut reader, "open", &s(&second));
    // Its supervisor has gone, so the job reads unknown rather than running: not ended.
    assert_eq!(reader.selected_entry().unwrap().status_word(), "unknown");
    assert!(!attempt_file(&project, &second).is_file());

    // The exit record lands; the tick that reads it registers the attempt before saying so.
    fs::rename(&held, &exit).unwrap();
    reader.handle(Action::Tick);
    assert_eq!(reader.selected_entry().unwrap().status_word(), "completed");
    assert!(
        attempt_file(&project, &second).is_file(),
        "the job reads completed while its attempt is not recorded"
    );
    let inspector = inspector_text(&reader);
    assert!(inspector.contains("(recorded)"), "{inspector}");

    // Both attempts compare.
    run(&mut reader, "open", &s(&project));
    let runs = project_runs(&reader);
    assert_eq!(runs.len(), 2);
    for i in runs {
        run(&mut reader, "select", &(i + 1).to_string());
        run(&mut reader, "mark", "");
    }
    run(&mut reader, "compare", "");
    assert!(reader.comparison.is_some());
}

/// A project opened after its job ended with no attempt registered (a supervisor whose
/// registrar did not run) registers it, and the run reads its data cut from it.
#[test]
fn opening_a_project_registers_an_ended_job_with_no_attempt() {
    let dir = scratch("open-registers");
    let (mut app, project) = workflow_project(&dir);
    let job = submit_fit(&mut app);
    wait_for_supervisor(&job);
    fs::remove_file(attempt_file(&project, &job)).unwrap();

    let mut reader = App::open(Vec::new(), Theme::plain());
    reader.mantra = Ok(mantra_executable());
    run(&mut reader, "open", &s(&project));
    assert!(attempt_file(&project, &job).is_file());
    let runs = project_runs(&reader);
    assert_eq!(runs.len(), 1);
    run(&mut reader, "select", &(runs[0] + 1).to_string());
    let revised = run(&mut reader, "model", "revise");
    assert!(revised.contains("never edited"), "{revised}");
}

/// Issue #358, the other side: a project job that ends while its attempt cannot be recorded
/// says so on the read that found it, on the status line and in the inspector, rather than
/// reading as ended with nothing to compare.
#[cfg(unix)]
#[test]
fn a_project_job_whose_attempt_cannot_be_recorded_says_so() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("unrecorded");
    let (mut app, project) = workflow_project(&dir);
    let job = submit_fit(&mut app);
    wait_for_supervisor(&job);
    let exit = job.join("exit.json");
    let held = job.join("exit.json.held");
    fs::rename(&exit, &held).unwrap();
    fs::remove_file(attempt_file(&project, &job)).unwrap();
    let mut reader = App::open(Vec::new(), Theme::plain());
    reader.mantra = Ok(mantra_executable());
    run(&mut reader, "open", &s(&job));

    // The exit record lands where no attempt can be written.
    let attempts = project.join("manifests/attempts");
    fs::set_permissions(&attempts, fs::Permissions::from_mode(0o555)).unwrap();
    fs::rename(&held, &exit).unwrap();
    reader.handle(Action::Tick);
    fs::set_permissions(&attempts, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(!attempt_file(&project, &job).is_file());
    assert!(
        reader
            .status
            .contains("job ended but its attempt was not recorded"),
        "{}",
        reader.status
    );
    let inspector = inspector_text(&reader);
    assert!(inspector.contains("not recorded"), "{inspector}");
}
