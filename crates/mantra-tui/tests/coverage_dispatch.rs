//! The less-travelled outcomes of `App::dispatch` (issue #189, the coverage floor of issue #324):
//! the refusals of `model` on a file and on a project run's revision, the comparison's moves
//! from outside its view, a job's result named before it exists, the request's inputs on every
//! kind of artifact, the agent's review of one proposal, `bind save`'s arguments, the palette's
//! path rows, and the keys a panel does not bind. Each test holds what the status line says and
//! what the workspace did (or did not) change, write or select.

// Off unix the tests that use some of these are compiled out (issue #369).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_api::project::fixtures::STORE_FIXTURE;
use mantra_api::project::{Agent, Recorder};
use mantra_tui::action::Action;
use mantra_tui::agent::{AgentConfig, ProposalStatus};
use mantra_tui::app::ModelView;
use mantra_tui::command::SuggestionKind;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::{screen_lines, App, CompareView, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const A: &str = "import-20261017-120000-0001";
const B: &str = "import-20261017-120000-0002";
const C: &str = "import-20261017-120000-0003";
const D: &str = "import-20261017-120000-0004";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The project run that `validation/run-bundle/golden_bundle_c` became in the committed store: `just
/// validation` rewrites the bundle, and its id with it, whenever its study moves.
fn golden_bundle_c_run_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle_c/manifest.json")).unwrap(),
    )
    .unwrap();
    format!("run-{}", manifest["bundle_id"].as_str().unwrap())
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn simulation_report() -> PathBuf {
    root().join("validation/simulation/reports/oral_simulation_replicates.json")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-coverage-dispatch-{label}-{}",
        std::process::id()
    ));
    remove(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Removes a tree whose files a project store made read-only.
fn remove(dir: &Path) {
    if dir.exists() {
        make_writable(dir);
        let _ = fs::remove_dir_all(dir);
    }
}

fn make_writable(path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(path) {
        let mut permissions = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        let _ = fs::set_permissions(path, permissions);
        if meta.is_dir() {
            for entry in fs::read_dir(path).unwrap().flatten() {
                make_writable(&entry.path());
            }
        }
    }
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// A copy of the committed project store, writable, under `dir`.
fn store_copy(dir: &Path) -> PathBuf {
    let store = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &store);
    make_writable(&store);
    store
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn draw(app: &mut App, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn select(app: &mut App, name: &str) {
    app.selected = app
        .opened
        .iter()
        .position(|e| e.name() == name)
        .unwrap_or_else(|| panic!("{name} is not opened"));
}

/// Runs a command as the palette does and returns the status line; asserts how it ended.
fn run(app: &mut App, command: &str, argument: &str, ok: bool) -> String {
    let ran = app.dispatch(command, argument, "palette");
    assert_eq!(ran, ok, "{command} {argument}: {}", app.status);
    assert_eq!(
        app.status_kind == StateKind::Fail,
        !ok,
        "{command} {argument}: {:?} {}",
        app.status_kind,
        app.status
    );
    app.status.clone()
}

fn fixed_recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "mantra-ui".into(),
            user: None,
        },
        recorded_at: "2026-11-16T12:00:00Z".into(),
    }
}

// ---- model: a file's draft and a project run's revision ----

#[test]
fn a_model_files_draft_is_saved_never_committed_and_a_typed_column_needs_the_palette() {
    let dir = scratch("model-file");
    let path = dir.join("oral.model.json");
    fs::copy(
        root().join("fixtures/one_compartment_oral.model.json"),
        &path,
    )
    .unwrap();
    let original = fs::read(&path).unwrap();
    let mut app = App::open(vec![path.clone()], plain());

    // A model file is no project run: there is no revision to revise.
    let said = run(&mut app, "model", "revise", false);
    assert!(
        said.starts_with("model revise: the selected artifact is not a project run"),
        "{said}"
    );
    assert!(app.draft().is_none());
    // `commit` reads its options before anything else, and names one it does not know.
    let said = run(&mut app, "model", "commit --note x --tag y", false);
    assert_eq!(
        said,
        "model commit: `--tag` is neither --note TEXT nor --name NAME"
    );
    run(&mut app, "model", "set-parameter CL --value 5", true);
    let said = run(&mut app, "model", "commit --note \"CL at 5\"", false);
    assert!(
        said.starts_with("model commit: a model file's draft is saved (`model save`)"),
        "{said}"
    );
    assert_eq!(app.draft().unwrap().steps.len(), 1, "the draft is kept");
    assert_eq!(fs::read(&path).unwrap(), original, "and nothing is written");

    // A refusal naming a column of an expression not typed in the palette leaves its cursor.
    assert!(app.palette.input.is_empty());
    let refused = app
        .run_command(
            "model",
            "set-expression CL_i --expression \"2 * CL * exp(ETA_CL\"",
        )
        .unwrap_err();
    assert!(refused.contains("column 20"), "{refused}");
    assert_eq!(app.palette.cursor, 0);
    assert_eq!(
        app.draft().unwrap().steps.len(),
        1,
        "the refused edit added nothing"
    );
    remove(&dir);
}

#[test]
fn model_check_names_a_model_that_does_not_compile_its_notices_and_a_save_says_so() {
    let dir = scratch("model-check");
    let path = dir.join("new.model.json");
    let mut app = App::open(Vec::new(), plain());
    run(
        &mut app,
        "model",
        &format!("new {} --id from-nothing", path.display()),
        true,
    );
    // The file as written: it loads and does not compile, and the check says so in one line.
    let said = run(&mut app, "model", "check", true);
    assert!(
        said.starts_with("model check: the file does not compile: "),
        "{said}"
    );
    assert_eq!(app.view, MainView::Model(ModelView::Output));
    assert!(
        app.model_output.contains("\"compiles\": false"),
        "{}",
        app.model_output
    );
    // One edit: the draft still does not compile, and the check names the draft.
    run(
        &mut app,
        "model",
        "add-parameter CL 4.0 --unit L/h --domain positive --role structural",
        true,
    );
    let said = run(&mut app, "model", "check", true);
    assert!(
        said.starts_with("model check: the draft does not compile: "),
        "{said}"
    );
    assert_eq!(
        app.view,
        MainView::Model(ModelView::Draft),
        "the draft page stays"
    );
    // A save writes it as it is and says it does not compile yet.
    let said = run(&mut app, "model", "save", true);
    assert!(said.starts_with("saved 1 edit to"), "{said}");
    assert!(said.contains("(does not compile yet)"), "{said}");
    let written: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(written["scientific_model"]["parameters"][0]["id"], "CL");

    // A model whose compilation carries a notice: the check counts it and points to the page.
    let mut five = App::open(
        vec![root().join("fixtures/mammillary_five_compartment.model.json")],
        plain(),
    );
    assert!(matches!(five.selected_entry(), Some(Opened::Model(_))));
    let said = run(&mut five, "model", "check", true);
    assert_eq!(
        said,
        "model check: the file compiles, 1 notice(s) on the output page (`model output`)"
    );
    remove(&dir);
}

#[test]
fn a_project_runs_revision_draft_is_kept_across_revise_and_committed_once_named() {
    let dir = scratch("revise");
    let store = store_copy(&dir);
    let mut app = App::open(vec![store.clone()], plain());
    app.fixed_recorder = Some(fixed_recorder());
    select(&mut app, A);
    let (_, source, view) = app
        .selected_revision()
        .expect("an imported run has its data cut");

    // Before a revision is committed, `fit revision` is the selected run's revision and view;
    // three words are neither the pair nor nothing.
    let said = run(&mut app, "fit", "revision a b c", false);
    assert_eq!(said, "fit revision: REVISION and VIEW together, or neither");
    run(&mut app, "fit", "revision --max-iterations 2", true);
    let page = app.request.as_ref().unwrap().text(false);
    assert!(page.contains(&format!("revision   {source}")), "{page}");
    // A project attempt is recorded by the project here, never at a site.
    let said = run(&mut app, "submit", "--profile site.json", false);
    assert!(
        said.starts_with("submit --profile: a project attempt is recorded by the project"),
        "{said}"
    );
    let said = run(&mut app, "submit", "now", false);
    assert_eq!(said, "submit: `now` is neither `again` nor --profile PATH");

    let said = run(&mut app, "model", "revise", true);
    assert!(
        said.contains(&format!("a draft of revision {source}")),
        "{said}"
    );
    // Nothing edited: nothing to record.
    let said = run(&mut app, "model", "commit", false);
    assert_eq!(
        said,
        "model commit: the draft has no edits: nothing to record"
    );
    let parameter = app.shown_model().unwrap().scientific_model.parameters[0]
        .id
        .0
        .clone();
    run(
        &mut app,
        "model",
        &format!("set-parameter {parameter} --value 3"),
        true,
    );
    // Revising again keeps the draft and its edit.
    run(&mut app, "model", "revise", true);
    assert_eq!(app.draft().unwrap().steps.len(), 1);
    assert_eq!(app.view, MainView::Model(ModelView::Draft));

    // A name the store refuses: the revision is recorded, the naming failed, by name.
    let said = run(&mut app, "model", "commit --name bad:name", false);
    assert!(said.starts_with("model commit: recorded rev:"), "{said}");
    assert!(said.contains("but naming it bad:name failed"), "{said}");
    let refs = fs::read_to_string(store.join("refs.json")).unwrap();
    assert!(!refs.contains("bad:name"), "{refs}");
    // The draft is still there; the same operations are the same revision, named this time.
    let said = run(
        &mut app,
        "model",
        "commit --note \"CL at 3\" --name revised",
        true,
    );
    assert!(said.contains(" as revised (transformed from "), "{said}");
    let (_, revision, committed_view) = app.committed.clone().unwrap();
    assert_eq!(committed_view, view);
    assert!(app.draft().is_none());
    let refs: Value =
        serde_json::from_str(&fs::read_to_string(store.join("refs.json")).unwrap()).unwrap();
    assert_eq!(refs["refs"]["revised"]["id"], revision.as_str());
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    remove(&dir);
}

#[test]
fn fit_revision_with_nothing_to_name_says_how_to_name_one() {
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        plain(),
    );
    let said = run(&mut app, "fit", "revision", false);
    assert_eq!(
        said,
        "fit revision: select a project run, `model commit` a revision, or name REVISION VIEW"
    );
    assert!(app.request.is_none());
    // A project command that submits is made from a request, which previews it first.
    for leaf in ["submit", "tune", "tune-resume", "run-pipeline"] {
        let said = run(&mut app, "project", &format!("{leaf} --project x"), false);
        assert_eq!(
            said,
            format!("project {leaf}: a submission is made from a request (`fit revision`, then `submit`), which previews it first")
        );
    }
}

// ---- the comparison's moves ----

#[test]
fn the_comparisons_moves_from_outside_its_view_name_what_they_lack_and_where_they_go() {
    let dir = scratch("compare");
    let store = store_copy(&dir);
    // D's attempt did not complete: a comparison names it failed, not missing.
    let attempt = store.join(format!("manifests/attempts/{D}.json"));
    let mut record: Value = serde_json::from_slice(&fs::read(&attempt).unwrap()).unwrap();
    record["execution"]["state"] = json!("failed");
    fs::write(&attempt, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    let mut app = App::open(vec![store.clone()], plain());

    // One mark and no comparison: the moves over a comparison say there is none.
    select(&mut app, A);
    run(&mut app, "mark", "", true);
    for (argument, expected) in [
        ("next", "compare: no comparison is shown; `compare` first"),
        ("prev", "compare: no comparison is shown; `compare` first"),
        ("save", "compare save: no comparison is shown"),
    ] {
        assert_eq!(run(&mut app, "compare", argument, false), expected);
    }
    // A candidate that is not a fit is never compared: there is no candidate to step to.
    select(&mut app, C);
    run(&mut app, "mark", "", true);
    run(&mut app, "compare", "", true);
    assert_eq!(app.comparison.as_ref().unwrap().compared_candidates(), 0);
    assert_eq!(
        run(&mut app, "compare", "next", false),
        "compare: no compared candidate"
    );
    run(&mut app, "compare", "clear", true);

    // A, B and the failed D: D is named by its standing and its reason.
    for attempt in [A, B, D] {
        select(&mut app, attempt);
        run(&mut app, "mark", "", true);
    }
    run(&mut app, "compare", "", true);
    let state = app.comparison.as_ref().unwrap();
    assert_eq!(state.compared_candidates(), 1);
    assert_eq!(state.role_of(D), "C, failed: attempt failed");
    assert_eq!(
        run(&mut app, "compare", "show C", false),
        format!("compare show: {D} is C, failed: attempt failed")
    );

    // On the subject terms, the plot cursor carries the table's row with it.
    run(&mut app, "compare", "subjects", true);
    assert_eq!(app.view, MainView::Compare(CompareView::Subjects));
    app.focus = Focus::Plot;
    app.handle(Action::Right);
    app.handle(Action::Right);
    let point = app.cursor_point().expect("a point under the cursor");
    assert!(point.x >= 1.0, "{point:?}");
    assert_eq!(app.events_cursor, point.x as usize);
    let row = app.events_cursor;

    // Opened from the comparison, then another of its runs: the place left is the first one.
    run(&mut app, "compare", "open B", true);
    assert_eq!(app.view, MainView::Observations);
    run(&mut app, "compare", "open A", true);
    assert_eq!(app.selected_entry().unwrap().name(), A);
    let said = run(&mut app, "compare", "", true);
    assert!(said.starts_with("back to the comparison"), "{said}");
    assert_eq!(app.view, MainView::Compare(CompareView::Subjects));
    assert_eq!(app.events_cursor, row);

    // `show` and `next` from a run's own view come back to the comparison's estimates.
    run(&mut app, "compare", "open B", true);
    let said = run(&mut app, "compare", "show B", true);
    assert!(
        said.contains(&format!("B candidate {B} (1 of 1)")),
        "{said}"
    );
    assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    run(&mut app, "compare", "open A", true);
    let said = run(&mut app, "compare", "next", true);
    assert_eq!(said, format!("candidate B: {B} (1 of 1 compared)"));
    assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    assert_eq!((app.events_cursor, app.plot_cursor), (0, 0));

    // `compare revise` with no letter is the candidate shown, opened and revised.
    let said = run(&mut app, "compare", "revise", true);
    assert!(
        said.starts_with(&format!("opened B {B}; the comparison stands")),
        "{said}"
    );
    assert!(
        said.contains("model revise: a draft of revision rev:"),
        "{said}"
    );
    assert_eq!(app.selected_entry().unwrap().name(), B);
    assert_eq!(app.view, MainView::Model(ModelView::Draft));
    assert!(app.comparison.is_some());
    remove(&dir);
}

// ---- jobs: a result named before it exists ----

fn hostname() -> String {
    mantra_api::jobs::state::local_hostname()
}

/// A job directory whose request names `result` and runs `argv`; `ended` writes the committed
/// fixture's exit record (a completed run), else a supervisor record naming this test's own
/// process on this host, so the job reads as running for as long as the test does.
fn job(dir: &Path, id: &str, argv: &[&str], result: Value, ended: bool) -> PathBuf {
    let job = dir.join(id);
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": id,
            "created_at": "2026-11-16T12:00:00Z",
            "argv": argv,
            "cwd": dir.display().to_string(),
            "result": result,
            "submitted_by": {"frontend": "mantra", "pid": 1, "hostname": hostname()}
        }))
        .unwrap(),
    )
    .unwrap();
    if ended {
        fs::copy(
            root().join("validation/project/fixtures/jobs/exit.json"),
            job.join("exit.json"),
        )
        .unwrap();
    } else {
        let pid = std::process::id();
        fs::write(
            job.join("supervisor.json"),
            serde_json::to_vec_pretty(&json!({
                "schema_version": "mantra.job-supervisor/v1alpha1",
                "supervisor_pid": pid,
                "child_pid": pid,
                "child_pgid": pid,
                "started_at": "2026-11-16T12:00:01Z",
                "hostname": hostname(),
                "mantra_version": "0"
            }))
            .unwrap(),
        )
        .unwrap();
    }
    fs::write(
        job.join("progress.jsonl"),
        "{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":0,\"elapsed_ms\":0,\"level\":\"normal\",\"event\":\"run_started\",\"command\":\"fit\",\"status\":\"running\"}\n",
    )
    .unwrap();
    job
}

#[test]
fn a_jobs_result_is_named_as_the_jobs_until_it_exists_and_a_run_record_opens_its_project() {
    let dir = scratch("result");
    let store = store_copy(&dir);
    let fit = ["mantra", "fit", "m.json", "e.json"];
    let ended = job(
        &dir,
        "fit-20261116-120000-0001",
        &fit,
        json!({"kind": "bundle", "path": dir.join("ended-bundle").display().to_string()}),
        true,
    );
    let running = job(
        &dir,
        "fit-20261116-120000-0002",
        &fit,
        json!({"kind": "bundle", "path": dir.join("running-bundle").display().to_string()}),
        false,
    );
    let recorded = job(
        &dir,
        "fit-20261116-120000-0003",
        &fit,
        json!({"kind": "run_record", "project": store.display().to_string(), "run_id": golden_bundle_c_run_id()}),
        true,
    );
    let show = job(
        &dir,
        "show-20261116-120000-0004",
        &["mantra", "project", "show"],
        json!({"kind": "output", "path": dir.join("show.json").display().to_string()}),
        true,
    );
    // A job whose request is not a request: it is listed, and its result cannot be named.
    let unread = dir.join("fit-20261116-120000-0005");
    fs::create_dir_all(&unread).unwrap();
    fs::write(unread.join("request.json"), "{ not a request").unwrap();
    let mut app = App::open(
        vec![
            golden(),
            ended.clone(),
            running.clone(),
            recorded,
            show,
            unread,
        ],
        plain(),
    );
    assert_eq!(app.opened.len(), 6);
    select(&mut app, "fit-20261116-120000-0005");
    assert!(app.selected_entry().unwrap().job().is_some());
    assert_eq!(
        run(&mut app, "result", "", false),
        "result: the job's request does not read"
    );

    // Not a job: `result` says so.
    app.selected = 0;
    assert_eq!(app.selected_entry().unwrap().kind_word(), "bundle");
    let said = run(&mut app, "result", "", false);
    assert_eq!(said, "result: the selected artifact is not a job");

    // A job that ended without its result: `open` of the path and `result` both say why.
    let missing = dir.join("ended-bundle");
    let said = run(&mut app, "open", &missing.display().to_string(), false);
    assert_eq!(
        said,
        format!(
            "open: {} is the result job fit-20261116-120000-0001 was to write; it ended completed without writing it",
            missing.display()
        )
    );
    select(&mut app, "fit-20261116-120000-0001");
    let said = run(&mut app, "result", "", false);
    assert!(
        said.starts_with("result: job fit-20261116-120000-0001 ended completed without writing"),
        "{said}"
    );
    assert!(said.contains("its exit record and log say why"), "{said}");

    // A job still running: its result is where it will be, and the run list says `c` cancels.
    select(&mut app, "fit-20261116-120000-0002");
    assert_eq!(app.selected_entry().unwrap().status_word(), "running");
    let said = run(&mut app, "result", "", false);
    assert!(
        said.starts_with(
            "result: job fit-20261116-120000-0002 is still running; its result will be at"
        ),
        "{said}"
    );
    app.focus = Focus::Runs;
    let keys = app.panel_keys();
    assert!(
        keys.contains(&(
            "c".to_string(),
            "request the cancellation of fit-20261116-120000-0002".to_string()
        )),
        "{keys:?}"
    );
    assert!(!running.join("cancel").exists(), "nothing was requested");

    // A job that names no analysis gives no request.
    select(&mut app, "show-20261116-120000-0004");
    let said = run(&mut app, "fit", "", false);
    assert!(
        said.starts_with("fit: the selected ")
            && said.ends_with(" names no model and events of an analysis"),
        "{said}"
    );
    assert!(app.request.is_none());

    // A run record's result is its project: `result` opens the project's runs.
    let before = app.opened.len();
    select(&mut app, "fit-20261116-120000-0003");
    let said = run(&mut app, "result", "", true);
    assert!(said.starts_with("result: opened 4 more"), "{said}");
    assert!(said.ends_with(&format!("({})", store.display())), "{said}");
    assert_eq!(app.opened.len(), before + 4);
    assert!(app.selected_entry().unwrap().project_run().is_some());
    remove(&dir);
}

// ---- requests: what each kind of artifact gives a request ----

#[test]
fn a_request_is_made_from_a_bundles_files_and_refused_by_name_for_what_names_none() {
    let dir = scratch("request");
    let store = store_copy(&dir);
    let source = dir.join("all_states.csv");
    let profile = dir.join("all_states.binding.json");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    fs::copy(fixtures.join("all_states.csv"), &source).unwrap();
    fs::copy(fixtures.join("all_states.binding.json"), &profile).unwrap();
    let mut app = App::open(vec![golden(), simulation_report(), store], plain());
    app.jobs_root = Some(dir.join("jobs"));
    // Nothing prepared: the request view is not available and says how to start one.
    assert_eq!(
        app.view_available(MainView::Request).unwrap_err(),
        "request: none is being prepared; `fit` on a model and its events starts one"
    );

    for (name, expected) in [
        (
            "oral_simulation_replicates.json",
            "fit: the selected artifact (simulation report) is not a model with its events",
        ),
        (
            A,
            "fit: a project run's analysis is submitted to its project: `fit revision` (from the run) records it as a project attempt",
        ),
    ] {
        select(&mut app, name);
        assert_eq!(run(&mut app, "fit", "", false), expected);
    }
    run(
        &mut app,
        "bind",
        &format!("{} {}", source.display(), profile.display()),
        true,
    );
    assert!(app.selected_entry().unwrap().binding().is_some());
    assert_eq!(
        run(&mut app, "simulate", "", false),
        "simulate: a job reads files: `bind save EVENTS` writes the bound events, then open the model with them"
    );
    assert!(app.request.is_none());

    // A bundle directory: the request reads the bundle's own model and events files.
    app.selected = 0;
    let said = run(&mut app, "fit", "--max-iterations 2", true);
    assert!(
        said.starts_with("fit: previewed; the request is ready"),
        "{said}"
    );
    let request = app.request.as_ref().unwrap();
    let argv = request.argv().join(" ");
    let model = std::path::absolute(golden().join("model/package.json")).unwrap();
    assert!(argv.contains(&model.display().to_string()), "{argv}");
    assert!(argv.contains("events.json"), "{argv}");
    assert_eq!(app.view, MainView::Request);
    assert_eq!(app.focus, Focus::Plot);

    // `set` and `unset` need one option.
    assert_eq!(
        run(&mut app, "set", "", false),
        "set: an option is needed (--FLAG)"
    );
    assert_eq!(
        run(&mut app, "unset", "--max-iterations 2", false),
        "unset: one option at a time"
    );
    assert!(app
        .request
        .as_ref()
        .unwrap()
        .argv()
        .join(" ")
        .contains("--max-iterations 2"));

    // The palette line says what the request page's keys are, in either glyph set.
    let shown = draw(&mut app, 160, 40);
    assert!(
        shown.contains("up/down left/right scroll - set --FLAG VALUE - unset --FLAG - submit"),
        "{shown}"
    );
    app.theme = Theme::full();
    let shown = draw(&mut app, 160, 40);
    assert!(
        shown.contains("↑↓ ←→ scroll · set --FLAG VALUE · unset --FLAG · submit"),
        "{shown}"
    );
    remove(&dir);
}

#[test]
fn a_request_whose_preview_fails_is_shown_and_never_submitted() {
    let dir = scratch("preview");
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        plain(),
    );
    app.jobs_root = Some(dir.join("jobs"));
    // A value the CLI's parser refuses: its dry run says nothing it would submit.
    let said = run(&mut app, "fit", "--max-iterations abc", true);
    assert!(
        said.starts_with("fit: previewed; the preview failed: "),
        "{said}"
    );
    assert!(said.contains("invalid value 'abc'"), "{said}");
    assert!(app.request.as_ref().unwrap().preview.is_err());
    let said = run(&mut app, "submit", "", false);
    assert!(
        said.starts_with("submit: no preview, nothing was submitted: "),
        "{said}"
    );
    assert!(!dir.join("jobs").exists(), "no job was written");
    remove(&dir);
}

// ---- simulation and diagnostics reports ----

#[test]
fn reports_open_on_their_own_view_keep_a_replicate_across_reports_and_refuse_an_empty_one() {
    let dir = scratch("reports");
    let first = dir.join("first.json");
    let second = dir.join("second.json");
    let empty = dir.join("empty.json");
    let diagnostics = dir.join("diag.json");
    fs::copy(simulation_report(), &first).unwrap();
    fs::copy(simulation_report(), &second).unwrap();
    let mut report: Value =
        serde_json::from_slice(&fs::read(simulation_report()).unwrap()).unwrap();
    report["records"] = json!([]);
    fs::write(&empty, serde_json::to_vec(&report).unwrap()).unwrap();
    fs::copy(golden().join("diagnostics.json"), &diagnostics).unwrap();
    let mut app = App::open(vec![first, second, empty, diagnostics], plain());
    assert_eq!(app.opened.len(), 4);

    // A simulation report's own view is the simulation, a diagnostics report's the residuals.
    select(&mut app, "first.json");
    assert_eq!(run(&mut app, "plot", "", true), "plot: simulation");
    assert_eq!(app.view, MainView::Simulation);
    run(&mut app, "replicate", "3", true);
    // The next report has replicate 3 too: it comes along.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    assert_eq!(app.selected_entry().unwrap().name(), "second.json");
    assert_eq!(app.replicate, Some(3));
    assert_eq!(app.view, MainView::Simulation);

    // A report with no records has no subject and no replicate to choose.
    select(&mut app, "empty.json");
    assert_eq!(
        run(&mut app, "subject", "", false),
        "subject: none in the selected artifact"
    );
    assert_eq!(
        run(&mut app, "replicate", "", false),
        "replicate: the report holds no records"
    );

    select(&mut app, "diag.json");
    assert_eq!(run(&mut app, "plot", "", true), "plot: residuals");
    assert_eq!(app.view, MainView::Residuals);
    let chosen = run(&mut app, "residual", "iwres prediction", true);
    // With no words, `residual` shows the kind and axis already chosen.
    app.view = MainView::Shrinkage;
    assert_eq!(run(&mut app, "residual", "", true), chosen);
    assert_eq!(app.view, MainView::Residuals);

    // A search that hides the selection moves it to the first run it shows.
    select(&mut app, "first.json");
    let said = run(&mut app, "search", "diag", true);
    assert!(said.starts_with("1 runs match"), "{said}");
    assert_eq!(app.selected_entry().unwrap().name(), "diag.json");
    assert_eq!(app.focus, Focus::Runs);
    // One that keeps it leaves it.
    let said = run(&mut app, "search", "json", true);
    assert_eq!(said, "4 runs match");
    assert_eq!(app.selected_entry().unwrap().name(), "diag.json");
    run(&mut app, "search", "", true);

    remove(&dir);
}

// ---- the agent: one proposal reviewed at a time ----

fn ask(app: &mut App, question: &str) {
    app.handle(Action::FocusPalette);
    app.handle(Action::Paste(format!("@{question}")));
    app.handle(Action::Enter);
}

fn answered(app: &mut App) {
    let start = Instant::now();
    while app.agent_waiting.is_some() {
        app.handle(Action::Tick);
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "the agent did not answer: {}",
            app.status
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_proposal_is_rejected_alone_an_accepted_one_that_fails_is_said_so_and_the_page_returns() {
    let fake = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake-agent");
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        plain(),
    );
    app.agent = Some(AgentConfig::parse(&fake.display().to_string()).unwrap());
    // A question is needed.
    assert_eq!(
        run(&mut app, "ask", "  ", false),
        "ask: a question is needed (`@TEXT`)"
    );
    assert!(app.agent_waiting.is_none());

    // While it answers, there is nothing to accept yet.
    ask(&mut app, "hang forever");
    assert!(app.agent_waiting.is_some());
    assert_eq!(
        run(&mut app, "accept", "1", false),
        "accept: the agent has not answered yet"
    );
    app.handle(Action::Escape);
    assert!(app.agent_waiting.is_none());

    ask(&mut app, "propose a fit");
    answered(&mut app);
    let journal = app.journal.len();
    // One rejected by its number: it is set aside, the others stay pending, nothing ran.
    assert_eq!(
        run(&mut app, "reject", "2", true),
        "rejected proposal 2: `plot timeline`"
    );
    let proposals = &app.exchange.as_ref().unwrap().proposals;
    assert_eq!(proposals[1].status, ProposalStatus::Rejected);
    assert_eq!(proposals[0].status, ProposalStatus::Pending);
    assert_eq!(
        app.journal.len(),
        journal + 1,
        "only the rejection is journaled"
    );
    // `submit` with no request: the accepted proposal ran, refused, and the line says both.
    let said = run(&mut app, "accept", "3", false);
    assert!(
        said.starts_with("accepted proposal 3 (`submit `): submit: no request"),
        "{said}"
    );
    assert!(matches!(
        app.exchange.as_ref().unwrap().proposals[2].status,
        ProposalStatus::Accepted { ok: false, .. }
    ));
    let ran = &app.journal[app.journal.len() - 2];
    assert_eq!(
        (ran.source, ran.command.as_str(), ran.ok),
        ("agent", "submit", false)
    );

    // `agent` returns to the last answer from wherever the workspace is.
    run(&mut app, "plot", "timeline", true);
    assert_eq!(run(&mut app, "agent", "", true), "the agent's last answer");
    assert_eq!(app.view, MainView::Agent);
    assert_eq!(app.focus, Focus::Plot);
    let page = draw(&mut app, 160, 50);
    assert!(page.contains("1. fit --max-iterations 2"), "{page}");
    assert!(page.contains("rejected"), "{page}");
}

// ---- bind: the arguments of a preview and of its save ----

#[test]
fn bind_names_a_missing_or_extra_path_and_saves_with_its_unit_definitions() {
    let dir = scratch("bind");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let source = fixtures.join("all_states.csv");
    let profile = fixtures.join("all_states.binding.json");
    let definitions = root().join("fixtures/opioids.unit-definitions.json");
    let mut app = App::open(Vec::new(), plain());
    // A fourth path is one too many, and nothing is opened.
    let said = run(
        &mut app,
        "bind",
        &format!(
            "{} {} {} {}",
            source.display(),
            profile.display(),
            definitions.display(),
            source.display()
        ),
        false,
    );
    assert_eq!(
        said,
        format!("bind: {} is one path too many", source.display())
    );
    assert!(app.opened.is_empty());
    // A source named .csv that is a directory does not open as a source.
    let folder = dir.join("folder.csv");
    fs::create_dir_all(&folder).unwrap();
    assert_eq!(
        run(
            &mut app,
            "bind",
            &format!("{} {}", folder.display(), profile.display()),
            false
        ),
        "bind: the source did not open"
    );
    assert!(app.selected_entry().unwrap().binding().is_none());
    fs::remove_dir(&folder).unwrap();

    run(
        &mut app,
        "bind",
        &format!("{} {}", source.display(), profile.display()),
        true,
    );
    assert_eq!(
        run(&mut app, "bind", "save", false),
        "bind save: the events file to write is needed"
    );
    let events = dir.join("events.json");
    let said = run(
        &mut app,
        "bind",
        &format!(
            "save {} {} {}",
            events.display(),
            dir.join("report.json").display(),
            dir.join("third.json").display()
        ),
        false,
    );
    assert_eq!(
        said,
        format!(
            "bind save: {} is one path too many",
            dir.join("third.json").display()
        )
    );
    assert!(
        fs::read_dir(&dir).unwrap().next().is_none(),
        "nothing written"
    );
    // The events alone: no report is written or named.
    let said = run(
        &mut app,
        "bind",
        &format!("save {}", events.display()),
        true,
    );
    assert!(said.starts_with("bind save: wrote "), "{said}");
    assert!(
        said.ends_with(&format!("canonical records to {}", events.display())),
        "{said}"
    );
    assert!(mantra_api::data::load_event_document(&fs::read(&events).unwrap()).is_ok());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

    // A source bound under declared unit definitions: the save passes them to the CLI too.
    let molar = root().join("validation/units/fixtures/definitions/mass_molar");
    run(
        &mut app,
        "bind",
        &format!(
            "{} {} {}",
            molar.join("population.csv").display(),
            molar.join("molar.binding.json").display(),
            definitions.display()
        ),
        true,
    );
    let binding = app.selected_entry().unwrap().binding().unwrap();
    assert!(binding.bound());
    assert_eq!(
        binding.definitions_path.as_deref(),
        Some(definitions.as_path())
    );
    let molar_events = dir.join("molar.events.json");
    run(
        &mut app,
        "bind",
        &format!("save {}", molar_events.display()),
        true,
    );
    // What the CLI writes from the same three files.
    let expected = dir.join("cli.events.json");
    mantra_tui::draft::run_cli(&[
        "bind-data".to_string(),
        molar.join("population.csv").display().to_string(),
        "--binding".into(),
        molar.join("molar.binding.json").display().to_string(),
        "--output".into(),
        expected.display().to_string(),
        "--unit-definitions".into(),
        definitions.display().to_string(),
    ])
    .unwrap();
    assert_eq!(
        fs::read(&molar_events).unwrap(),
        fs::read(&expected).unwrap()
    );
    remove(&dir);
}

// ---- the palette's path rows and row numbers ----

#[test]
fn the_palette_lists_six_of_many_paths_none_from_a_missing_directory_and_picks_a_row_by_number() {
    let dir = scratch("palette");
    for i in 1..=8 {
        fs::write(dir.join(format!("f{i}.json")), "{}").unwrap();
    }
    let mut app = App::open(Vec::new(), plain());
    app.handle(Action::FocusPalette);
    app.handle(Action::Paste(format!("open {}/f", dir.display())));
    let paths = |app: &App| {
        app.palette
            .extras
            .iter()
            .filter(|s| s.kind == SuggestionKind::Path)
            .count()
    };
    assert_eq!(paths(&app), 8);
    // Tab: eight names share only `f`; six are said and the rest elided.
    app.handle(Action::FocusNext);
    assert_eq!(
        app.status,
        "open: 8 match: f1.json, f2.json, f3.json, f4.json, f5.json, f6.json, ...; the arrows pick one from the list"
    );
    assert_eq!(app.palette.input, format!("open {}/f", dir.display()));
    // A directory that does not read lists no path at all.
    app.handle(Action::Escape);
    app.handle(Action::Paste(format!("open {}/missing/f", dir.display())));
    assert_eq!(paths(&app), 0);
    assert!(app.palette.extras.is_empty());

    // With nothing typed, a row's number picks it; a command with no argument waits for Enter.
    let mut app = App::open(vec![golden()], plain());
    app.handle(Action::FocusPalette);
    let shown = app
        .palette
        .suggestions
        .len()
        .min(mantra_tui::app::SUGGESTION_ROWS);
    let row = app.palette.suggestions[..shown]
        .iter()
        .position(|s| s.kind == SuggestionKind::Command && s.spec.argument.is_none())
        .unwrap_or_else(|| {
            panic!(
                "{:?}",
                app.palette
                    .suggestions
                    .iter()
                    .map(|s| (s.spec.id, s.spec.argument, s.kind))
                    .collect::<Vec<_>>()
            )
        });
    let id = app.palette.suggestions[row].spec.id;
    app.handle(Action::Char(char::from_digit(row as u32 + 1, 10).unwrap()));
    assert_eq!(app.status, format!("{id}: Enter runs it"));
    assert_eq!(app.palette.input.trim(), id);
    assert!(app.journal.is_empty(), "nothing ran");
    remove(&dir);
}

// ---- keys a panel does not bind, and the footer of a long status ----

#[test]
fn an_unbound_key_in_each_panel_changes_nothing_and_a_long_status_keeps_three_lines() {
    let dir = scratch("keys");
    // A job submitted and not started: its feed is empty.
    let submitted = dir.join("fit-20261116-130000-0001");
    fs::create_dir_all(&submitted).unwrap();
    fs::write(
        submitted.join("request.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "fit-20261116-130000-0001",
            "created_at": "2026-11-16T13:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json"],
            "cwd": dir.display().to_string(),
            "result": {"kind": "output", "path": dir.join("o.json").display().to_string()},
            "submitted_by": {"frontend": "mantra", "pid": 1, "hostname": hostname()}
        }))
        .unwrap(),
    )
    .unwrap();
    let empty_fit = dir.join("fit.json");
    fs::write(
        &empty_fit,
        r#"{"iterations":[],"objective":1.0,"converged":true}"#,
    )
    .unwrap();
    let mut app = App::open(vec![golden(), submitted, empty_fit], plain());
    assert_eq!(app.opened.len(), 3);
    app.set_status("before", StateKind::Neutral);

    // The run list, the details and the model page ignore what they do not bind.
    app.focus = Focus::Runs;
    for action in [Action::Left, Action::Backspace, Action::Delete] {
        app.handle(action);
    }
    assert_eq!((app.selected, app.focus), (0, Focus::Runs));
    app.focus = Focus::Details;
    app.handle(Action::Down);
    app.handle(Action::Delete);
    app.handle(Action::Left);
    assert_eq!((app.details_scroll, app.focus), (1, Focus::Details));
    run(&mut app, "model", "", true);
    app.focus = Focus::Plot;
    app.handle(Action::Down);
    app.handle(Action::Enter);
    app.handle(Action::Backspace);
    assert_eq!(app.model_scroll, (1, 0));
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    // With nothing opened, the model output page is still available (`kinds`, `templates`).
    assert!(App::open(Vec::new(), plain())
        .view_available(MainView::Model(ModelView::Output))
        .is_ok());

    // A job with no record yet: the monitor's strip has nothing to move over.
    app.selected = 1;
    run(&mut app, "monitor", "", true);
    app.focus = Focus::Events;
    app.set_status("before", StateKind::Neutral);
    for action in [
        Action::Down,
        Action::Up,
        Action::End,
        Action::Left,
        Action::Enter,
    ] {
        app.handle(action);
    }
    assert_eq!(app.status, "before");
    assert_eq!(app.monitor_hold, None);
    assert_eq!(app.view, MainView::Monitor);

    // A fit with no iterations: the trace has no point for the cursor.
    app.selected = 2;
    run(&mut app, "plot", "fit", true);
    let spec = app.plot_spec().expect("the trace's specification");
    assert_eq!(mantra_tui::views::plot::cursor_count(&spec, None), 0);
    for action in [Action::Right, Action::End, Action::PageDown] {
        app.handle(action);
    }
    assert_eq!(app.plot_cursor, 0);
    // Its event table has no row: Enter there has no subject to name.
    app.focus = Focus::Events;
    let keys = app.panel_keys();
    assert!(
        keys.contains(&("Enter".to_string(), "select the row's subject".to_string())),
        "{keys:?}"
    );

    // A status longer than three lines of the footer keeps three and says where the rest is.
    let parts: Vec<String> = (1..=12)
        .map(|i| format!("part {i} of a status that runs on"))
        .collect();
    app.set_status(parts.join("; "), StateKind::Warn);
    let shown = draw(&mut app, 80, 30);
    assert!(shown.contains("(`report` has it)"), "{shown}");
    assert!(shown.contains("part 1 of a status"), "{shown}");
    assert!(!shown.contains("part 12 of a status"), "{shown}");
    remove(&dir);
}

// ---- a job at another site whose profile is gone ----

#[test]
fn a_remote_jobs_sync_and_cancel_say_the_clis_refusal_and_request_nothing_here() {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(exe.is_file(), "{} is not built", exe.display());
    let dir = scratch("remote");
    let id = "fit-20261116-140000-0001";
    let job = dir.join(id);
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": id,
            "created_at": "2026-11-16T14:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json"],
            "cwd": dir.display().to_string(),
            "result": {"kind": "output", "path": job.join("o.json").display().to_string()},
            "submitted_by": {"frontend": "mantra-ui", "pid": 1, "hostname": hostname()}
        }))
        .unwrap(),
    )
    .unwrap();
    let profile = dir.join("gone.profile.json");
    fs::write(
        job.join("remote.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.job-remote/v1alpha1",
            "profile": "gone",
            "profile_path": profile.display().to_string(),
            "profile_sha256": "0".repeat(64),
            "adapter": "mantra-sites/0",
            "site": "nowhere",
            "remote_dir": "/remote/jobs/x",
            "manager": "direct",
            "submission": "not_accepted",
            "submitted_at": "2026-11-16T14:00:01Z"
        }))
        .unwrap(),
    )
    .unwrap();
    let mut app = App::open(vec![job.clone()], plain());
    app.mantra = Ok(exe);
    assert_eq!(app.selected_remote_job().as_deref(), Some(job.as_path()));
    assert_eq!(app.selected_entry().unwrap().status_word(), "submitted");

    // The CLI's own refusal, by its command, without its `Error:` prefix.
    for (command, leaf) in [("sync", "job sync: "), ("cancel", "job cancel: ")] {
        let said = run(&mut app, command, "", false);
        assert!(said.starts_with(leaf), "{command}: {said}");
        assert!(!said.contains("Error: "), "{command}: {said}");
        assert!(said.contains("gone.profile.json"), "{command}: {said}");
    }
    assert!(
        !job.join("cancel").exists(),
        "no cancellation was requested here"
    );
    assert_eq!(app.selected_entry().unwrap().status_word(), "submitted");
    remove(&dir);
}

// ---- a plotset's figures stepped backwards ----

struct Silent;

impl mantra_cli::Frontend for Silent {
    fn stdout(&self, _: &str) {}
    fn warning(&self, _: &str) {}
    fn environment(&self) -> mantra_api::bundle::BundleEnvironment {
        mantra_api::bundle::BundleEnvironment::capture(vec!["test".into()])
    }
}

fn cli(args: &[&str]) {
    let mut argv = vec!["mantra"];
    argv.extend(args);
    mantra_cli::run_args(argv, &Silent).unwrap_or_else(|e| panic!("{args:?}: {e:#}"));
}

#[test]
fn figure_prev_steps_back_through_a_plotset_and_wraps_from_the_first_to_the_last() {
    let dir = scratch("figures");
    let project = dir.join("project");
    let p = project.display().to_string();
    cli(&["project", "init", &p, "--name", "figures"]);
    cli(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &golden().display().to_string(),
        "--name",
        "fit",
    ]);
    let plotset = dir.join("plotset.json");
    fs::write(
        &plotset,
        json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "review",
            "sources": {"fit": {"kind": "ref", "name": "fit"}},
            "formats": ["svg"],
            "plots": [
                {"name": "residuals", "builder": "residuals", "arguments": [{"source": "fit"}]},
                {"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]}
            ]
        })
        .to_string(),
    )
    .unwrap();
    cli(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &plotset.display().to_string(),
        "--name",
        "review",
    ]);
    let mut app = App::open(Vec::new(), plain());
    app.project = Some(project.clone());
    app.fixed_recorder = Some(fixed_recorder());
    let said = run(&mut app, "plotset", "review render", true);
    assert!(said.contains("residuals (1/2)"), "{said}");
    let said = run(&mut app, "figure", "prev", true);
    assert!(said.contains("trace (2/2)"), "{said}");
    assert_eq!(app.figures.as_ref().unwrap().index, 1);
    let said = run(&mut app, "figure", "prev", true);
    assert!(said.contains("residuals (1/2)"), "{said}");
    assert_eq!(app.figures.as_ref().unwrap().index, 0);
    assert_eq!(app.view, MainView::Figure);
    remove(&dir);
}
