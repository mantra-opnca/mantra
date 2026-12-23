//! The request page's and the submission's edge cases, opening unusual artifacts, the draft's
//! edge cases, the agent's review page and the `mantra-ui` binary's arguments and terminal
//! (issue #189): each test holds what the workspace says or writes, never only that it ran.
//!
//! Submissions and supervisors are the `mantra` executable of this build (`target/debug/mantra`,
//! which `just check` builds with the workspace); a lost acknowledgement is a shell script that
//! runs it and then fails.

// Off Unix the tests that use some of these are compiled out (issue #294).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_tui::action::Action;
use mantra_tui::agent::{parse_response, AgentConfig, ProposalStatus};
use mantra_tui::draft::{run_cli, Capture, Draft};
use mantra_tui::measure::Measure;
use mantra_tui::open::{open_binding, open_paths};
use mantra_tui::request::Request;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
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
        "mantra-tui-coverage-requests-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

/// A workspace over copies of `model` and `events`, its jobs under `dir/jobs`.
fn workspace(dir: &Path, model: &str, events: &str) -> App {
    let model_copy = dir.join("model.json");
    let events_copy = dir.join("events.json");
    fs::copy(root().join(model), &model_copy).unwrap();
    fs::copy(root().join(events), &events_copy).unwrap();
    let mut app = App::open(vec![model_copy, events_copy], ascii());
    app.jobs_root = Some(dir.join("jobs"));
    app.mantra = Ok(mantra_executable());
    app
}

fn page(app: &App) -> String {
    app.request.as_ref().unwrap().text(false)
}

fn draw(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn run(app: &mut App, command: &str, argument: &str) -> String {
    assert!(
        app.dispatch(command, argument, "palette"),
        "{command} {argument}: {}",
        app.status
    );
    app.status.clone()
}

fn entries(dir: &Path) -> Vec<String> {
    match fs::read_dir(dir) {
        Ok(entries) => entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => Vec::new(),
    }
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
            start.elapsed() < Duration::from_secs(120),
            "the job did not end"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn cli(words: &[&str]) -> String {
    let words: Vec<String> = words.iter().map(|w| w.to_string()).collect();
    run_cli(&words).unwrap_or_else(|e| panic!("mantra {}: {e}", words.join(" ")))
}

#[cfg(unix)]
fn executable_script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(path, format!("#!/bin/sh\n{body}")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

// ---------------------------------------------------------------------------------------------
// The request

#[test]
fn a_request_is_made_only_for_an_analysis_command_whether_one_off_or_in_a_project() {
    let dir = scratch("analysis-only");
    // The catalog decides: a command that reads no events, or is none, is refused by name.
    let make = |command: &str| {
        Request::new(
            command,
            vec![root().join(MODEL), root().join(EVENTS)],
            dir.join("jobs"),
            "model.json".into(),
        )
    };
    let refused = make("inspect-model").unwrap_err();
    assert_eq!(
        refused,
        "a request is made for a command that reads a model and its events and writes --bundle or --output; `mantra inspect-model` is not one"
    );
    let refused = make("ui").unwrap_err();
    assert!(refused.ends_with("`mantra ui` is not one"), "{refused}");
    let refused = make("nope").unwrap_err();
    assert!(
        refused.starts_with("`nope` is not a mantra command; a request is made for ")
            && refused.contains("nca-check"),
        "{refused}"
    );
    assert_eq!(make("nca-check").unwrap().destination.flag, "--output");
    // In a project the revision and view resolve first; the command is refused all the same.
    let project = dir.join("store");
    copy_tree(&root().join("validation/project/fixtures/store"), &project);
    let refused = Request::for_project("vpc", &project, "base", "trial").unwrap_err();
    assert!(refused.contains("`vpc` is not one"), "{refused}");
    let made = Request::for_project("fit", &project, "base", "trial").unwrap();
    assert!(made.source.starts_with("revision "), "{}", made.source);
    assert!(
        entries(&project.join("jobs")).is_empty(),
        "nothing was submitted"
    );
    let _ = fs::remove_dir_all(&dir);
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

#[test]
fn a_setting_replaces_its_earlier_value_and_the_page_says_what_each_one_is_by_default() {
    let dir = scratch("settings");
    let mut app = workspace(&dir, MODEL, EVENTS);
    run(&mut app, "fit", "--max-iterations 3");
    // The result path is one path.
    for argument in ["--bundle", "--bundle a b"] {
        assert!(!app.dispatch("set", argument, "palette"));
        assert_eq!(app.status, "set: set --bundle: one path is needed");
    }
    // A flag with no default value is said to have none; a second value replaces the first.
    let said = run(&mut app, "set", "--covariance-pivot-floor 0");
    assert!(
        said.starts_with("set --covariance-pivot-floor 0;"),
        "{said}"
    );
    let text = page(&app);
    assert!(
        text.contains("  --covariance-pivot-floor 0   (not given by default)"),
        "{text}"
    );
    let row = |key: &str, value: &str| format!("  {key:<31} {value}\n");
    assert!(
        text.contains(&row("covariance pivot floor", "0.0")),
        "{text}"
    );
    assert!(
        text.contains(&row("conditional hessian flag below", "default")),
        "{text}"
    );
    run(&mut app, "set", "--covariance-pivot-floor 1e-10");
    let request = app.request.as_ref().unwrap();
    let floors: Vec<_> = request
        .options
        .iter()
        .filter(|(flag, _)| flag == "--covariance-pivot-floor")
        .collect();
    assert_eq!(floors.len(), 1, "{:?}", request.options);
    assert_eq!(floors[0].1, vec!["1e-10".to_string()]);
    let text = page(&app);
    assert!(text.contains("  --covariance-pivot-floor 1e-10"), "{text}");
    assert!(!text.contains("  --covariance-pivot-floor 0 "), "{text}");
    // A switch is set with no value, and its default is the value the command resolves.
    let said = run(&mut app, "set", "exclude-zero-variance-records");
    assert!(
        said.starts_with("set --exclude-zero-variance-records;"),
        "{said}"
    );
    assert!(
        page(&app).contains("  --exclude-zero-variance-records    (default false)"),
        "{}",
        page(&app)
    );
    // A stopping policy is shown as the fit resolved it.
    run(&mut app, "set", "--conditional-hessian-stop-below 0.1");
    assert!(
        page(&app).contains("  stopping         {\"conditional_hessian_stop_below\":0.1}"),
        "{}",
        page(&app)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_fit_section_names_a_held_request_and_a_population_prior() {
    let dir = scratch("held");
    let mut app = workspace(
        &dir,
        "validation/parameter_holding/fixtures/initial_all_free.model.json",
        "validation/parameter_holding/fixtures/population.events.json",
    );
    run(&mut app, "fit", "");
    assert!(page(&app).contains("  held             nothing held"));
    assert!(page(&app).contains("  prior            none"));
    let held = root().join("validation/parameter_holding/fixtures/held-ka-request.json");
    let said = run(&mut app, "fit", &format!("--held-request {}", s(&held)));
    assert!(said.contains("ready"), "{said}");
    assert!(
        page(&app).contains("  held             a held-parameter request"),
        "{}",
        page(&app)
    );
    let _ = fs::remove_dir_all(&dir);

    let dir = scratch("prior");
    let mut app = workspace(
        &dir,
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
    );
    let prior = root().join("fixtures/population_prior/one_compartment_oral.prior.json");
    let said = run(
        &mut app,
        "fit",
        &format!("--population-prior {}", s(&prior)),
    );
    assert!(said.contains("ready"), "{said}");
    let text = page(&app);
    assert!(
        text.contains("  prior            a population prior (a MAP estimate)"),
        "{text}"
    );
    // Without the prior the same fit is refused (two subjects for six Omega coordinates), so
    // there is no default objective to compare with: the objective is shown unmarked.
    let baseline = app.request.as_ref().unwrap().baseline.clone().unwrap();
    assert_eq!(baseline.status, mantra_api::jobs::PreviewStatus::Refused);
    assert!(baseline.fit.is_none());
    assert!(
        text.contains("  objective        map(LaplaceContinuous)\n"),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A group-LASSO fit (issue #368) is said to be a penalized estimate on its request page, with
/// its penalty and its number of groups; no other fit has the row. Wrong implementation: the
/// penalty dropped from the page, so a penalized fit reads as an ordinary marginal fit.
#[test]
fn the_fit_section_names_a_group_lasso_penalty_and_only_for_a_penalized_fit() {
    let dir = scratch("penalty");
    let mut app = workspace(
        &dir,
        "validation/covariates_bayesian/fixtures/wt_coefficients.model.json",
        "validation/basic/fixtures/simple_covariate.events.json",
    );
    run(&mut app, "fit", "");
    assert!(!page(&app).contains("  penalty "), "{}", page(&app));
    let request =
        root().join("validation/covariates_bayesian/fixtures/wt.group-lasso-request.json");
    let said = run(
        &mut app,
        "fit",
        &format!(
            "--optimizer group-lasso --group-lasso-request {}",
            s(&request)
        ),
    );
    assert!(said.contains("ready"), "{said}");
    let text = page(&app);
    assert!(
        text.contains(
            "  penalty          group LASSO, lambda 0.5 over 2 groups (a penalized estimate, \
             not a marginal fit)"
        ),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_command_with_no_runtime_policy_shows_no_runtime_policy_section() {
    let dir = scratch("diagnostics");
    let mut app = workspace(&dir, MODEL, EVENTS);
    run(&mut app, "fit", "");
    assert!(page(&app).contains("RUNTIME POLICY"));
    let said = run(&mut app, "diagnostics", "");
    assert!(said.contains("ready"), "{said}");
    let text = page(&app);
    assert!(text.starts_with("REQUEST - diagnostics - from "), "{text}");
    assert!(!text.contains("RUNTIME POLICY"), "{text}");
    assert!(!text.contains("FIT, AS IT RESOLVED"), "{text}");
    // A result path the user names is the user's, not the workspace's.
    let output = dir.join("diagnostics.json");
    let said = run(&mut app, "set", &format!("--output {}", s(&output)));
    assert!(
        said.starts_with(&format!("the result goes to {} (--output)", s(&output))),
        "{said}"
    );
    let text = page(&app);
    assert!(
        text.contains(&format!("RESULT\n  --output {}\n", s(&output))),
        "{text}"
    );
    assert!(
        text.contains(&format!("  --output {}   (the result's path)", s(&output))),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_preview_that_fails_says_why_on_the_page_and_in_the_panel_and_submits_nothing() {
    let dir = scratch("failed-preview");
    let mut app = workspace(&dir, MODEL, EVENTS);
    // No request: the request page says how to make one.
    app.view = MainView::Request;
    let screen = draw(&mut app);
    assert!(
        screen.contains("no request: `fit` (or simulate"),
        "{screen}"
    );

    // Refused: the panel says so.
    run(&mut app, "fit", "--optimizer gage");
    let screen = draw(&mut app);
    let title = screen
        .lines()
        .find(|line| line.contains("REQUEST") && line.contains('┌'))
        .unwrap_or_else(|| panic!("{screen}"));
    assert!(title.contains("refused"), "{title}");
    assert!(screen.contains("REFUSED"), "{screen}");

    // An option the command does not have: the CLI's dry run itself fails.
    let said = run(&mut app, "set", "--no-such-flag 1");
    assert!(said.contains("the preview failed"), "{said}");
    let text = page(&app);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert!(lines[0].starts_with("REQUEST - fit - from "), "{text}");
    assert_eq!(lines[1], "");
    assert!(lines[2].starts_with("the preview failed: "), "{text}");
    assert!(lines[2].contains("--no-such-flag"), "{text}");
    let screen = draw(&mut app);
    let title = screen
        .lines()
        .find(|line| line.contains("REQUEST") && line.contains('┌'))
        .unwrap_or_else(|| panic!("{screen}"));
    assert!(title.contains("no preview"), "{title}");
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(
        app.status
            .starts_with("submit: no preview, nothing was submitted:"),
        "{}",
        app.status
    );
    assert!(entries(&dir.join("jobs")).is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg(unix)]
fn a_submission_that_fails_and_left_no_job_is_said_by_its_error_and_recorded_nowhere() {
    let dir = scratch("failed-submit");
    let mut app = workspace(&dir, MODEL, EVENTS);
    run(&mut app, "fit", "--max-iterations 2");
    let down = dir.join("down-mantra");
    executable_script(&down, "echo 'Error: the scheduler is down' >&2\nexit 2\n");
    app.mantra = Ok(down);
    assert!(!app.dispatch("submit", "", "palette"));
    assert_eq!(app.status, "submit: the scheduler is down");
    assert!(app.request.as_ref().unwrap().submitted.is_empty());
    assert!(entries(&dir.join("jobs")).is_empty());
    // It is not taken for a submission: the same request is submitted when asked again.
    assert!(!app.dispatch("submit", "", "palette"));
    assert_eq!(app.status, "submit: the scheduler is down");
    let _ = fs::remove_dir_all(&dir);
}

/// A project over the simple fixtures, with a view that keeps, drops, excludes and resamples.
fn selected_project(dir: &Path) -> PathBuf {
    let project = dir.join("project");
    cli(&["project", "init", &s(&project), "--name", "coverage"]);
    cli(&[
        "project",
        "add-model",
        "--project",
        &s(&project),
        &s(&root().join(MODEL)),
        "--name",
        "base",
    ]);
    cli(&[
        "project",
        "add-data",
        "--project",
        &s(&project),
        &s(&root().join(EVENTS)),
        "--name",
        "all",
    ]);
    let selection = dir.join("selection.json");
    fs::write(
        &selection,
        r#"[{"op": "keep_subjects", "subjects": ["simple-01", "simple-02", "simple-03", "simple-04", "simple-05", "simple-06", "simple-07"]},
            {"op": "drop_subjects", "subjects": ["simple-07"], "reason": "protocol deviation"},
            {"op": "exclude_records", "records": [{"subject": "simple-01", "source_row": 1, "reason": "assay failure"}]}]"#,
    )
    .unwrap();
    cli(&[
        "project",
        "add-view",
        "--project",
        &s(&project),
        "--from",
        "all",
        "--selection",
        &s(&selection),
        "--name",
        "cut",
    ]);
    cli(&[
        "project",
        "add-view",
        "--project",
        &s(&project),
        "--from",
        "cut",
        "--bootstrap-seed",
        "3",
        "--bootstrap-draws",
        "6",
        "--name",
        "boot",
    ]);
    project
}

#[test]
#[cfg(unix)]
fn a_project_attempt_whose_acknowledgement_is_lost_is_read_from_the_steps_receipt_never_submitted_again(
) {
    let dir = scratch("project");
    let project = selected_project(&dir);
    let mut app = App::open(Vec::new(), ascii());
    app.project = Some(project.clone());
    let said = run(&mut app, "fit", "revision base boot --max-iterations 2");
    assert!(said.contains("ready"), "{said}");
    let base = app
        .request
        .as_ref()
        .map(|r| match &r.target {
            mantra_tui::request::Target::Project { revision, .. } => revision.clone(),
            other => panic!("{other:?}"),
        })
        .unwrap();

    // The submission fails and leaves no receipt: an error, and nothing recorded.
    let down = dir.join("down-mantra");
    executable_script(&down, "echo 'Error: the store is locked' >&2\nexit 2\n");
    app.mantra = Ok(down);
    assert!(!app.dispatch("submit", "", "palette"));
    assert_eq!(app.status, "submit: the store is locked");
    assert!(app.request.as_ref().unwrap().submitted.is_empty());
    assert!(entries(&project.join("jobs")).is_empty());

    // The submission is made, its step's model having been changed first, and its answer
    // lost: the step's receipt says what the project recorded.
    let lossy = dir.join("lossy-mantra");
    executable_script(
        &lossy,
        &format!(
            "\"{m}\" model set-parameter \"$4/source/model.json\" CL --value 5 > /dev/null || exit 9\n\"{m}\" \"$@\" > /dev/null\nexit 3\n",
            m = s(&mantra_executable())
        ),
    );
    app.mantra = Ok(lossy);
    let said = run(&mut app, "submit", "");
    assert!(
        said.contains("the acknowledgement failed (")
            && said.contains("the step's receipt records the attempt; nothing was submitted again; the step's model differed from revision"),
        "{said}"
    );
    assert!(said.contains(&base), "{said}");
    let jobs = entries(&project.join("jobs"));
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let request = app.request.as_ref().unwrap();
    assert_eq!(request.submitted.len(), 1);
    assert_eq!(request.submitted[0].job_id, jobs[0]);
    let receipt = entries(&project.join("steps/ui-fit-2/output"));
    assert_eq!(receipt, vec![format!("receipt-{}.json", jobs[0])]);
    assert_eq!(wait_for_end(&mut app), "completed");

    // The run, opened from the project, names the view's selection, operation by operation.
    run(&mut app, "open", &s(&project));
    let cut = app
        .opened
        .iter()
        .find_map(|entry| match entry {
            Opened::Bundle(bundle) => bundle.data_cut.clone(),
            _ => None,
        })
        .expect("a project run with its data cut");
    assert_eq!(
        cut.selection,
        vec![
            "keep 7 subjects".to_string(),
            "drop 1 subjects: protocol deviation".into(),
            "exclude 1 observed records (kept, marked excluded)".into(),
            "resample 6 subjects, seed 3".into(),
        ]
    );
    assert_eq!(cut.subjects, 6);
    assert_ne!(cut.revision_id, base, "the attempt ran the changed model");

    // A CLI warning run in process is kept on the capture, never lost to a terminal.
    let capture = Capture::default();
    let job = project.join("jobs").join(&jobs[0]);
    mantra_cli::run_args(["mantra", "job", "cancel", &s(&job)], &capture).unwrap();
    let warnings = capture.warnings.borrow();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("had already ended"), "{warnings:?}");
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// Opening artifacts

#[test]
fn a_partial_bundle_lists_as_partial_and_a_recorded_simulation_failure_as_failed() {
    let opened = open_paths(&[root().join("validation/run-bundle/golden_bundle_b")]);
    assert_eq!(opened.len(), 1);
    let Opened::Bundle(bundle) = &opened[0] else {
        panic!("{:?}", opened[0].kind_word());
    };
    assert!(bundle.verification.valid, "{:?}", bundle.verification);
    assert_eq!(opened[0].status_word(), "partial");

    let dir = scratch("simulation");
    let report = root().join("validation/simulation/reports/oral_simulation_replicates.json");
    let opened = open_paths(std::slice::from_ref(&report));
    assert_eq!(opened[0].kind_word(), "simulation report");
    assert_eq!(opened[0].status_word(), "completed");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    value["simulation_failure"] = "the solver stopped at t = 3".into();
    let failed = dir.join("failed.json");
    fs::write(&failed, serde_json::to_vec(&value).unwrap()).unwrap();
    let opened = open_paths(&[failed]);
    assert_eq!(opened[0].kind_word(), "simulation report");
    assert_eq!(opened[0].status_word(), "failed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_binding_with_a_missing_file_or_unreadable_definitions_is_invalid_by_name() {
    let dir = scratch("binding");
    let csv = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/workflow.csv");
    let profile = root().join("fixtures/one_compartment_oral.binding.json");
    let definitions = root().join("fixtures/opioids.unit-definitions.json");

    // With its unit definitions: the binding keeps them and is the bind-data command's.
    let opened = open_paths(&[csv.clone(), profile.clone(), definitions.clone()]);
    assert_eq!(
        opened.len(),
        1,
        "the definitions are the binding's, not a file of their own"
    );
    let binding = opened[0].binding().expect("a binding");
    assert_eq!(
        binding.definitions_path.as_deref(),
        Some(definitions.as_path())
    );
    assert_eq!(opened[0].command(), "bind-data");

    // Definitions that do not read: invalid, naming them.
    let broken = dir.join("broken.unit-definitions.json");
    fs::write(
        &broken,
        r#"{"schema_version": "mantra.unit-definitions/v1alpha1", "substances": "none"}"#,
    )
    .unwrap();
    let opened = open_paths(&[csv.clone(), profile.clone(), broken.clone()]);
    let Opened::Invalid { path, reason } = &opened[0] else {
        panic!("{}", opened[0].kind_word());
    };
    assert_eq!(path, &csv);
    assert!(
        reason.starts_with(&format!("parse {}", s(&broken))),
        "{reason}"
    );

    // A source that is not there.
    let missing = dir.join("missing.csv");
    let opened = open_paths(&[missing.clone(), profile.clone()]);
    let Opened::Invalid { reason, .. } = &opened[0] else {
        panic!("{}", opened[0].kind_word());
    };
    assert!(
        reason.starts_with(&format!("read {}", s(&missing))),
        "{reason}"
    );

    // A profile that is not there.
    let gone = dir.join("gone.binding.json");
    let Opened::Invalid { reason, .. } = open_binding(&csv, &gone, None) else {
        panic!("a missing profile binds nothing");
    };
    assert!(
        reason.starts_with(&format!("read {}", s(&gone))),
        "{reason}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_fit_by_adaptive_quadrature_is_named_by_its_nodes_in_the_fit_trace() {
    let dir = scratch("agq");
    let fit = dir.join("agq.json");
    cli(&[
        "fit",
        &s(&root().join(MODEL)),
        &s(&root().join(EVENTS)),
        "--agq-nodes",
        "3",
        "--max-iterations",
        "1",
        "--no-uncertainty",
        "--output",
        &s(&fit),
    ]);
    let mut app = App::open(vec![fit], ascii());
    let entry = app.selected_entry().unwrap();
    assert_eq!(
        entry.fit().unwrap().objective_name(),
        "AdaptiveGaussHermiteContinuous (3 nodes per dimension)"
    );
    run(&mut app, "plot", "fit");
    let screen = draw(&mut app);
    // The panel title draws the declared name in capitals.
    assert!(
        screen
            .to_uppercase()
            .contains("ADAPTIVEGAUSSHERMITECONTINUOUS (3 NODES PER DIMENSION)"),
        "{screen}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// Drafts

#[test]
fn a_draft_refuses_an_empty_edit_and_says_when_it_does_not_compile() {
    let dir = scratch("draft");
    let model = dir.join("model.json");
    fs::copy(root().join(MODEL), &model).unwrap();
    let mut draft = Draft::start(&model).unwrap();
    assert_eq!(draft.apply(&[], "").unwrap_err(), "name an edit");
    assert!(draft.steps.is_empty());
    let words: Vec<String> = ["remove-parameter", "Ka"].map(String::from).to_vec();
    let (_, took) = draft.apply(&words, "remove-parameter Ka").unwrap();
    assert!(took);
    assert_eq!(draft.word(), "draft: 1 edit, does not compile yet");
    let text = draft.text();
    let reason = draft.entry.compile_error.clone().unwrap();
    assert!(
        text.contains(&format!(
            "compiles: not yet, so nothing can be run on it\n  {reason}"
        )),
        "{text}"
    );
    // What a commit would record must read; an edit whose operations do not is named.
    assert_eq!(draft.operations().unwrap().len(), 1);
    draft.steps[0].report["operations"] = serde_json::json!([{"op": "not_an_operation"}]);
    let refused = draft.operations().unwrap_err();
    assert!(
        refused.starts_with("the operations of `remove-parameter Ka` did not read"),
        "{refused}"
    );
    // The file was never written.
    assert_eq!(
        fs::read(&model).unwrap(),
        fs::read(root().join(MODEL)).unwrap()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_revision_draft_is_named_by_its_revision_committed_never_saved_and_never_changed_on_disk() {
    let dir = scratch("revision-draft");
    let bytes = fs::read(root().join(MODEL)).unwrap();
    let revision = "rev:0123456789abcdef0123456789abcdef";
    let mut draft = Draft::from_revision(&dir, revision, &bytes).unwrap();
    let text = draft.text();
    assert!(
        text.starts_with(&format!("draft of revision {revision}: 0 edits not saved")),
        "{text}"
    );
    assert!(
        text.ends_with("`model commit [--note TEXT] [--name NAME]` records it as a new revision (the compile gate); `model undo` takes the last edit back, `model revert` all of them"),
        "{text}"
    );
    // A revision is immutable: its working file going away is not a change on disk.
    fs::remove_file(&draft.path).unwrap();
    assert!(!draft.changed_on_disk());
    let refused = draft.save(None).unwrap_err();
    assert!(
        refused.starts_with(&format!(
            "a draft of revision {revision} is recorded as a new revision"
        )),
        "{refused}"
    );
    // A file draft whose file went away has changed on disk.
    let model = dir.join("model.json");
    fs::write(&model, &bytes).unwrap();
    let plain = Draft::start(&model).unwrap();
    fs::remove_file(&model).unwrap();
    assert!(plain.changed_on_disk());
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// The agent's review page

#[test]
fn the_review_page_says_when_there_is_nothing_to_run_and_what_writes_a_record_or_an_export() {
    let none = parse_response(
        br#"{"message": "Nothing needs doing.", "proposals": []}"#,
        "anything to do",
        "fake-agent",
    )
    .unwrap();
    let text = none.text(&|_| mantra_tui::command::Availability::Available);
    assert!(text.contains("no proposals: nothing to run"), "{text}");
    assert!(!text.contains("PROPOSALS"), "{text}");

    let some = parse_response(
        br#"{"message": "Keep the comparison and the figure.",
             "proposals": [{"command": "compare", "argument": "save", "rationale": "keep it"},
                           {"command": "export", "argument": "fig png", "rationale": ""},
                           {"command": "compare", "argument": "", "rationale": ""}]}"#,
        "keep things",
        "fake-agent",
    )
    .unwrap();
    assert_eq!(
        some.proposals[0].consequence(),
        Some("records the comparison")
    );
    assert_eq!(
        some.proposals[1].consequence(),
        Some("writes a figure's export")
    );
    assert_eq!(some.proposals[2].consequence(), None);
    let text =
        some.text(&|_| mantra_tui::command::Availability::Unavailable("nothing is open".into()));
    assert!(text.contains("     it records the comparison"), "{text}");
    assert!(text.contains("     it writes a figure's export"), "{text}");
    assert!(
        text.contains("     pending, unavailable now: nothing is open"),
        "{text}"
    );
    assert!(!text.contains("why: \n"), "an empty rationale is not shown");
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn an_answered_proposal_shows_on_the_review_page_as_accepted_refused_or_rejected() {
    let dir = scratch("agent");
    let mut app = workspace(&dir, MODEL, EVENTS);
    app.agent = Some(
        AgentConfig::parse(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/fake-agent")
                .display()
                .to_string(),
        )
        .unwrap(),
    );
    // No executable to submit with: an accepted `submit` is refused, and nothing runs.
    app.mantra = Err("no mantra executable in this test".into());
    app.handle(Action::FocusPalette);
    for c in "@propose a fit".chars() {
        app.handle(Action::Char(c));
    }
    app.handle(Action::Enter);
    let start = Instant::now();
    while app.agent_waiting.is_some() {
        app.handle(Action::Tick);
        assert!(start.elapsed() < Duration::from_secs(30), "{}", app.status);
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(app.dispatch("accept", "1", "palette"), "{}", app.status);
    assert!(!app.dispatch("accept", "3", "palette"));
    assert!(app.dispatch("reject", "2", "palette"), "{}", app.status);
    let exchange = app.exchange.clone().unwrap();
    assert!(matches!(
        exchange.proposals[2].status,
        ProposalStatus::Accepted { ok: false, .. }
    ));
    let text = exchange.text(&|id| app.availability(id));
    let state_of = |n: usize| {
        let lines: Vec<&str> = text.lines().collect();
        let at = lines
            .iter()
            .position(|l| l.starts_with(&format!("  {n}. ")))
            .unwrap();
        lines[at + 1..]
            .iter()
            .find(|l| !l.trim_start().starts_with("why:") && !l.trim_start().starts_with("it "))
            .unwrap()
            .trim()
            .to_string()
    };
    assert!(
        state_of(1).starts_with("accepted: fit: previewed"),
        "{text}"
    );
    assert_eq!(state_of(2), "rejected", "{text}");
    assert_eq!(
        state_of(3),
        "accepted, refused: submit: nothing was submitted: no mantra executable in this test",
        "{text}"
    );
    assert!(entries(&dir.join("jobs")).is_empty());
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// The binary

fn ui(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra-ui"))
        .current_dir(root())
        .env_remove("MANTRA_UI_AGENT")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn the_binary_opens_a_project_and_refuses_an_empty_agent_before_any_terminal() {
    let dir = scratch("binary-project");
    let project = dir.join("store");
    copy_tree(&root().join("validation/project/fixtures/store"), &project);
    let output = ui(&[
        "--project",
        &s(&project),
        "--headless",
        "140x30",
        "--frames",
        "2",
        "--dump",
        "--theme",
        "none",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dumped = String::from_utf8_lossy(&output.stdout);
    assert!(
        dumped.contains(" RUNS ") && dumped.contains(" 4 of 4 "),
        "{dumped}"
    );
    assert!(dumped.contains("project run"), "{dumped}");
    assert!(dumped.contains("import-20261017-120000-0001"), "{dumped}");

    let output = ui(&["--agent", "  ", "--headless", "80x24", "--frames", "1"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--agent: the agent's command is empty"),
        "{stderr}"
    );
    let output = ui(&["--agent", "agent 'unclosed", "--headless", "80x24"]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--agent: "),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn an_agent_given_to_the_binary_or_by_its_variable_answers_from_the_palette() {
    let agent = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fake-agent")
        .display()
        .to_string();
    let golden = s(&root().join("validation/run-bundle/golden_bundle"));
    let flagged = ui(&[
        &golden,
        "--agent",
        &agent,
        "--headless",
        "120x30",
        "--script",
        "palette,type:@what now,enter",
        "--frames",
        "60",
        "--dump",
        "--theme",
        "none",
    ]);
    assert!(
        flagged.status.success(),
        "{}",
        String::from_utf8_lossy(&flagged.stderr)
    );
    let dumped = String::from_utf8_lossy(&flagged.stdout);
    assert!(dumped.contains("I do not know."), "{dumped}");

    let by_variable = Command::new(env!("CARGO_BIN_EXE_mantra-ui"))
        .current_dir(root())
        .env("MANTRA_UI_AGENT", &agent)
        .args([
            &golden,
            "--headless",
            "120x30",
            "--script",
            "palette,type:@what now,enter",
            "--frames",
            "60",
            "--dump",
            "--theme",
            "none",
        ])
        .output()
        .unwrap();
    assert!(by_variable.status.success());
    assert!(String::from_utf8_lossy(&by_variable.stdout).contains("I do not know."));

    // Without one, the palette says there is none.
    let without = ui(&[
        &golden,
        "--headless",
        "120x30",
        "--script",
        "palette,type:@what now,enter",
        "--dump",
        "--theme",
        "none",
    ]);
    assert!(without.status.success());
    let dumped = String::from_utf8_lossy(&without.stdout);
    assert!(!dumped.contains("I do not know."), "{dumped}");
    assert!(dumped.contains("no agent"), "{dumped}");
}

#[test]
fn an_empty_measurement_reports_no_latency_and_no_changed_cells() {
    let summary = Measure::default().summary();
    assert_eq!(summary["frames"], 0);
    assert_eq!(summary["latency_p50_us"], 0);
    assert_eq!(summary["latency_p99_us"], 0);
    assert!(summary["mean_changed_cells"].is_null(), "{summary}");
    let mut measure = Measure::default();
    measure.record(
        "draw",
        Duration::from_micros(5),
        Duration::from_micros(7),
        None,
    );
    let summary = measure.summary();
    assert_eq!(summary["latency_p50_us"], 12);
    assert!(
        summary["mean_changed_cells"].is_null(),
        "a frame whose changed cells were not counted is not a frame that changed none"
    );
}

/// The workspace on a pseudo-terminal (`script(1)`, sized by `stty` before the exec), stdin fed
/// by `input` after a second, killed if it has not ended within `limit`.
#[cfg(target_os = "macos")]
fn on_a_terminal(args: &[&str], input: Option<&[u8]>, limit: Duration) -> (bool, Vec<u8>) {
    use std::io::Write;
    use std::process::Stdio;
    let mut command = Command::new("/usr/bin/script");
    command
        .current_dir(root())
        .env_remove("MANTRA_UI_AGENT")
        .args([
            "-q",
            "/dev/null",
            "/bin/sh",
            "-c",
            "stty rows 40 cols 120; exec \"$0\" \"$@\"",
            env!("CARGO_BIN_EXE_mantra-ui"),
        ])
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    command.stdin(if input.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    let mut child = command.spawn().unwrap();
    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut stdout, &mut bytes).unwrap();
        bytes
    });
    if let (Some(input), Some(stdin)) = (input, stdin.as_mut()) {
        std::thread::sleep(Duration::from_secs(1));
        stdin.write_all(input).unwrap();
        stdin.flush().unwrap();
    }
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the workspace on a terminal did not end within {limit:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    drop(stdin);
    (status.success(), reader.join().unwrap())
}

#[cfg(target_os = "macos")]
fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

#[cfg(target_os = "macos")]
fn position(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap_or_else(|| panic!("{:?} not found", String::from_utf8_lossy(needle)))
}

#[cfg(target_os = "macos")]
fn base64_decode(text: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bits = 0u32;
    let mut held = 0;
    let mut out = Vec::new();
    for byte in text.bytes().filter(|b| *b != b'=') {
        let value = ALPHABET.iter().position(|a| *a == byte).unwrap() as u32;
        bits = (bits << 6) | value;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    out
}

#[test]
#[cfg(target_os = "macos")]
fn on_a_terminal_the_workspace_restores_it_once_and_copies_the_record_through_osc_52() {
    const ENTER: &[u8] = b"\x1b[?1049h";
    const LEAVE: &[u8] = b"\x1b[?1049l";
    const PASTE_ON: &[u8] = b"\x1b[?2004h";
    const PASTE_OFF: &[u8] = b"\x1b[?2004l";
    let dir = scratch("terminal");
    let measure = dir.join("measure.json");
    let golden = s(&root().join("validation/run-bundle/golden_bundle"));
    let (ok, bytes) = on_a_terminal(
        &[
            &golden,
            "--theme",
            "none",
            "--script",
            "type:report,enter,char:y,quit",
            "--measure",
            &s(&measure),
        ],
        None,
        Duration::from_secs(20),
    );
    assert!(ok, "{}", String::from_utf8_lossy(&bytes));
    for sequence in [ENTER, LEAVE, PASTE_ON, PASTE_OFF] {
        assert_eq!(count(&bytes, sequence), 1, "{sequence:?}");
    }
    assert!(position(&bytes, ENTER) < position(&bytes, LEAVE));
    // The record copied with `y` reaches the terminal's clipboard as OSC 52.
    let start = position(&bytes, b"\x1b]52;c;") + 7;
    let end = start + bytes[start..].iter().position(|b| *b == 0x07).unwrap();
    let copied = base64_decode(&String::from_utf8_lossy(&bytes[start..end]));
    let record: serde_json::Value = serde_json::from_slice(&copied).unwrap();
    assert_eq!(record["schema_version"], "mantra.ui-diagnostic/v1alpha1");
    // On a terminal the frames are drawn at its size, and changed cells are not counted.
    let report: serde_json::Value = serde_json::from_slice(&fs::read(&measure).unwrap()).unwrap();
    assert_eq!(report["terminal"]["columns"], 120);
    assert_eq!(report["terminal"]["rows"], 40);
    assert!(report["redraws"].as_u64().unwrap() >= 1, "{report}");
    assert!(report["mean_changed_cells"].is_null(), "{report}");
    assert!(report["frames_detail"]
        .as_array()
        .unwrap()
        .iter()
        .all(|f| f["changed_cells"].is_null()));

    // A key read from the terminal itself: Ctrl-C quits, and the terminal is restored.
    let (ok, bytes) = on_a_terminal(
        &[&golden, "--theme", "none"],
        Some(b"\x03"),
        Duration::from_secs(20),
    );
    assert!(ok, "{}", String::from_utf8_lossy(&bytes));
    assert_eq!(count(&bytes, LEAVE), 1);
    assert_eq!(count(&bytes, PASTE_OFF), 1);

    // A panic restores the terminal once, before the message is printed.
    let (ok, bytes) = on_a_terminal(
        &[&golden, "--theme", "none", "--panic-after", "1"],
        None,
        Duration::from_secs(20),
    );
    assert!(!ok);
    assert_eq!(
        count(&bytes, LEAVE),
        1,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(position(&bytes, LEAVE) < position(&bytes, b"forced panic"));
    let _ = fs::remove_dir_all(&dir);
}
