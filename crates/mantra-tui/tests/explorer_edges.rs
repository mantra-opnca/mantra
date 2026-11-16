//! The explorer's edges (issue #289): the plot keys, the refusals of a view the artifact cannot
//! show, reports that do not parse, a fit's captured failures and a diagnostics report's
//! unavailable residuals in the inspector, a bundle whose artifacts include a simulation report
//! and a broken diagnostics file, a progress file in the details pane, and the palette's editing
//! keys.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-edges-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn app(paths: Vec<PathBuf>) -> App {
    App::open(
        paths,
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    )
}

fn draw(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn inspector(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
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

#[test]
fn the_plot_keys_switch_views_and_the_cycle_keys_move_the_residual_axis_and_replicate() {
    let simulation = root().join("validation/simulation/reports/oral_simulation_replicates.json");
    let mut app = app(vec![simulation, golden()]);
    app.focus = Focus::Plot;
    app.handle(Action::Char('N'));
    assert_eq!(app.replicate, Some(0));
    app.handle(Action::Char('P'));
    assert_eq!(app.replicate, Some(9));
    app.handle(Action::Char('e'));
    assert!(app.status.contains("no diagnostics"), "{}", app.status);
    app.handle(Action::Char('s'));
    assert_eq!(app.view, MainView::Simulation);
    // The bundle: residuals, the next kind, the other axis.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    app.focus = Focus::Plot;
    app.handle(Action::Char('e'));
    assert_eq!(app.view, MainView::Residuals);
    let before = app.residual;
    app.handle(Action::Char('x'));
    assert_ne!(app.residual, before);
    app.handle(Action::Char('a'));
    assert!(app.status.ends_with("vs prediction"), "{}", app.status);
    app.handle(Action::Char('a'));
    assert!(app.status.ends_with("vs time"), "{}", app.status);
    app.handle(Action::Char('N'));
    assert!(
        app.status.contains("not a simulation report"),
        "{}",
        app.status
    );
    app.handle(Action::Char('s'));
    assert!(
        app.status.contains("no simulation report"),
        "{}",
        app.status
    );
    // A plot with no argument on a bundle is the observations.
    assert_eq!(app.run_command("plot", "").unwrap(), "plot: observations");
    let error = app.run_command("plot", "shrinkage").map(|_| ());
    assert!(error.is_ok());
    let shown = draw(&mut app);
    assert!(shown.contains("ETA SHRINKAGE (SD, PERCENT)"), "{shown}");
}

#[test]
fn reports_that_do_not_parse_a_fit_with_failures_and_unavailable_residuals_are_shown() {
    let dir = scratch("reports");
    // A fit output whose iterations are not a list.
    let bad_fit = dir.join("bad-fit.json");
    fs::write(&bad_fit, b"{\"iterations\": 3, \"objective\": 1.0}").unwrap();
    // A diagnostics report cut short.
    let bad_diag = dir.join("bad-diagnostics.json");
    fs::write(
        &bad_diag,
        b"{\"schema_version\": \"mantra.diagnostics-report/v1alpha2\", \"model_id\": \"m\"}",
    )
    .unwrap();
    // A fit output with a captured failure and no population predictions.
    let failures = dir.join("failures.json");
    fs::write(
        &failures,
        serde_json::to_vec_pretty(&json!({
            "iterations": [{"iteration": 1, "objective": 2.0, "gradient_norm": 0.1}],
            "objective": 2.0,
            "converged": false,
            "population_evaluation": {
                "total_subjects": 2, "evaluated_subjects": 1, "failed_subjects": 1,
                "subjects": [],
                "failures": [{"subject": "s-2", "message": "mode search diverged"}]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    // A fit output with nothing to plot.
    let bare = dir.join("bare.json");
    fs::write(&bare, b"{\"iterations\": [], \"objective\": 0.0}").unwrap();
    // A diagnostics report with an unavailable residual.
    let mut diagnostics: Value =
        serde_json::from_slice(&fs::read(golden().join("diagnostics.json")).unwrap()).unwrap();
    diagnostics["unavailable_residuals"] = json!([{
        "residual": "npde", "reason": "no simulated covariance", "affected_records": 64
    }]);
    let partial = dir.join("partial-diagnostics.json");
    fs::write(&partial, serde_json::to_vec_pretty(&diagnostics).unwrap()).unwrap();
    // A progress file that cannot be read.
    let feed_dir = dir.join("feed.jsonl");
    fs::write(&feed_dir, b"").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&feed_dir, fs::Permissions::from_mode(0o000)).unwrap();
    }

    let mut app = app(vec![
        bad_fit,
        bad_diag,
        failures,
        bare,
        partial,
        feed_dir,
        dir.join("absent.jsonl"),
    ]);
    let reasons: Vec<String> = app
        .opened
        .iter()
        .map(|e| match e {
            Opened::Invalid { reason, .. } => reason.clone(),
            other => other.kind_word().to_string(),
        })
        .collect();
    assert!(reasons[0].starts_with("fit result:"), "{reasons:?}");
    assert!(reasons[1].starts_with("diagnostics report:"), "{reasons:?}");
    assert_eq!(reasons[2], "fit output");
    assert_eq!(reasons[3], "fit output");
    assert_eq!(reasons[4], "diagnostics report");
    #[cfg(unix)]
    assert!(reasons[5].starts_with("read progress:"), "{reasons:?}");
    assert_eq!(reasons[6], "no such file");
    // The fit with a failure lists it; its observations view is refused for want of records.
    app.selected = 2;
    app.run_command("plot", "fit").unwrap();
    let text = inspector(&app);
    assert!(
        text.contains("FAILURES (1)") && text.contains("s-2: mode search diverged"),
        "{text}"
    );
    assert_eq!(app.selected_entry().unwrap().failures_count(), 1);
    app.selected = 3;
    let error = app.run_command("plot", "observations").unwrap_err();
    assert!(error.contains("no observations"), "{error}");
    // The partial diagnostics report: the warning in the inspector and the count in the list.
    app.selected = 4;
    app.run_command("plot", "residuals").unwrap();
    let text = inspector(&app);
    assert!(
        text.contains("npde unavailable for 64 records: no simulated covariance"),
        "{text}"
    );
    assert_eq!(app.selected_entry().unwrap().status_word(), "partial");
    assert_eq!(app.selected_entry().unwrap().warnings_count(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_simulate_bundle_written_by_the_cli_opens_with_its_simulation() {
    // The kind `simulate --bundle` writes (`simulation_report`), not a guess at it: a bundle the
    // workspace read with another kind opened valid, with no simulation and no problem named.
    let dir = scratch("simulate-bundle");
    let bundle = dir.join("bundle");
    let s = |p: PathBuf| p.display().to_string();
    let capture = mantra_tui::draft::Capture::default();
    mantra_cli::run_args(
        [
            "mantra".to_string(),
            "simulate".into(),
            s(root().join("fixtures/one_compartment_oral.model.json")),
            s(root().join("fixtures/one_compartment_oral.events.json")),
            "--seed".into(),
            "7".into(),
            "--replicates".into(),
            "3".into(),
            "--bundle".into(),
            s(bundle.clone()),
        ],
        &capture,
    )
    .unwrap();
    let app = app(vec![bundle]);
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.status_word(), "completed");
    let simulation = entry.simulation().expect("the bundle's simulation is read");
    assert_eq!(simulation.provenance.replicates, 3);
    match entry {
        Opened::Bundle(b) => assert!(b.problems.is_empty(), "{:?}", b.problems),
        _ => panic!("a bundle opens as a bundle"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_overlay_on_a_screen_smaller_than_it_fits_the_screen() {
    // The help and report overlays are at least three rows: on a two-row or empty screen they
    // are cut to the screen, never placed past it.
    let mut app = app(vec![golden()]);
    app.handle(Action::FocusNext);
    app.handle(Action::Char('?'));
    for (width, height) in [(80, 2), (1, 1), (0, 0)] {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| app.render(frame)).unwrap();
        assert_eq!(terminal.backend().buffer().area.height, height);
    }
}

#[test]
fn a_bundle_carrying_a_simulation_report_and_a_broken_diagnostics_file_opens_both_by_name() {
    let dir = scratch("bundle");
    let bundle = dir.join("bundle");
    copy_dir(&golden(), &bundle);
    fs::copy(
        root().join("validation/simulation/reports/oral_simulation_replicates.json"),
        bundle.join("report.json"),
    )
    .unwrap();
    fs::write(bundle.join("diagnostics.json"), b"{not json").unwrap();
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let template = manifest["artifacts"][0].clone();
    let mut report = template.clone();
    report["kind"] = json!("simulation_report");
    report["path"] = json!("report.json");
    manifest["artifacts"].as_array_mut().unwrap().push(report);
    fs::write(
        bundle.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let mut app = app(vec![bundle]);
    let entry = app.selected_entry().unwrap();
    assert!(
        entry.simulation().is_some(),
        "the report artifact is read by its schema"
    );
    assert!(entry.diagnostics().is_none());
    assert_eq!(
        entry.status_word(),
        "invalid",
        "the tampered manifest fails verification"
    );
    match entry {
        Opened::Bundle(b) => assert!(
            b.problems.iter().any(|p| p.contains("diagnostics.json")),
            "{:?}",
            b.problems
        ),
        other => panic!("{other:?}"),
    }
    // Its events keep the observations view; the simulation view is reachable by name.
    assert_eq!(app.view, MainView::Observations);
    assert_eq!(
        app.run_command("plot", "simulation").unwrap(),
        "plot: simulation"
    );
    let shown = draw(&mut app);
    assert!(shown.contains("SIMULATED OBSERVATIONS"), "{shown}");
    assert!(
        shown.contains("EVENTS"),
        "the strip stays the event table: {shown}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_progress_file_has_its_own_details_section_and_a_jobs_unreadable_record_is_named() {
    let dir = scratch("progress");
    let feed = dir.join("run.jsonl");
    fs::write(&feed, "{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":0,\"elapsed_ms\":0,\"level\":\"normal\",\"event\":\"run_started\",\"command\":\"fit\",\"status\":\"running\"}\nnot json\n").unwrap();
    let job = dir.join("fit-20261018-120000-0009");
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        b"{\"schema_version\": \"mantra.job-request/v1alpha1\"",
    )
    .unwrap();
    let mut app = app(vec![feed, job]);
    app.view = MainView::Observations;
    let text = inspector(&app);
    assert!(
        text.contains("PROGRESS") && text.contains("unparsed lines 1"),
        "{text}"
    );
    app.selected = 1;
    app.view = MainView::Observations;
    let text = inspector(&app);
    assert!(
        text.contains("JOB") && text.contains("request.json:"),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_palette_edits_with_delete_left_right_home_and_end_and_the_strip_says_when_empty() {
    let simulation = root().join("validation/simulation/reports/oral_simulation_replicates.json");
    let mut app = app(vec![simulation]);
    app.handle(Action::Paste("subject x".into()));
    app.handle(Action::Home);
    app.handle(Action::Delete);
    assert_eq!(app.palette.input, "ubject x");
    app.handle(Action::End);
    app.handle(Action::Left);
    app.handle(Action::Backspace);
    assert_eq!(app.palette.input, "ubjectx");
    app.handle(Action::Right);
    app.handle(Action::Char('!'));
    assert_eq!(app.palette.input, "ubjectx!");
    app.handle(Action::Escape);
    assert!(app.palette.input.is_empty());
    // A replicate the report has no records for leaves the strip empty, which it says.
    app.replicate = Some(77);
    app.view = MainView::Simulation;
    let shown = draw(&mut app);
    assert!(shown.contains("no records"), "{shown}");
    assert!(shown.contains("replicate 77"), "{shown}");
}
