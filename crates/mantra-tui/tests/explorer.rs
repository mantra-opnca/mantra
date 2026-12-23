//! The results explorer (issue #189, Stage 1) on a `TestBackend`: a simulation report and a
//! diagnostics report open on their own and inside a bundle, the subject selection reaches the
//! strip, the plot and the inspector together, the residual and its axis are chosen by name,
//! shrinkage is one bar per effect, and an artifact that does not parse is listed with the
//! reason.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn simulation() -> PathBuf {
    root().join("validation/simulation/reports/oral_simulation_replicates.json")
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

/// The inspector's full text, past what the screen's height shows.
fn inspector_text(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn run(app: &mut App, command: &str, argument: &str) -> String {
    app.run_command(command, argument)
        .unwrap_or_else(|e| panic!("{command} {argument}: {e}"))
}

#[test]
fn a_simulation_report_opens_with_its_replicates_and_subjects_linked_across_the_panels() {
    let (mut app, mut terminal) = harness(vec![simulation()]);
    assert!(matches!(app.selected_entry(), Some(Opened::Simulation(_))));
    assert_eq!(app.view, MainView::Simulation);
    assert_eq!(app.replicates().len(), 10);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("SIMULATED OBSERVATIONS"), "{shown}");
    assert!(shown.contains("SIMULATED RECORDS"), "{shown}");
    assert!(
        shown.contains("o observed") && shown.contains("^ censored"),
        "{shown}"
    );
    assert!(
        app.plot_spec()
            .unwrap()
            .notes
            .iter()
            .any(|n| n.contains("select a subject and a replicate")),
        "{shown}"
    );
    // A replicate and a subject: the prediction appears, the strip and the inspector follow.
    assert_eq!(run(&mut app, "replicate", "3"), "replicate 3");
    assert_eq!(run(&mut app, "subject", "subject-2"), "subject subject-2");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("(SUBJECT SUBJECT-2, REPLICATE 3)"),
        "{shown}"
    );
    assert!(shown.contains("- prediction ("), "{shown}");
    assert!(
        shown.contains("replicate shown 3") && shown.contains("selected       subject-2"),
        "{shown}"
    );
    assert!(
        app.plot_spec()
            .unwrap()
            .series
            .iter()
            .any(|s| s.name == "prediction"),
        "the prediction is drawn for one subject and replicate"
    );
    // The strip's Enter selects that row's subject everywhere.
    run(&mut app, "subject", "all");
    run(&mut app, "replicate", "all");
    app.focus = Focus::Events;
    for _ in 0..7 {
        app.handle(Action::Down);
    }
    app.handle(Action::Enter);
    assert_eq!(app.subject.as_deref(), Some("subject-2"));
    // `next`/`prev` cycle the replicates; a replicate the report does not hold is refused.
    run(&mut app, "replicate", "9");
    assert_eq!(run(&mut app, "replicate", "next"), "replicate 0");
    assert_eq!(run(&mut app, "replicate", "prev"), "replicate 9");
    let error = app.run_command("replicate", "42").unwrap_err();
    assert!(error.contains("not one of the 10 replicates"), "{error}");
    // Residuals are unavailable on a simulation report, by name.
    let error = app.run_command("residual", "cwres").unwrap_err();
    assert!(error.contains("no diagnostics"), "{error}");
}

#[test]
fn a_diagnostics_report_opens_from_a_bundle_and_on_its_own_with_residual_and_axis_by_name() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-explorer-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let standalone = dir.join("diagnostics.json");
    fs::copy(golden().join("diagnostics.json"), &standalone).unwrap();
    let (mut app, mut terminal) = harness(vec![golden(), standalone.clone()]);
    // The bundle: residuals ride beside the fit, and the default view keeps the observations.
    assert!(app.selected_entry().unwrap().diagnostics().is_some());
    assert_eq!(app.view, MainView::Observations);
    assert_eq!(
        run(&mut app, "residual", "iwres prediction"),
        "iwres vs prediction"
    );
    assert_eq!(app.view, MainView::Residuals);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("IWRES VS POPULATION PREDICTION"), "{shown}");
    // The inspector's diagnostics sections sit below the fit's, past the screen's height.
    let inspector = inspector_text(&app);
    assert!(inspector.contains("residual shown iwres"), "{inspector}");
    assert!(inspector.contains("ETA SHRINKAGE"), "{inspector}");
    // The strip stays the event table on a bundle that has its events.
    assert!(shown.contains("EVENTS"), "{shown}");
    let error = app.run_command("residual", "zres").unwrap_err();
    assert!(error.contains("not one of cwres, npde"), "{error}");
    let error = app.run_command("residual", "cwres sideways").unwrap_err();
    assert!(error.contains("not time or prediction"), "{error}");
    // Shrinkage: one bar per random effect, in percent.
    assert_eq!(run(&mut app, "plot", "shrinkage"), "plot: shrinkage");
    let spec = app.plot_spec().unwrap();
    assert_eq!(spec.series[0].points.len(), 3);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("ETA SHRINKAGE (SD, PERCENT)"), "{shown}");
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("epsilon SD shrinkage")),
        "{:?}",
        spec.notes
    );
    // The standalone report: the strip is the residual records, with the chosen residual.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    assert!(matches!(app.selected_entry(), Some(Opened::Diagnostics(_))));
    // The view comes along where the artifact supports it.
    assert_eq!(app.view, MainView::Shrinkage);
    app.run_command("plot", "residuals").unwrap();
    app.focus = Focus::Runs;
    assert_eq!(app.view, MainView::Residuals);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("RESIDUAL RECORDS"), "{shown}");
    let (header, _, rows) = mantra_tui::views::records::rows(&app);
    assert!(header.contains(&"iwres"), "{header:?}");
    assert_eq!(rows.len(), 64);
    // The residual and axis chosen on the bundle carry over to the standalone report.
    assert!(shown.contains("IWRES VS POPULATION PREDICTION"), "{shown}");
    assert_eq!(run(&mut app, "subject", "simple-03"), "subject simple-03");
    let shown = draw(&mut app, &mut terminal);
    let inspector = inspector_text(&app);
    assert!(inspector.contains("SUBJECT DIAGNOSTICS"), "{inspector}");
    assert!(inspector.contains("info. distance"), "{inspector}");
    assert!(shown.contains("subject simple-03 - row 1 of 8"), "{shown}");
    // A residual the report never produced is counted, not drawn.
    run(&mut app, "residual", "npde time");
    let spec = app.plot_spec().unwrap();
    assert_eq!(spec.point_count(), 0);
    assert!(
        spec.notes.iter().any(|n| n.contains("have no npde")),
        "{:?}",
        spec.notes
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_report_that_does_not_parse_and_a_partial_simulation_are_reported_explicitly() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-explorer-bad-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    // A simulation report with its records cut out: the schema names it, the parse fails.
    let truncated = dir.join("truncated.json");
    fs::write(
        &truncated,
        b"{\"schema_version\": \"mantra.simulation-report/v1alpha1\", \"model_id\": \"m\"}",
    )
    .unwrap();
    let partial = root().join("validation/error-handling/reports/simulation_partial_success.json");
    let (mut app, mut terminal) = harness(vec![truncated.clone(), partial]);
    let reason = match app.selected_entry() {
        Some(Opened::Invalid { reason, .. }) => reason.clone(),
        other => panic!("{other:?}"),
    };
    assert!(reason.starts_with("simulation report:"), "{reason}");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("x invalid"), "{shown}");
    assert!(
        shown.contains("simulation report: missing field"),
        "{shown}"
    );
    // The partial simulation: failures in the denominator, counted in the run list, the
    // inspector and the plot's notes.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    assert_eq!(app.selected_entry().unwrap().status_word(), "partial");
    assert!(app.selected_entry().unwrap().failures_count() > 0);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("! partial"), "{shown}");
    assert!(
        app.plot_spec()
            .unwrap()
            .notes
            .iter()
            .any(|n| n.contains("failed and are in the denominator")),
        "{shown}"
    );
    assert!(shown.contains("FAILURES (1)"), "{shown}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_fit_views_of_a_bundle_are_the_plot_builders_output() {
    let (mut app, mut terminal) = harness(vec![golden()]);
    run(&mut app, "plot", "fit");
    let spec = app.plot_spec().unwrap();
    assert_eq!(spec.series[0].name, "objective");
    assert_eq!(spec.series[1].name, "gradient norm");
    run(&mut app, "plot", "observations");
    let all = app.plot_spec().unwrap();
    assert!(all.notes.iter().any(|n| n.contains("select a subject")));
    run(&mut app, "subject", "simple-01");
    let one = app.plot_spec().unwrap();
    assert!(one.series.iter().any(|s| s.name == "individual prediction"));
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("- individual prediction ("), "{shown}");
}

/// Issue #323: a fit kept with its uncertainty unavailable shows the named error where its
/// uncertainty would be.
#[test]
fn a_fit_with_its_uncertainty_unavailable_names_the_error() {
    let mut fit: serde_json::Value =
        serde_json::from_slice(&fs::read(golden().join("estimates.json")).unwrap()).unwrap();
    fit["uncertainty"] = serde_json::Value::Null;
    fit["uncertainty_unavailable"] = "numerical failure: an indefinite metric".into();
    let path = std::env::temp_dir().join(format!(
        "mantra-tui-uncertainty-unavailable-{}.json",
        std::process::id()
    ));
    fs::write(&path, serde_json::to_vec_pretty(&fit).unwrap()).unwrap();
    let (app, _terminal) = harness(vec![path.clone()]);
    assert!(matches!(app.selected_entry(), Some(Opened::FitOutput(_))));
    let text = inspector_text(&app);
    let _ = fs::remove_file(&path);
    assert!(text.contains("unavailable"), "{text}");
    assert!(
        text.contains("numerical failure: an indefinite metric"),
        "{text}"
    );
}
