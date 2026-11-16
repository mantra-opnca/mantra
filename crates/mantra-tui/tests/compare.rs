//! The comparison workspace (issue #290, Stage 3) on a `TestBackend`: a project opens with its
//! runs read from the store; two marked runs compare into the checklist, the estimates side by
//! side, the spectrum with its null cutoff and the subjects' terms with the failed ones
//! retained; every compared candidate is drawn beside the reference and `b`/`B` move the table
//! and the inspector between them; an incompatible pair shows the box and no differences;
//! `compare save` and `decide` record what the CLI would, byte for byte.

use mantra_api::jobs::JobId;
use mantra_api::project::fixtures::{rewrite_bundle, BundleEdit, GOLDEN_BUNDLE, STORE_FIXTURE};
use mantra_api::project::{
    self as project, ingest_bundle, Agent, Project, Recorder, Store, StoreDeclaration,
    PROJECT_SCHEMA,
};
use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, CompareView, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tui-compare-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "mantra-ui".into(),
            user: None,
        },
        recorded_at: "2026-10-18T15:00:00Z".into(),
    }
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
    let terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    (app, terminal)
}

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

/// Selects the project run whose name is `attempt`.
fn select(app: &mut App, attempt: &str) {
    let index = app
        .opened
        .iter()
        .position(|e| e.name() == attempt)
        .unwrap_or_else(|| panic!("{attempt} is not opened"));
    app.focus = Focus::Runs;
    app.handle(Action::Home);
    for _ in 0..index {
        app.handle(Action::Down);
    }
    assert_eq!(app.selected, index);
}

#[test]
fn a_project_opens_its_runs_from_the_store_and_two_marked_runs_compare() {
    let store_dir = root().join(STORE_FIXTURE);
    let (mut app, mut terminal) = harness(vec![store_dir.clone()]);
    // Four run records, read from the store: the fits and the exploration, by attempt id.
    let names: Vec<String> = app.opened.iter().map(|e| e.name()).collect();
    assert_eq!(
        names,
        vec![
            "import-20261017-120000-0001",
            "import-20261017-120000-0002",
            "import-20261017-120000-0003",
            "import-20261017-120000-0004",
        ]
    );
    assert!(app
        .opened
        .iter()
        .all(|e| e.kind_word() == "project run" && e.project_run().is_some()));
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("project run"), "{shown}");
    // The run opens as the bundle it materializes to: its fit, events and uncertainty.
    assert!(app.opened[0].fit().is_some() && app.opened[0].events().is_some());
    assert!(inspector_text(&app).contains("attempt"));

    // Mark the reference and a candidate; the list shows the letters.
    select(&mut app, "import-20261017-120000-0001");
    assert!(run(&mut app, "mark", "").contains("as A, the reference"));
    select(&mut app, "import-20261017-120000-0002");
    assert!(run(&mut app, "mark", "").contains("as B"));
    select(&mut app, "import-20261017-120000-0003");
    assert!(run(&mut app, "mark", "").contains("as C"));
    select(&mut app, "import-20261017-120000-0004");
    assert!(run(&mut app, "mark", "").contains("as D"));
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("  A")
            && shown.contains("  B")
            && shown.contains("  C")
            && shown.contains("  D"),
        "{shown}"
    );
    assert_eq!(app.mark_letter(0), Some('A'));
    assert_eq!(app.mark_letter(1), Some('B'));
    assert_eq!(app.mark_letter(2), Some('C'));
    assert_eq!(app.mark_letter(3), Some('D'));
    // A run that is not a project run cannot be marked, by name.
    let error = app.run_command("compare", "estimates").unwrap_err();
    assert!(error.contains("no comparison is shown"), "{error}");

    // Compare: the checklist, the verdicts, the estimates side by side.
    let status = run(&mut app, "compare", "");
    assert!(
        status.contains("ranking commensurate") && status.contains("uncertainty commensurate"),
        "{status}"
    );
    assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    let text = inspector_text(&app);
    for expected in [
        "COMPARISON",
        "reference A    import-20261017-120000-0001",
        "candidate B    import-20261017-120000-0002 (1 of 2 compared; b/B cycle)",
        "runs           4 (A and 3 candidates): 3 compared, 0 failed, 1 indeterminate",
        "+ commensurate",
        "COMPATIBILITY",
        "+ data cut same",
        "+ effective observations same",
        "+ objective declaration same",
        "+ likelihood treatment same",
        "+ numerical mode same",
        "+ parameter charts same",
        "+ uncertainty definition same",
        "A: LaplaceContinuous",
        "indeterminate import-20261017-120000-0003: command `surface-exploration` is not a fit",
        "SELECTED RUNS",
        "not converged",
        "SUBJECTS",
        "8 subjects",
        "0 retained of 8",
        "QUALIFICATION",
        "A report       + qualified",
        "B report       ! not qualified: the fit did not converge (metric positive definite)",
        "null cutoff",
        "not recorded",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    assert!(!text.contains("INCOMPATIBLE"), "{text}");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("ESTIMATES SIDE BY SIDE") && shown.contains("CL") && shown.contains("B-A %")
            || shown.contains("B−A %"),
        "{shown}"
    );
    // No run took draws, so no interval is declared; the standard deviations the reports
    // state are the whiskers, named as that, for every run drawn.
    assert!(shown.contains("whiskers: ±1 standard deviation"), "{shown}");
    let spec = app.plot_spec().unwrap();
    assert_eq!(spec.series.len(), 3, "A, B and D");
    assert_eq!(spec.x.unit.as_deref(), Some("reference sd"));
    assert!(spec.series[0]
        .name
        .starts_with("A import-20261017-120000-0001"));
    assert!(spec.series[2]
        .name
        .starts_with("D import-20261017-120000-0004"));
    for series in &spec.series {
        let band = series
            .uncertainty
            .as_ref()
            .expect("a standard deviation on every run");
        assert_eq!(
            band.definition,
            "±1 standard deviation, full observed Laplace Hessian"
        );
        assert_eq!(band.lower.len(), series.points.len());
    }
    assert!(
        !spec.notes.iter().any(|n| n.contains("interval")),
        "{:?}",
        spec.notes
    );
    // `b` moves the table and the inspector to the next compared candidate, D; `B` back.
    app.handle(Action::Char('b'));
    assert!(
        app.status
            .contains("candidate D: import-20261017-120000-0004 (2 of 2 compared)"),
        "{}",
        app.status
    );
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("D estimate") && (shown.contains("D-A %") || shown.contains("D−A %")),
        "{shown}"
    );
    assert!(shown.contains("(2 of 2) b/B"), "{shown}");
    let text = inspector_text(&app);
    assert!(
        text.contains("candidate D    import-20261017-120000-0004 (2 of 2 compared; b/B cycle)")
            && text.contains("D report       + qualified")
            && text.contains("D import-20261017-120000-0004"),
        "{text}"
    );
    // The plot is the same three series whichever candidate the table shows.
    assert_eq!(app.plot_spec().unwrap().series.len(), 3);
    app.handle(Action::Char('B'));
    assert!(
        app.status
            .contains("candidate B: import-20261017-120000-0002 (1 of 2 compared)"),
        "{}",
        app.status
    );
    // The plot cursor walks the estimates and the row follows it.
    app.focus = Focus::Plot;
    app.handle(Action::Right);
    app.handle(Action::Right);
    assert_eq!(
        app.events_cursor,
        app.cursor_point()
            .map(|p| p.y.round() as usize)
            .unwrap_or(99)
    );
    let text = inspector_text(&app);
    assert!(text.contains("CURSOR"), "{text}");

    // The spectrum with its null cutoff; `l` turns the declared log axis off and on.
    run(&mut app, "compare", "spectrum");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("null cutoff") && shown.contains("FULL OBSERVED LAPLACE HESSIAN"),
        "{shown}"
    );
    assert!(shown.contains("1e"), "a log axis: {shown}");
    assert!(
        shown.contains("METRIC SPECTRA") && shown.contains("A cutoff"),
        "{shown}"
    );
    // Every run's spectrum and its cutoff: three runs, six series.
    assert_eq!(app.plot_spec().unwrap().series.len(), 6);

    // The subjects' terms: every subject a row, sorted by the difference.
    run(&mut app, "compare", "subjects");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("SUBJECT TERMS") && shown.contains("8 subjects: 8 compared, 0 failed"),
        "{shown}"
    );
    assert!(shown.contains("simple-0"), "{shown}");
    // `v` cycles the three comparison views and skips none of them.
    run(&mut app, "compare", "estimates");
    run(&mut app, "plot", "next");
    assert_eq!(app.view, MainView::Compare(CompareView::Spectrum));
    run(&mut app, "plot", "next");
    assert_eq!(app.view, MainView::Compare(CompareView::Subjects));
    // The comparison stays while the selection moves; `compare clear` drops it.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    assert!(matches!(app.view, MainView::Compare(_)));
    run(&mut app, "compare", "clear");
    assert!(app.comparison.is_none() && app.marks.is_empty());
    assert_eq!(app.view, MainView::Observations);
}

#[test]
fn an_incompatible_pair_shows_the_box_and_no_differences_and_the_records_are_the_clis() {
    let dir = scratch("incompatible");
    let project = dir.join("project");
    let store = Store::init(
        &project,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-150000-0001".into(),
            name: "compare-tui".into(),
            created_at: "2026-10-18T15:00:00Z".into(),
            layout_version: project::layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap();
    let golden = root().join(GOLDEN_BUNDLE);
    ingest_bundle(
        &store,
        &golden,
        &JobId::parse("import-20261018-150000-0001").unwrap(),
        &recorder(),
    )
    .unwrap();
    // The same fit declared as a three-node adaptive quadrature.
    let agq = |estimates: &mut Value| {
        estimates["population_evaluation"]["objective_name"] =
            json!("AdaptiveGaussHermiteContinuous");
        estimates["marginal_approximation"] = json!({
            "objective_name": "AdaptiveGaussHermiteContinuous",
            "nodes_per_dimension": 3,
            "random_effect_dimension": 3,
            "nodes_per_subject": 27,
            "max_quadrature_points_per_subject": 100000,
            "centering_rule": "conditional mode",
            "scale": "exact conditional Hessian",
            "chart": "eta",
            "likelihood_normalization": "normalized",
        });
    };
    let edits: Vec<BundleEdit<'_>> = vec![("estimates.json", &agq)];
    rewrite_bundle(&golden, &dir.join("agq"), "run-20261018150000", &edits).unwrap();
    ingest_bundle(
        &store,
        &dir.join("agq"),
        &JobId::parse("import-20261018-150000-0002").unwrap(),
        &recorder(),
    )
    .unwrap();

    let (mut app, mut terminal) = harness(vec![project.clone()]);
    app.fixed_recorder = Some(recorder());
    assert_eq!(app.opened.len(), 2);
    select(&mut app, "import-20261018-150000-0001");
    app.handle(Action::Char('m'));
    select(&mut app, "import-20261018-150000-0002");
    app.handle(Action::Char('m'));
    app.handle(Action::Char('C'));
    assert!(
        app.status.contains("ranking incompatible"),
        "{}",
        app.status
    );
    let text = inspector_text(&app);
    for expected in [
        "x incompatible",
        "x INCOMPATIBLE FOR DIRECT COMPARISON",
        "objective declaration differs for import-20261018-150000-0002",
        "x objective declaration differs",
        "A: LaplaceContinuous",
        "B: AdaptiveGaussHermiteContinuous (n = 3, grid factor lower_cholesky_of_inverse)",
        "no common ranking, so no per-subject differences",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    run(&mut app, "compare", "subjects");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("incompatible for direct comparison")
            && shown.contains("no per-subject differences"),
        "{shown}"
    );
    // The estimates table has no Δ column filled: the uncertainty is not commensurate... but
    // the objective declaration gates the ranking only; the estimates stay side by side.
    run(&mut app, "compare", "estimates");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("CL"), "{shown}");

    // Save and decide: the bytes are what the CLI's functions write under the same recorder.
    let status = run(&mut app, "compare", "save compared");
    assert!(status.starts_with("recorded cmp:"), "{status}");
    let state = app.comparison.as_ref().unwrap();
    let id = state.recorded.clone().unwrap();
    let expected = project::compare(
        &store,
        "import-20261018-150000-0001",
        &["import-20261018-150000-0002".into()],
        None,
        &recorder(),
    )
    .unwrap();
    assert_eq!(expected.comparison_id, id);
    assert_eq!(
        store.record_comparison(&expected).unwrap(),
        project::ManifestWrite::Identical
    );
    assert_eq!(store.resolve("compared").unwrap(), id);
    let status = run(
        &mut app,
        "decide",
        "A the Laplace fit; the quadrature declaration differs and enters no ranking",
    );
    assert!(
        status.contains("selected A import-20261018-150000-0001")
            && status.contains("decision recorded in the project"),
        "{status}"
    );
    let decision_id = app.comparison.as_ref().unwrap().decided.clone().unwrap();
    let decision = store.decision(&decision_id).unwrap();
    assert_eq!(decision.comparison, id);
    assert_eq!(decision.candidates.len(), 2);
    assert!(store.verify().unwrap().valid);
    assert!(inspector_text(&app).contains("decision"));
    // A refusal is the store's, by name.
    let error = app
        .run_command("decide", "fit-20261018-000000-0000 a stranger")
        .unwrap_err();
    assert!(error.contains("is not a candidate"), "{error}");
    let error = app.run_command("decide", "B").unwrap_err();
    assert!(error.contains("rationale"), "{error}");
    let error = app.run_command("decide", "C a third run").unwrap_err();
    assert!(error.contains("no run is marked C"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_project_that_does_not_open_is_listed_invalid_with_its_jobs() {
    let dir = scratch("broken");
    let project = dir.join("project");
    fs::create_dir_all(project.join("jobs")).unwrap();
    fs::write(project.join("project.json"), b"{}").unwrap();
    let (app, _) = harness(vec![project.clone()]);
    assert_eq!(app.opened.len(), 1);
    assert!(
        matches!(&app.opened[0], mantra_tui::Opened::Invalid { reason, .. } if reason.contains("project.json")),
        "{:?}",
        app.opened[0].name()
    );
    let error = app.availability("mark");
    assert!(matches!(
        error,
        mantra_tui::command::Availability::Unavailable(_)
    ));
    let _ = fs::remove_dir_all(&dir);
}
