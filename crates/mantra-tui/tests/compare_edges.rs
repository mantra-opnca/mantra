//! The comparison workspace's less-travelled branches (issue #290): a candidate without an
//! uncertainty report and one with parameters the reference lacks, a failed subject in the
//! subject table, an audit in the inspector, intervals drawn as whiskers, `compare next|prev`,
//! `compare save` twice, every `decide` refusal, `mark clear`, a project with jobs and a project
//! with nothing in it.

use mantra_api::jobs::JobId;
use mantra_api::project::fixtures::{rewrite_bundle, BundleEdit, GOLDEN_BUNDLE};
use mantra_api::project::{
    self as project, ingest_bundle, Agent, Project, Recorder, Store, StoreDeclaration,
    PROJECT_SCHEMA,
};
use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, CompareView, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-edges-{label}-{}", std::process::id()));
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
        recorded_at: "2026-10-18T16:30:00Z".into(),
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
}

fn store_at(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-163000-0001".into(),
            name: "edges".into(),
            created_at: "2026-10-18T16:30:00Z".into(),
            layout_version: project::layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

#[test]
fn the_workspace_shows_missing_reports_extra_parameters_failed_subjects_audits_and_intervals() {
    let dir = scratch("branches");
    let project_dir = dir.join("project");
    let store = store_at(&project_dir);
    let golden = root().join(GOLDEN_BUNDLE);
    let quantiles = |estimates: &mut Value| {
        for summary in estimates["uncertainty"]["parameter_summaries"]
            .as_array_mut()
            .unwrap()
        {
            let estimate = summary["natural"]["estimate"].as_f64().unwrap();
            summary["natural"]["quantiles"] = json!([
                {"probability": 0.025, "value": estimate * 0.9},
                {"probability": 0.975, "value": estimate * 1.1},
            ]);
        }
        estimates["uncertainty"]["counts"]["successful"] = json!(50);
    };
    let reference_edits: Vec<BundleEdit<'_>> = vec![("estimates.json", &quantiles)];
    rewrite_bundle(
        &golden,
        &dir.join("ref"),
        "run-20261018163000",
        &reference_edits,
    )
    .unwrap();
    ingest_bundle(
        &store,
        &dir.join("ref"),
        &JobId::parse("import-20261018-163000-0001").unwrap(),
        &recorder(),
    )
    .unwrap();
    // B: a failed subject, an audit, quantiles.
    let failed_and_audited = |estimates: &mut Value| {
        let evaluation = &mut estimates["population_evaluation"];
        let subjects = evaluation["subjects"].as_array_mut().unwrap();
        subjects.retain(|s| s["subject"] != "simple-04");
        evaluation["evaluated_subjects"] = json!(7);
        evaluation["failed_subjects"] = json!(1);
        evaluation["status"] = json!("partial_success");
        evaluation["failures"] = json!([{"subject": "simple-04", "stage": "final_hessian",
            "error_kind": "non_positive_definite_hessian", "message": "indefinite"}]);
        estimates["conditional_hessian_audit"] = json!({
            "statistic": "smallest prior-whitened eigenvalue", "objective": "LaplaceContinuous",
            "block_kind": "subject", "flag_below": 0.3, "total_blocks": 8, "audited_blocks": 7,
            "blocks_without_evaluation": 1,
            "flagged": [{"block": "simple-05", "finding": "nearly_singular",
                "smallest_prior_whitened_eigenvalue": 0.2, "widest_direction": []}],
            "not_audited": [], "message": "1 of 8 blocks nearly singular"});
    };
    let b_edits: Vec<BundleEdit<'_>> = vec![
        ("estimates.json", &quantiles),
        ("estimates.json", &failed_and_audited),
    ];
    rewrite_bundle(&golden, &dir.join("b"), "run-20261018163001", &b_edits).unwrap();
    ingest_bundle(
        &store,
        &dir.join("b"),
        &JobId::parse("import-20261018-163000-0002").unwrap(),
        &recorder(),
    )
    .unwrap();
    // C: no uncertainty report and a parameter the reference lacks.
    let extra = |parameters: &mut Value| {
        let unit = parameters[0]["unit"].clone();
        parameters.as_array_mut().unwrap().push(json!({
            "id": "F", "value": 1.0, "unit": unit, "domain": "positive", "role": "structural"
        }));
    };
    let no_report_extra = |estimates: &mut Value| {
        estimates["uncertainty"] = Value::Null;
        extra(&mut estimates["model"]["parameters"]);
    };
    let extra_in_model = |model: &mut Value| {
        extra(&mut model["scientific_model"]["parameters"]);
    };
    let c_edits: Vec<BundleEdit<'_>> = vec![
        ("estimates.json", &no_report_extra),
        ("model/package.json", &extra_in_model),
    ];
    rewrite_bundle(&golden, &dir.join("c"), "run-20261018163002", &c_edits).unwrap();
    ingest_bundle(
        &store,
        &dir.join("c"),
        &JobId::parse("import-20261018-163000-0003").unwrap(),
        &recorder(),
    )
    .unwrap();

    let (mut app, mut terminal) = harness(vec![project_dir.clone()]);
    app.fixed_recorder = Some(recorder());
    assert_eq!(app.opened.len(), 3);
    // Refusals before anything is marked or compared.
    for (command, argument, expect) in [
        ("compare", "", "mark two project runs first"),
        ("compare", "next", "mark two project runs first"),
        ("compare", "save", "mark two project runs first"),
        ("decide", "A why", "no comparison is shown"),
    ] {
        let error = app.run_command(command, argument).unwrap_err();
        assert!(error.contains(expect), "{command} {argument}: {error}");
    }
    select(&mut app, "import-20261018-163000-0001");
    run(&mut app, "mark", "");
    let error = app.run_command("compare", "").unwrap_err();
    assert!(
        error.contains("one run is marked; mark a candidate too"),
        "{error}"
    );
    // The command's own count, past the palette's availability.
    app.marks.push((project_dir.clone(), "nobody".into()));
    app.marks.pop();
    // Mark, unmark, mark again, clear, mark all three.
    assert!(run(&mut app, "mark", "").starts_with("unmarked"));
    run(&mut app, "mark", "");
    run(&mut app, "mark", "clear");
    assert!(app.marks.is_empty());
    select(&mut app, "import-20261018-163000-0001");
    run(&mut app, "mark", "");
    select(&mut app, "import-20261018-163000-0002");
    run(&mut app, "mark", "");
    select(&mut app, "import-20261018-163000-0003");
    run(&mut app, "mark", "");
    let status = run(&mut app, "compare", "");
    assert!(status.contains("uncertainty unavailable"), "{status}");

    // B first: the failed subject and the audit.
    let text = inspector_text(&app);
    assert!(
        text.contains("no uncertainty report for import-20261018-163000-0003"),
        "{text}"
    );
    assert!(
        text.contains("B audit: 1 of 8 blocks nearly singular"),
        "{text}"
    );
    assert!(text.contains("simple-05: nearly singular"), "{text}");
    assert!(text.contains("1 retained of 8"), "{text}");
    run(&mut app, "compare", "subjects");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("B failed"), "{shown}");
    assert!(shown.contains("1 failed"), "{shown}");
    // The estimates with their intervals: the whiskers are drawn and the interval is named.
    run(&mut app, "compare", "estimates");
    draw(&mut app, &mut terminal);
    let spec = app.plot_spec().unwrap();
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("interval: draw quantiles 0.025 and 0.975 of 50 successful")),
        "{:?}",
        spec.notes
    );
    // Every compared candidate is drawn beside the reference: A and B with their declared
    // intervals, C with no report and so no whisker at all (no standard deviation is drawn
    // where an interval is declared elsewhere, and C declares neither).
    assert_eq!(
        spec.series.len(),
        3,
        "{:?}",
        spec.series.iter().map(|s| &s.name).collect::<Vec<_>>()
    );
    assert!(
        spec.series[0].name.starts_with("A import-")
            && spec.series[2].name.starts_with("C import-")
    );
    assert!(
        spec.series[..2].iter().all(|s| s.uncertainty.is_some()),
        "whiskers on A and B"
    );
    assert!(
        spec.series[2].uncertainty.is_none(),
        "no report, no whisker"
    );
    assert!(spec.series[1]
        .uncertainty
        .as_ref()
        .unwrap()
        .definition
        .starts_with("draw quantiles"));
    assert!(
        !spec.notes.iter().any(|n| n.contains("standard deviation")),
        "{:?}",
        spec.notes
    );
    // The cursor walks the points, the strip follows.
    app.focus = Focus::Plot;
    app.handle(Action::Right);
    app.handle(Action::Right);
    app.handle(Action::Right);
    assert!(app.cursor_point().is_some());
    // `l` turns the linear axis to a log one and the whiskers are then not drawn.
    run(&mut app, "log", "");
    draw(&mut app, &mut terminal);
    run(&mut app, "log", "");

    // C next: no report, and the extra parameter as a row of its own.
    let status = run(&mut app, "compare", "next");
    assert!(
        status.contains("candidate C: import-20261018-163000-0003 (2 of 2 compared)"),
        "{status}"
    );
    draw(&mut app, &mut terminal);
    let (_, _, rows) = mantra_tui::views::compare::rows(&app);
    assert_eq!(
        rows.len(),
        12,
        "the reference's 11 parameters and the candidate's F"
    );
    let text = inspector_text(&app);
    assert!(
        text.contains("C report       no uncertainty report"),
        "{text}"
    );
    assert!(text.contains("no uncertainty report for"), "{text}");
    run(&mut app, "compare", "spectrum");
    let shown = draw(&mut app, &mut terminal);
    // The ASCII theme's dash stands where the candidate has no eigenvalue.
    assert!(
        shown.contains("above        -   "),
        "the candidate has no spectrum: {shown}"
    );
    assert!(run(&mut app, "compare", "prev").contains("import-20261018-163000-0002"));
    assert!(run(&mut app, "compare", "previous").contains("import-20261018-163000-0003"));
    // Keys on the subject table: Enter on a row selects its subject; `v` cycles through.
    run(&mut app, "compare", "subjects");
    app.focus = Focus::Events;
    app.handle(Action::Down);
    app.handle(Action::Enter);
    // A search on the strip reads the comparison's own rows, and Enter on an estimate, which
    // names no subject, selects nothing.
    run(&mut app, "compare", "estimates");
    draw(&mut app, &mut terminal);
    app.focus = Focus::Events;
    app.handle(Action::Char('/'));
    for c in "ka".chars() {
        app.handle(Action::Char(c));
    }
    assert!(app.status.starts_with("`ka`: match "), "{}", app.status);
    app.handle(Action::Escape);
    let before = app.subject.clone();
    app.handle(Action::Enter);
    assert_eq!(app.status, "this row names no subject: nothing to select");
    assert_eq!(app.subject, before);
    run(&mut app, "compare", "subjects");
    app.focus = Focus::Events;
    // `v` from the last comparison view goes on to the run's own views (its model, then its
    // observations); the comparison stays and `compare` brings it back.
    app.handle(Action::Char('v'));
    assert_eq!(
        app.view,
        MainView::Model(mantra_tui::app::ModelView::Listing)
    );
    app.handle(Action::Char('v'));
    app.handle(Action::Char('v'));
    assert_eq!(app.view, MainView::Observations);
    assert!(app.comparison.is_some());
    run(&mut app, "compare", "estimates");

    // Save twice: the second is already recorded; decide every way.
    assert!(run(&mut app, "compare", "save").starts_with("recorded cmp:"));
    assert!(run(&mut app, "compare", "save named").contains("(already recorded) as `named`"));
    for (argument, expect) in [
        ("", "then the rationale"),
        ("A", "a rationale is needed"),
        ("bogus", "a rationale is needed"),
        ("E no fifth run", "no run is marked E"),
        ("e no fifth run", "no run is marked E"),
    ] {
        let error = app.run_command("decide", argument).unwrap_err();
        assert!(error.contains(expect), "decide {argument}: {error}");
    }
    let error = app.run_command("compare", "bogus").unwrap_err();
    assert!(
        error.contains("is not with, estimates, spectrum"),
        "{error}"
    );
    assert!(run(&mut app, "decide", "indeterminate not yet").contains("indeterminate"));
    // A letter is the mark, whichever candidate the table shows.
    assert!(run(&mut app, "decide", "C the one without a report")
        .contains("selected C import-20261018-163000-0003"));
    assert!(run(&mut app, "decide", "b the one with a failed subject")
        .contains("selected B import-20261018-163000-0002"));
    assert!(run(&mut app, "decide", "import-20261018-163000-0002 by id")
        .contains("selected B import-20261018-163000-0002"));
    assert_eq!(
        store
            .list_ids(project::layout::DECISIONS_DIR)
            .unwrap()
            .len(),
        4
    );
    assert!(store.verify().unwrap().valid);
    // The comparison cleared, the compare views are unavailable again.
    run(&mut app, "compare", "clear");
    assert!(app
        .view_available(MainView::Compare(CompareView::Estimates))
        .is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_project_with_jobs_opens_them_too_and_an_empty_one_says_so() {
    let dir = scratch("jobs");
    let project_dir = dir.join("project");
    let store = store_at(&project_dir);
    let (app, _) = harness(vec![project_dir.clone()]);
    assert_eq!(app.opened.len(), 1);
    assert!(
        matches!(&app.opened[0], Opened::Invalid { reason, .. } if reason.contains("no run record and no job"))
    );
    // A job under the project's jobs/ opens beside the runs.
    let job = project_dir.join("jobs/simulate-20261018-163000-0005");
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("request.json"),
        serde_json::to_vec_pretty(&json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": "simulate-20261018-163000-0005",
            "created_at": "2026-10-18T16:30:00Z",
            "argv": ["mantra", "simulate", "m.json", "e.json", "--output", "o.json"],
            "cwd": "/",
            "result": {"kind": "output", "path": job.join("o.json").display().to_string()},
            "submitted_by": {"frontend": "test", "pid": 1, "hostname": "here"}
        }))
        .unwrap(),
    )
    .unwrap();
    ingest_bundle(
        &store,
        &root().join(GOLDEN_BUNDLE),
        &JobId::parse("import-20261018-163000-0001").unwrap(),
        &recorder(),
    )
    .unwrap();
    let (app, _) = harness(vec![project_dir.clone()]);
    let kinds: Vec<&str> = app.opened.iter().map(|e| e.kind_word()).collect();
    assert_eq!(kinds, vec!["project run", "job"]);
    // The job cannot be marked; the run can.
    let mut app = app;
    select(&mut app, "simulate-20261018-163000-0005");
    let error = app.run_command("mark", "").unwrap_err();
    assert!(error.contains("not a project run"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}
