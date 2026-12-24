//! `/` in each panel, and the refusals of a workspace whose files are damaged or missing: what a
//! search finds is read from the panel it searched, and what cannot be read is named with the
//! reader's reason and never dropped.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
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

fn simulation() -> PathBuf {
    root().join("validation/simulation/reports/oral_simulation_replicates.json")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-searching-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

fn open(paths: Vec<PathBuf>) -> App {
    let mut app = App::open(
        paths,
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    draw(&mut app);
    app
}

fn draw(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
    app.handle(Action::Resize(120, 40));
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn search(app: &mut App, text: &str) {
    app.handle(Action::Char('/'));
    for c in text.chars() {
        app.handle(Action::Char(c));
    }
}

#[test]
fn a_search_moves_the_strip_between_the_rows_that_match_and_wraps() {
    let mut app = open(vec![golden()]);
    app.focus = Focus::Events;
    app.handle(Action::Char('/'));
    assert_eq!(
        app.status,
        "search rows: type the text; Enter next, Up previous, Esc closes"
    );
    // The rows are the events of the bundle, so the matches are its dose records.
    let events: Value =
        serde_json::from_slice(&fs::read(golden().join("events.json")).unwrap()).unwrap();
    let doses = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["kind"] == "dose")
        .count();
    assert!(doses > 1);
    app.handle(Action::Paste("DO\u{7}SE".into()));
    assert_eq!(app.status, format!("`DOSE`: match 1 of {doses}"));
    let first = app.events_cursor;
    app.handle(Action::Enter);
    assert_eq!(app.status, format!("`DOSE`: match 2 of {doses}"));
    assert!(app.events_cursor > first);
    app.handle(Action::Up);
    assert_eq!(app.events_cursor, first);
    app.handle(Action::Up);
    assert_eq!(app.status, format!("`DOSE`: match {doses} of {doses}"));
    app.handle(Action::Down);
    assert_eq!(app.events_cursor, first);
    // An emptied query says nothing and moves nothing.
    app.handle(Action::KillLine);
    app.handle(Action::Enter);
    app.handle(Action::Backspace);
    assert_eq!(app.events_cursor, first);
    app.handle(Action::Char('~'));
    assert_eq!(app.status, "no match for `~` in rows");
    assert_eq!(app.status_kind, StateKind::Warn);
    app.handle(Action::Escape);
    assert!(app.search.is_none());
}

#[test]
fn a_search_reads_the_panel_that_has_the_focus() {
    let mut app = open(vec![golden(), simulation()]);
    app.focus = Focus::Details;
    search(&mut app, "zzz");
    assert_eq!(app.status, "no match for `zzz` in the details");
    app.handle(Action::KillWord);
    app.handle(Action::Char('o'));
    assert!(app.status.starts_with("`o`: match "), "{}", app.status);
    app.handle(Action::Escape);

    app.run_command("model", "").unwrap();
    app.focus = Focus::Plot;
    draw(&mut app);
    search(&mut app, "zzz");
    assert_eq!(app.status, "no match for `zzz` in this page");
    app.handle(Action::Escape);

    app.help = true;
    draw(&mut app);
    search(&mut app, "zzz");
    assert_eq!(app.status, "no match for `zzz` in the help");
    app.handle(Action::KillLine);
    app.handle(Action::Char('q'));
    assert!(app.status.starts_with("`q`: match "), "{}", app.status);
    app.handle(Action::Escape);
    app.help = false;

    // The strip of a simulation report is its records, one subject's where one is selected.
    app.selected = 1;
    app.view = MainView::Simulation;
    app.focus = Focus::Events;
    draw(&mut app);
    let report: Value = serde_json::from_slice(&fs::read(simulation()).unwrap()).unwrap();
    let id = report["records"][0]["subject"].as_str().unwrap();
    search(&mut app, id);
    assert!(
        app.status.starts_with(&format!("`{id}`: match ")),
        "{}",
        app.status
    );
    app.handle(Action::Escape);

    app.view = MainView::Monitor;
    app.handle(Action::Char('/'));
    assert!(app.search.is_none());
    assert!(
        app.status
            .starts_with("search: the progress records have no text search"),
        "{}",
        app.status
    );
}

#[test]
fn a_command_that_reads_or_submits_says_it_is_working_before_it_runs() {
    let mut app = open(vec![golden()]);
    app.focus = Focus::Runs;
    assert!(app.announce(&Action::Char('r')));
    assert_eq!(app.status, "working: refresh ...");
    assert_eq!(app.status_kind, StateKind::Running);
    assert!(app.announce(&Action::Char('C')));
    assert_eq!(app.status, "working: compare ...");
    assert!(!app.announce(&Action::Char('n')));
    app.focus = Focus::Palette;
    app.palette.set("open somewhere");
    assert!(!app.announce(&Action::Char('r')));
    assert!(app.announce(&Action::Enter));
    assert_eq!(app.status, "working: open somewhere ...");
    app.palette.set("help");
    assert!(!app.announce(&Action::Enter));
    app.help = true;
    app.palette.set("open somewhere");
    assert!(!app.announce(&Action::Enter));
}

#[test]
fn a_command_the_selected_artifact_cannot_answer_says_why() {
    let mut app = open(vec![golden()]);
    for (command, argument, expected) in [
        ("sync", "", "sync: "),
        ("retrieve", "", "retrieve: "),
        ("cancel", "", "cancel: "),
        ("curves", "trace", "curves: "),
        ("panel", "next", "panel: "),
        ("endpoint", "next", "endpoint: "),
        ("stage", "next", "stage: "),
        ("plotset", "", "plotset: "),
        ("figure", "", "figure: "),
        ("figure", "next", "figure"),
    ] {
        let reason = app.run_command(command, argument).unwrap_err();
        assert!(reason.starts_with(expected), "{command}: {reason}");
    }
    // A project that is not one is the store's refusal under the command's name.
    let dir = scratch("no-project");
    app.project = Some(dir.clone());
    for (command, argument) in [("plotset", "diagnostics"), ("figure", "fig-1")] {
        let reason = app.run_command(command, argument).unwrap_err();
        assert!(
            reason.starts_with(&format!("{command}: ")) && reason.contains("project"),
            "{reason}"
        );
    }
    // A path under a file, which no directory can be made at.
    fs::write(dir.join("file"), "").unwrap();
    let under_a_file = dir.join("file/figure.svg").display().to_string();
    let reason = app.run_command("export", &under_a_file).unwrap_err();
    assert!(reason.starts_with("export: "), "{reason}");
    let _ = fs::remove_dir_all(&dir);
}

/// Every file of a bundle damaged at once: each is named with its reader's reason, the bundle
/// is invalid, and nothing it held is shown.
#[test]
fn a_bundle_whose_files_do_not_parse_names_each_of_them() {
    let dir = scratch("damaged");
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(golden().join("manifest.json")).unwrap()).unwrap();
    let template = manifest["artifacts"][0].clone();
    for (kind, path) in [
        ("simulation_report", "simulation.json"),
        ("output_trace_report", "trace.json"),
        ("fit_pipeline_result", "pipeline.json"),
    ] {
        let mut artifact = template.clone();
        artifact["kind"] = json!(kind);
        artifact["path"] = json!(path);
        manifest["artifacts"].as_array_mut().unwrap().push(artifact);
    }
    let paths: Vec<String> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .chain([&manifest["model"], &manifest["events"]])
        .map(|artifact| artifact["path"].as_str().unwrap().to_string())
        .collect();
    let read = |path: &&String| {
        !path.contains("configuration")
            && !path.contains("subject-results")
            && !path.contains("uncertainty-request")
    };
    for (case, content) in [
        ("text", "{not json".to_string()),
        (
            "shape",
            format!(
                "{{\"schema_version\": \"{}\", \"records\": 3}}",
                mantra_api::engine::SIMULATION_REPORT_SCHEMA
            ),
        ),
    ] {
        let bundle = dir.join(case);
        for path in &paths {
            fs::create_dir_all(bundle.join(path).parent().unwrap()).unwrap();
            fs::write(bundle.join(path), &content).unwrap();
        }
        write(&bundle.join("manifest.json"), &manifest);
        let app = open(vec![bundle]);
        let Some(Opened::Bundle(entry)) = app.selected_entry() else {
            panic!("the manifest reads, so it opens as a bundle");
        };
        assert!(entry.model.is_none() && entry.events.is_none());
        assert_eq!(app.selected_entry().unwrap().status_word(), "invalid");
        if case == "text" {
            assert!(entry.fit.is_none());
            for path in paths.iter().filter(read) {
                assert!(
                    entry
                        .problems
                        .iter()
                        .any(|problem| problem.contains(path.as_str())),
                    "{path}: {:?}",
                    entry.problems
                );
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_figure_or_report_that_does_not_read_is_listed_with_the_readers_reason() {
    let dir = scratch("documents");
    let figure = dir.join("figure.json");
    write(&figure, &json!({"schema_version": "mantra.plot-spec/v9"}));
    let report = dir.join("report.json");
    write(
        &report,
        &json!({"schema_version": "mantra.vpc-summary/v1alpha1", "strata": 1}),
    );
    let fit = dir.join("fit.json");
    write(&fit, &json!({"iterations": "none", "objective": []}));
    let app = open(vec![figure, report, fit]);
    let reasons: Vec<&str> = app
        .opened
        .iter()
        .map(|entry| match entry {
            Opened::Invalid { reason, .. } => reason.as_str(),
            other => panic!("{} opened as {}", other.name(), other.kind_word()),
        })
        .collect();
    assert!(reasons[0].starts_with("figure: "), "{}", reasons[0]);
    assert!(!reasons[1].is_empty());
    assert!(reasons[2].starts_with("fit result: "), "{}", reasons[2]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_page_of_rows_is_moved_in_every_panel() {
    let mut app = open(vec![golden()]);
    for focus in [Focus::Events, Focus::Plot, Focus::Details, Focus::Palette] {
        app.focus = focus;
        app.handle(Action::PageDown);
        app.handle(Action::PageUp);
        draw(&mut app);
    }
    app.focus = Focus::Events;
    app.handle(Action::Home);
    assert_eq!(app.events_cursor, 0);
    app.handle(Action::PageDown);
    let page = app.events_cursor;
    assert!(page > 1, "a page is more than a row: {page}");
    app.handle(Action::PageUp);
    assert_eq!(app.events_cursor, 0);
}
