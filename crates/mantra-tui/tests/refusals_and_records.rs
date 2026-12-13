//! What no other interaction test reaches: the record kinds added after the event table was first
//! covered (a covariate measurement with a value, a declared missing state or neither, an aggregate
//! record with a value and statistics, the runtime-only markers), a fit trace whose feed kept only
//! its last iterations, a phase a finished run never completed, the command an artifact names, the
//! focus words, and the commands that end the session or refuse with no comparison shown.

use mantra_api::data::{AnalysisProbeSide, EventKind, EventRecord, SummaryStatisticValue};
use mantra_api::jobs::ProgressTail;
use mantra_api::plot::SeriesRole;
use mantra_api::types::SubjectId;
use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::views::events::record_state;
use mantra_tui::views::monitor::trace_spec;
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-more-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn record(time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: 1,
        endpoint: None,
        event,
    }
}

fn measurement(value: Option<f64>, missing: Option<&str>) -> EventKind {
    EventKind::CovariateMeasurement {
        covariate: "WT".into(),
        value,
        missing: missing.map(str::to_string),
    }
}

#[test]
fn covariate_measurements_aggregates_and_runtime_markers_have_their_own_words() {
    let cases = [
        (
            measurement(Some(72.5), None),
            "measured",
            StateKind::Neutral,
        ),
        (
            measurement(None, Some("not_recorded")),
            "measurement missing",
            StateKind::Running,
        ),
        (
            EventKind::OccasionSwitch { group: 2 },
            "runtime",
            StateKind::Neutral,
        ),
        (
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::After,
            },
            "runtime",
            StateKind::Neutral,
        ),
    ];
    for (event, word, kind) in cases {
        let (shown, role, state) = record_state(&record(0.0, event.clone()));
        assert_eq!((shown, state), (word, kind), "{event:?}");
        let expected_role = if word == "runtime" {
            SeriesRole::Event
        } else {
            SeriesRole::CovariateMeasurement
        };
        assert_eq!(role, expected_role, "{event:?}");
    }

    let mut statistics = BTreeMap::new();
    statistics.insert("n".to_string(), SummaryStatisticValue::Number(12.0));
    statistics.insert(
        "sd".to_string(),
        SummaryStatisticValue::Missing {
            missing: "not_reported".into(),
        },
    );
    let records = vec![
        record(1.0, measurement(Some(72.5), None)),
        record(2.0, measurement(None, Some("absent"))),
        record(3.0, measurement(None, None)),
        record(
            4.0,
            EventKind::AggregateObservation {
                value: Some(4.25),
                direction: Default::default(),
                lloq: None,
                uloq: None,
                statistics,
            },
        ),
        record(5.0, EventKind::OccasionSwitch { group: 2 }),
        record(
            6.0,
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before,
            },
        ),
    ];
    let mut app = App::open(
        vec![
            root().join("fixtures/one_compartment_oral.model.json"),
            root().join("fixtures/one_compartment_oral.events.json"),
        ],
        plain(),
    );
    let index = app
        .opened
        .iter()
        .position(|o| matches!(o, Opened::ModelEvents(_)))
        .unwrap();
    if let Opened::ModelEvents(entry) = &mut app.opened[index] {
        entry.events.records = records;
    }
    app.selected = index;
    app.handle(Action::FocusNext);
    app.handle(Action::FocusPrev);
    app.view = MainView::Observations;
    app.focus = Focus::Events;
    let mut terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    let shown = draw(&mut app, &mut terminal);
    for text in [
        "WT 72.5000",
        "WT missing: absent",
        // The state word, clipped to its column.
        "measuremen",
        "4.2500 (2 statistic",
        "occasion group 2",
        "probe",
    ] {
        assert!(shown.contains(text), "{text} missing:\n{shown}");
    }
    assert_eq!(app.opened[index].command(), "open");
}

fn iteration(sequence: u64, objective: f64) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"fit_iteration\",\"command\":\"fit\",\"status\":\"running\",\"completed\":{sequence},\"total\":30,\"unit\":\"outer_iteration\",\"metrics\":{{\"objective\":{objective},\"gradient_norm\":0.5,\"step\":0.1}}}}\n",
        sequence * 100
    )
}

#[test]
fn a_trace_from_a_window_names_how_many_iterations_it_kept() {
    let mut tail = ProgressTail::new(3);
    let mut feed = String::new();
    for sequence in 1..=7 {
        feed += &iteration(sequence, 20.0 - sequence as f64);
    }
    tail.feed(feed.as_bytes());
    assert_eq!(tail.iterations_seen, 7);
    let spec = mantra_api::plot::flat(&trace_spec(&tail));
    assert_eq!(spec.notes, ["last 3 of 7 iterations kept"]);
    let objective = &spec.series[0];
    assert_eq!(objective.name, "objective");
    let xs: Vec<f64> = objective.points.iter().map(|p| p.x).collect();
    assert_eq!(xs, [5.0, 6.0, 7.0]);
    assert_eq!(objective.points[2].y, 13.0);

    // Within its window, a trace carries no note.
    let mut short = ProgressTail::new(10);
    short.feed(feed.as_bytes());
    assert!(trace_spec(&short).notes.is_empty());
}

#[test]
fn a_phase_a_finished_run_never_completed_is_marked_as_a_warning_in_the_stepper() {
    let dir = scratch("stepper");
    let line = |sequence: u64, event: &str, status: &str, extra: &str| {
        format!(
            "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"{event}\",\"command\":\"fit\",\"status\":\"{status}\"{extra}}}\n",
            sequence * 250
        )
    };
    let feed = line(0, "run_started", "running", ",\"started_unix_ms\":1000")
        + &line(1, "phase_started", "running", ",\"phase\":\"load\"")
        + &line(2, "phase_completed", "running", ",\"phase\":\"load\"")
        + &line(3, "phase_started", "running", ",\"phase\":\"estimate\"")
        + &line(4, "run_failed", "failed", ",\"message\":\"stopped\"");
    let path = dir.join("failed.jsonl");
    fs::write(&path, feed).unwrap();
    let mut app = App::open(vec![path], Theme::full());
    app.run_command("monitor", "").unwrap();
    let mut terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("LOAD"), "{shown}");
    assert!(shown.contains("ESTIMATE"), "{shown}");
    // The completed phase takes the ok glyph and the abandoned one the warning glyph; a finished
    // run shows no "next phase" placeholder.
    let warn = app.theme.state_glyph(StateKind::Warn);
    let ok = app.theme.state_glyph(StateKind::Ok);
    assert!(shown.contains(&format!("{warn} ESTIMATE")), "{shown}");
    assert!(shown.contains(&format!("{ok} LOAD")), "{shown}");
    assert!(!shown.contains(" …"), "{shown}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn simulation_and_diagnostics_reports_name_the_command_that_made_them() {
    let dir = scratch("commands");
    let diagnostics = dir.join("diagnostics.json");
    fs::copy(
        root().join("validation/run-bundle/golden_bundle/diagnostics.json"),
        &diagnostics,
    )
    .unwrap();
    let app = App::open(
        vec![
            root().join("validation/simulation/reports/oral_simulation_replicates.json"),
            diagnostics,
        ],
        plain(),
    );
    let commands: Vec<(bool, String)> = app
        .opened
        .iter()
        .map(|o| (matches!(o, Opened::Simulation(_)), o.command()))
        .collect();
    assert_eq!(
        commands,
        [(true, "simulate".into()), (false, "diagnostics".into())]
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn focus_words_quit_and_a_decision_with_no_comparison() {
    assert_eq!(
        [
            Focus::Palette,
            Focus::Runs,
            Focus::Plot,
            Focus::Events,
            Focus::Details
        ]
        .map(Focus::word),
        ["palette", "runs", "plot", "events", "details"]
    );
    let mut app = App::default();
    assert!(app.opened.is_empty());
    assert_eq!(
        app.run_command("decide", "A the reference fits better"),
        Err("decide: no comparison is shown; `compare` first".to_string())
    );
    assert!(!app.quit);
    assert_eq!(app.run_command("quit", ""), Ok("bye".to_string()));
    assert!(app.quit);
}
