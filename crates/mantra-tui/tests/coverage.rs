//! Every command, every key in every panel, every way a path opens, every record kind in the
//! event table and every event kind in the monitor, drawn on a `TestBackend`.

use mantra_api::data::{DoseAdministration, EventKind, EventRecord};
use mantra_api::types::SubjectId;
use mantra_tui::action::Action;
use mantra_tui::command::{Availability, Palette};
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::views::{blank_area, clip, fmt_num, short_hash};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::layout::Rect;
use ratatui::Terminal;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-cov-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn harness(paths: Vec<PathBuf>, theme: Theme) -> (App, Terminal<TestBackend>) {
    let app = App::open(paths, theme);
    let terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    (app, terminal)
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

fn line(sequence: u64, event: &str, status: &str, extra: &str) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"{event}\",\"command\":\"fit\",\"status\":\"{status}\"{extra}}}\n",
        sequence * 250
    )
}

/// A feed with every event kind, ending as `outcome`.
fn feed(outcome: &str) -> String {
    let mut text = line(0, "run_started", "running", ",\"started_unix_ms\":1000");
    text += &line(1, "phase_started", "running", ",\"phase\":\"load\"");
    text += &line(2, "phase_completed", "running", ",\"phase\":\"load\"");
    text += &line(3, "phase_started", "running", ",\"phase\":\"fit\"");
    text += &line(
        4,
        "progress",
        "running",
        ",\"completed\":3,\"total\":10,\"unit\":\"subject\"",
    );
    text += &line(
        5,
        "fit_iteration",
        "running",
        ",\"completed\":1,\"total\":30,\"unit\":\"outer_iteration\",\"metrics\":{\"objective\":10.5,\"gradient_norm\":0.5,\"step\":0.1}",
    );
    text += &line(
        6,
        "fit_iteration",
        "running",
        ",\"completed\":2,\"unit\":\"outer_iteration\",\"metrics\":{\"objective\":9.5},\"rejection\":\"trust_region_shrunk\"",
    );
    text += &line(
        7,
        "warning_summary",
        "running",
        ",\"counts\":{\"notice\":2},\"representatives\":[\"a notice\"]",
    );
    text += &line(
        8,
        "artifact_written",
        "running",
        ",\"path\":\"estimates.json\"",
    );
    text += &line(9, "phase_completed", "running", ",\"phase\":\"fit\"");
    text += "this line is not JSON\n";
    let status = match outcome {
        "run_completed" => "completed",
        "run_partial" => "partial",
        _ => "failed",
    };
    text += &line(10, outcome, status, ",\"message\":\"done\"");
    text
}

fn record(subject: &str, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: 1,
        endpoint: None,
        event,
    }
}

fn every_record_kind() -> Vec<EventRecord> {
    vec![
        record(
            "s1",
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: Some(50.0),
                duration: Some(2.0),
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        ),
        record("s1", 0.1, EventKind::BolusDose { amount: 10.0 }),
        record("s1", 0.2, EventKind::ExtravascularDose { amount: 20.0 }),
        record(
            "s1",
            1.0,
            EventKind::InfusionStart {
                rate: 5.0,
                administration: DoseAdministration::Iv,
            },
        ),
        record(
            "s1",
            2.0,
            EventKind::InfusionStop {
                rate: 5.0,
                administration: DoseAdministration::Iv,
            },
        ),
        record("s1", 3.0, EventKind::Observation { value: 7.5 }),
        record(
            "s1",
            4.0,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: Some(0.1),
                uloq: Some(90.0),
            },
        ),
        record(
            "s1",
            4.1,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: Some(0.1),
                uloq: None,
            },
        ),
        record(
            "s1",
            4.2,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: None,
                uloq: Some(90.0),
            },
        ),
        record(
            "s1",
            4.3,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: None,
                uloq: None,
            },
        ),
        record(
            "s2",
            5.0,
            EventKind::ExcludedObservation {
                value: Some(3.0),
                reason: "outlier".into(),
            },
        ),
        record("s2", 6.0, EventKind::MissingObservation),
        record(
            "s2",
            6.5,
            EventKind::AggregateObservation {
                value: None,
                direction: Default::default(),
                lloq: None,
                uloq: None,
                statistics: BTreeMap::new(),
            },
        ),
        record(
            "s2",
            7.0,
            EventKind::Reset {
                compartments: vec![],
                assignment: None,
                steady_state: None,
            },
        ),
        record(
            "s2",
            7.2,
            EventKind::Reset {
                compartments: vec![],
                assignment: None,
                steady_state: Some(
                    serde_json::from_value(serde_json::json!({"administration": "iv",
                        "amount": 100.0, "rate": 50.0, "interval": 12.0, "mode": "replace"}))
                    .unwrap(),
                ),
            },
        ),
        record(
            "s2",
            7.5,
            EventKind::Reset {
                compartments: vec!["central".into()],
                assignment: None,
                steady_state: None,
            },
        ),
        record(
            "s2",
            8.0,
            EventKind::SeriesEvent {
                series: "period".into(),
                value: None,
                missing: Some("m".into()),
            },
        ),
        record(
            "s2",
            8.0,
            EventKind::CovariateValue {
                covariate: "WT".into(),
                value: None,
                missing: None,
            },
        ),
    ]
}

/// The golden bundle, a model and events pair whose events are every record kind, a fit output,
/// a job directory with a finished feed, a bare feed, and an invalid path.
fn workspace(dir: &Path) -> Vec<PathBuf> {
    let job = dir.join("jobs/fit-20261018-110000-0001");
    fs::create_dir_all(&job).unwrap();
    fs::copy(
        root().join("validation/project/fixtures/jobs/request.json"),
        job.join("request.json"),
    )
    .unwrap();
    fs::copy(
        root().join("validation/project/fixtures/jobs/exit.json"),
        job.join("exit.json"),
    )
    .unwrap();
    fs::write(job.join("progress.jsonl"), feed("run_completed")).unwrap();
    fs::write(dir.join("partial.jsonl"), feed("run_partial")).unwrap();
    fs::write(dir.join("failed.jsonl"), feed("run_failed")).unwrap();
    vec![
        golden(),
        root().join("fixtures/one_compartment_oral.model.json"),
        root().join("fixtures/one_compartment_oral.events.json"),
        golden().join("estimates.json"),
        dir.join("jobs"),
        dir.join("partial.jsonl"),
        dir.join("failed.jsonl"),
        dir.join("absent.jsonl"),
    ]
}

fn with_every_record_kind(app: &mut App) {
    let index = app
        .opened
        .iter()
        .position(|o| matches!(o, Opened::ModelEvents(_)))
        .unwrap();
    if let Opened::ModelEvents(entry) = &mut app.opened[index] {
        entry.events.records = every_record_kind();
    }
    app.selected = index;
    app.handle(Action::FocusNext);
    app.handle(Action::FocusPrev);
}

#[test]
fn every_command_runs_or_refuses_by_name_on_each_kind_of_artifact() {
    let dir = scratch("commands");
    let (mut app, mut terminal) = harness(workspace(&dir), Theme::full());
    assert_eq!(
        app.opened.len(),
        7,
        "{:?}",
        app.opened.iter().map(|o| o.name()).collect::<Vec<_>>()
    );
    // On the golden bundle: every plot, subject navigation, log, search, details, runs, events.
    for (id, argument, ok, word) in [
        ("plot", "", true, "observations"),
        ("plot", "timeline", true, "timeline"),
        ("plot", "fit", true, "fit"),
        ("plot", "monitor", false, "no progress"),
        ("plot", "pie", false, "not observations"),
        ("subject", "", true, "subject"),
        ("subject", "next", true, "subject"),
        ("subject", "prev", true, "subject"),
        ("subject", "nobody", false, "not one of"),
        ("subject", "all", true, "all subjects"),
        ("log", "", true, "log y"),
        ("log", "", true, "linear"),
        ("details", "", true, "details"),
        ("runs", "", true, "runs"),
        ("events", "", true, "events"),
        ("monitor", "", false, "not a progress stream"),
        ("search", "fit", true, "runs match"),
        ("search", "", true, "runs match"),
        ("help", "", true, "help shown"),
        ("help", "", true, "help closed"),
        ("open", "", false, "a path is needed"),
        ("fly", "", false, "not a command"),
    ] {
        let result = app.run_command(id, argument);
        assert_eq!(result.is_ok(), ok, "{id} {argument}: {result:?}");
        let message = result.unwrap_or_else(|e| e);
        assert!(message.contains(word), "{id} {argument}: {message}");
        draw(&mut app, &mut terminal);
    }
    let subject = app.subjects()[0].clone();
    assert!(app
        .run_command("subject", &subject)
        .unwrap()
        .contains(&subject));
    assert!(app.run_command("plot", "events").is_ok());
    assert!(app.run_command("plot", "trace").is_ok());
    assert!(app.run_command("plot", "obs").is_ok());
    // The selected subject is not in a progress stream: the fallback is named.
    assert_eq!(
        app.run_command("open", &dir.join("partial.jsonl").display().to_string())
            .unwrap(),
        format!("opened 1 more; subject {subject} is not in partial.jsonl: every subject shown")
    );
    assert!(app.run_command("refresh", "").unwrap().contains("re-read"));
    assert_eq!(app.opened.len(), 8);

    // On the fit output (no events): subject and the timeline refuse, the trace draws.
    app.selected = 2;
    assert!(matches!(app.selected_entry(), Some(Opened::FitOutput(_))));
    assert!(app
        .run_command("plot", "timeline")
        .unwrap_err()
        .contains("no events"));
    assert!(app.run_command("plot", "fit").is_ok());
    assert!(app.run_command("plot", "").is_ok());
    assert!(
        app.run_command("subject", "next").is_ok(),
        "subjects come from the evaluation"
    );
    draw(&mut app, &mut terminal);
    // On the model and events pair: no fit, so the trace refuses.
    app.selected = 1;
    assert!(app
        .run_command("plot", "fit")
        .unwrap_err()
        .contains("no fit"));
    assert!(app.run_command("plot", "timeline").is_ok());
    draw(&mut app, &mut terminal);
    // On the job: the monitor shows, and `events` leaves it for the observations.
    app.selected = 3;
    assert!(app.run_command("monitor", "").is_ok());
    draw(&mut app, &mut terminal);
    assert!(
        app.run_command("events", "")
            .unwrap_err()
            .contains("no events"),
        "a job without its result has no events"
    );
    assert!(app.run_command("subject", "all").is_err());
    app.selected = 0;
    app.view = MainView::Monitor;
    assert!(app.run_command("events", "").is_ok());
    assert_eq!(
        app.view,
        MainView::Observations,
        "events leaves the monitor"
    );
    // On the invalid entry: nothing to plot, no subjects.
    app.selected = 6;
    assert!(matches!(app.selected_entry(), Some(Opened::Invalid { .. })));
    assert!(matches!(
        app.availability("plot"),
        Availability::Unavailable(_)
    ));
    assert!(matches!(
        app.availability("subject"),
        Availability::Unavailable(_)
    ));
    assert!(matches!(
        app.availability("monitor"),
        Availability::Unavailable(_)
    ));
    assert!(app
        .run_command("subject", "")
        .unwrap_err()
        .contains("no events"));
    draw(&mut app, &mut terminal);
    // Nothing opened at all.
    let empty = App::open(Vec::new(), Theme::plain());
    for id in [
        "plot", "subject", "monitor", "details", "runs", "refresh", "search",
    ] {
        assert!(
            matches!(empty.availability(id), Availability::Unavailable(_)),
            "{id}"
        );
    }
    assert!(empty.plot_spec().is_none());
    assert!(empty.subjects().is_empty());
    assert!(empty.filtered_records().is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn every_key_in_every_panel_does_its_work_and_the_help_overlay_closes() {
    let dir = scratch("keys");
    let (mut app, mut terminal) = harness(workspace(&dir), Theme::full());
    with_every_record_kind(&mut app);
    // The palette editor.
    app.handle(Action::FocusPalette);
    for action in [
        Action::Char('p'),
        Action::Char('l'),
        Action::Char('o'),
        Action::Left,
        Action::Right,
        Action::Home,
        Action::End,
        Action::Backspace,
        Action::Delete,
        Action::Paste("ot timeline".into()),
        Action::Down,
        Action::Up,
    ] {
        app.handle(action);
    }
    assert_eq!(app.palette.input, "plot timeline");
    app.handle(Action::Enter);
    assert_eq!(app.view, MainView::Timeline);
    assert_eq!(app.palette.input, "");
    app.handle(Action::FocusPalette);
    app.handle(Action::Paste("fly".into()));
    app.handle(Action::Enter);
    assert_eq!(app.palette.input, "fly", "nothing matched, so nothing ran");
    assert!(app
        .run_command("fly", "")
        .unwrap_err()
        .contains("not a command"));
    app.handle(Action::Escape);
    assert_eq!(app.palette.input, "", "escape clears text first");
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Runs, "then leaves the palette");
    app.handle(Action::PageUp);
    draw(&mut app, &mut terminal);

    // Runs.
    app.focus = Focus::Runs;
    let before = app.selected;
    for action in [
        Action::Down,
        Action::Char('j'),
        Action::Up,
        Action::Char('k'),
        Action::PageDown,
        Action::PageUp,
        Action::End,
        Action::Home,
    ] {
        app.handle(action);
    }
    assert_eq!(app.selected, 0);
    app.selected = before;
    app.handle(Action::Enter);
    assert_eq!(app.focus, Focus::Details);
    app.focus = Focus::Runs;
    app.handle(Action::Right);
    assert_eq!(app.focus, Focus::Details);
    app.focus = Focus::Runs;
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
    app.focus = Focus::Runs;
    for shortcut in ['n', 'p', 'l', 'l', 'r', 'z'] {
        app.handle(Action::Char(shortcut));
    }
    app.handle(Action::Char('/'));
    assert_eq!(app.focus, Focus::Palette);
    assert_eq!(app.palette.input, "search ");
    app.focus = Focus::Runs;
    app.handle(Action::Char(':'));
    assert_eq!(app.palette.input, "");
    draw(&mut app, &mut terminal);

    // The help overlay from a shortcut, closed by each of its keys.
    for closer in [
        Action::Escape,
        Action::Enter,
        Action::Char('?'),
        Action::Char('q'),
    ] {
        app.focus = Focus::Runs;
        app.handle(Action::Char('?'));
        assert!(app.help);
        draw(&mut app, &mut terminal);
        app.handle(Action::Down);
        assert!(app.help, "other keys do nothing under the overlay");
        app.handle(closer);
        assert!(!app.help);
    }

    // Events, on the synthetic records.
    app.selected = 1;
    app.subject = None;
    app.focus = Focus::Events;
    app.handle(Action::Down);
    app.handle(Action::Char('j'));
    app.handle(Action::Up);
    app.handle(Action::Char('k'));
    app.handle(Action::PageDown);
    app.handle(Action::PageUp);
    app.handle(Action::End);
    app.handle(Action::Home);
    assert_eq!(app.events_cursor, 0);
    app.handle(Action::Down);
    app.handle(Action::Enter);
    let chosen = app
        .subject
        .clone()
        .expect("enter on a record selects its subject");
    assert!(app.subjects().contains(&chosen), "{chosen}");
    app.handle(Action::Char('n'));
    assert!(app.subject.is_some());
    app.handle(Action::Escape);
    assert_eq!(app.subject, None, "Esc first returns to every subject");
    assert_eq!(app.focus, Focus::Events);
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette, "then leaves the panel");
    app.focus = Focus::Events;
    app.handle(Action::Char('z'));
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("EVENTS"), "{shown}");

    // Plot.
    app.focus = Focus::Plot;
    app.subject = None;
    for action in [
        Action::Char('o'),
        Action::Right,
        Action::Char(']'),
        Action::Left,
        Action::Char('['),
        Action::Char('h'),
        Action::End,
        Action::Home,
        Action::PageDown,
        Action::PageUp,
        Action::Char('t'),
        Action::Char('f'),
        Action::Char('l'),
        Action::Char('z'),
    ] {
        app.handle(action);
        draw(&mut app, &mut terminal);
    }
    assert!(app.log_y && app.status.contains("log"), "{}", app.status);
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);

    // Details.
    app.focus = Focus::Details;
    for action in [
        Action::Down,
        Action::Char('j'),
        Action::PageDown,
        Action::Up,
        Action::Char('k'),
        Action::PageUp,
        Action::Home,
        Action::Char('z'),
    ] {
        app.handle(action);
    }
    assert_eq!(app.details_scroll, 0);
    draw(&mut app, &mut terminal);
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
    app.handle(Action::Resize(50, 14));
    terminal.backend_mut().resize(50, 14);
    terminal.clear().unwrap();
    for focus in [Focus::Runs, Focus::Plot, Focus::Events, Focus::Details] {
        app.focus = focus;
        draw(&mut app, &mut terminal);
    }
    app.handle(Action::Quit);
    assert!(app.quit);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn every_record_kind_has_a_row_and_every_feed_kind_a_monitor_row_in_both_themes() {
    let dir = scratch("rows");
    for theme in [
        Theme::full(),
        Theme {
            depth: ColorDepth::Ansi16,
            glyphs: false,
        },
    ] {
        let (mut app, mut terminal) = harness(workspace(&dir), theme);
        with_every_record_kind(&mut app);
        app.view = MainView::Observations;
        app.focus = Focus::Events;
        let mut shown = draw(&mut app, &mut terminal);
        app.handle(Action::End);
        shown.push_str(&draw(&mut app, &mut terminal));
        app.handle(Action::Home);
        for word in [
            "dose",
            "observed",
            "censored",
            "excluded",
            "missing",
            "aggregate",
            "reset",
            "steady state: amount 100",
            "series",
            "covariate",
        ] {
            assert!(shown.contains(word), "{word} missing:\n{shown}");
        }
        app.run_command("plot", "timeline").unwrap();
        draw(&mut app, &mut terminal);
        // The monitor over the job, then the partial and failed feeds.
        for (index, word) in [(3, "completed"), (4, "partial"), (5, "failed")] {
            app.selected = index;
            app.run_command("monitor", "").unwrap();
            app.focus = Focus::Plot;
            let shown = draw(&mut app, &mut terminal);
            for text in [
                "PHASES",
                "FIT TRACE",
                "step accepted",
                "step rejected",
                "PROGRESS RECORDS",
                "rejected",
            ] {
                assert!(shown.contains(text), "{text} missing:\n{shown}");
            }
            app.focus = Focus::Details;
            let shown = draw(&mut app, &mut terminal);
            for text in ["EXECUTION STATE", "SCIENTIFIC STATE", "ARTIFACTS", word] {
                assert!(shown.contains(text), "{text} missing:\n{shown}");
            }
            app.handle(Action::Tick);
        }
        // A feed that grows is read on a tick.
        fs::write(
            dir.join("partial.jsonl"),
            feed("run_partial")
                + &line(11, "artifact_written", "partial", ",\"path\":\"more.json\""),
        )
        .unwrap();
        app.selected = 4;
        assert!(app.tick(), "the appended line moved the feed");
        assert!(!app.tick(), "nothing more");
        // The fit output and the invalid entry in the inspector.
        for index in [2, 6] {
            app.selected = index;
            app.view = MainView::FitTrace;
            app.focus = Focus::Details;
            draw(&mut app, &mut terminal);
            app.view = MainView::Observations;
            draw(&mut app, &mut terminal);
        }
        // The runs list under a filter that matches nothing, then everything.
        app.run_command("search", "zzz").unwrap();
        app.focus = Focus::Runs;
        draw(&mut app, &mut terminal);
        app.run_command("search", "").unwrap();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn paths_open_as_what_they_are_or_say_why_not() {
    let dir = scratch("open");
    let bundles = dir.join("bundles");
    copy_dir(&golden(), &bundles.join("one"));
    copy_dir(&golden(), &bundles.join("two"));
    fs::create_dir_all(bundles.join("neither")).unwrap();
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    fs::write(dir.join("not.json"), b"{nope").unwrap();
    fs::write(dir.join("plain.json"), b"{\"a\": 1}").unwrap();
    let broken_bundle = dir.join("broken");
    copy_dir(&golden(), &broken_bundle);
    fs::write(
        broken_bundle.join("estimates.json"),
        b"{\"iterations\": [], \"objective\": \"x\"}",
    )
    .unwrap();
    fs::write(broken_bundle.join("parameter-uncertainty.json"), b"{").unwrap();
    let manifest_only = dir.join("manifest-only");
    fs::create_dir_all(&manifest_only).unwrap();
    fs::write(
        manifest_only.join("manifest.json"),
        b"{\"schema_version\": \"mantra.run-bundle/v1alpha1\"}",
    )
    .unwrap();
    let paths = vec![
        bundles.clone(),
        empty.clone(),
        dir.join("not.json"),
        dir.join("plain.json"),
        root().join("fixtures/one_compartment_oral.model.json"),
        golden().join("manifest.json"),
        broken_bundle.clone(),
        manifest_only.clone(),
        root().join("fixtures/one_compartment_oral.events.json"),
        root().join("fixtures/one_compartment_oral.model.json"),
    ];
    let opened = mantra_tui::open::open_paths(&paths);
    let kinds: Vec<(String, &str, String)> = opened
        .iter()
        .map(|o| (o.name(), o.kind_word(), o.status_word()))
        .collect();
    assert_eq!(kinds[0].1, "bundle");
    assert_eq!(
        kinds[1].1, "bundle",
        "two bundles one level down: {kinds:?}"
    );
    assert!(matches!(&opened[2], Opened::Invalid { reason, .. } if reason.contains("no bundle")));
    assert!(matches!(&opened[3], Opened::Invalid { reason, .. } if reason.contains("parse")));
    assert!(
        matches!(&opened[4], Opened::Invalid { reason, .. } if reason.contains("not a fit result"))
    );
    assert!(
        matches!(&opened[5], Opened::Model(_)),
        "a model package opens on its own"
    );
    assert!(
        matches!(&opened[6], Opened::Bundle(_)),
        "a manifest path opens its bundle"
    );
    match &opened[7] {
        Opened::Bundle(b) => {
            assert!(!b.verification.valid);
            assert!(!b.problems.is_empty(), "{:?}", b.problems);
            assert_eq!(opened[7].status_word(), "invalid");
        }
        other => panic!("{other:?}"),
    }
    assert!(
        matches!(&opened[8], Opened::Invalid { .. }),
        "a manifest that is not one"
    );
    assert!(
        matches!(&opened[9], Opened::Invalid { .. }),
        "events then model is not a pair"
    );
    assert!(
        matches!(&opened[10], Opened::Model(_)),
        "the model after it opens on its own"
    );
    for entry in &opened {
        let _ = (
            entry.command(),
            entry.path(),
            entry.warnings_count(),
            entry.failures_count(),
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked = dir.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let opened = mantra_tui::open::open_paths(std::slice::from_ref(&locked));
        assert!(
            matches!(&opened[0], Opened::Invalid { reason, .. } if reason.contains("read directory"))
        );
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    }
    // A workspace of these draws every panel without panicking, in every main view.
    let (mut app, mut terminal) = harness(paths, Theme::plain());
    for index in 0..app.opened.len() {
        app.selected = index;
        for view in [
            MainView::Observations,
            MainView::Timeline,
            MainView::FitTrace,
            MainView::Monitor,
        ] {
            app.view = view;
            draw(&mut app, &mut terminal);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_theme_is_detected_from_the_environment_and_every_state_has_a_style() {
    let detect = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Theme::detect(&|key| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()))
    };
    assert_eq!(
        detect(&[("TERM", "xterm-256color"), ("LANG", "en_US.UTF-8")]).depth,
        ColorDepth::Full
    );
    assert_eq!(
        detect(&[("TERM", "xterm"), ("COLORTERM", "truecolor")]).depth,
        ColorDepth::Full
    );
    assert_eq!(detect(&[("TERM", "xterm")]).depth, ColorDepth::Ansi16);
    assert_eq!(detect(&[("TERM", "dumb")]).depth, ColorDepth::None);
    assert_eq!(
        detect(&[("TERM", "xterm-256color"), ("NO_COLOR", "1")]).depth,
        ColorDepth::None
    );
    assert_eq!(detect(&[]).depth, ColorDepth::None);
    assert!(!detect(&[("TERM", "xterm"), ("LC_ALL", "C")]).glyphs);
    assert!(detect(&[("TERM", "xterm"), ("LC_CTYPE", "C.utf8")]).glyphs);
    for theme in [
        Theme::full(),
        Theme::plain(),
        Theme {
            depth: ColorDepth::Ansi16,
            glyphs: false,
        },
    ] {
        for kind in [
            StateKind::Ok,
            StateKind::Warn,
            StateKind::Fail,
            StateKind::Running,
            StateKind::Neutral,
        ] {
            let span = theme.state_span(kind, "word");
            assert!(span.content.ends_with("word"));
            let _ = (
                theme.state(kind),
                theme.state_glyph(kind),
                theme.dim(),
                theme.accent(),
            );
        }
        assert_eq!(theme.glyph("✓", "+"), if theme.glyphs { "✓" } else { "+" });
    }
    for word in [
        "completed",
        "partial",
        "failed",
        "running",
        "opened",
        "invalid",
        "unknown",
        "cancelled",
    ] {
        let _ = mantra_tui::app::status_kind_of(word);
    }
    assert!(mantra_tui::app::command_spec("plot").is_some());
    assert!(mantra_tui::app::command_spec("fly").is_none());
    // The small formatting helpers.
    assert_eq!(fmt_num(0.0), "0");
    assert_eq!(fmt_num(f64::NAN), "n/a");
    assert_eq!(fmt_num(1e-5), "1.000e-5");
    assert_eq!(fmt_num(2e7), "2.000e7");
    assert_eq!(fmt_num(150.25), "150.2");
    assert_eq!(fmt_num(1.5), "1.5000");
    assert_eq!(short_hash("abcdef0123456789"), "abcdef012345");
    assert_eq!(clip("hello", 0), "");
    assert_eq!(clip("hello", 1), "…");
    assert_eq!(clip("hello", 3), "he…");
    assert_eq!(clip("hi", 5), "hi");
    assert!(blank_area(Rect::new(0, 0, 2, 2)));
    assert!(!blank_area(Rect::new(0, 0, 10, 10)));
}

#[test]
fn the_palette_ranks_resolves_and_remembers() {
    let mut palette = Palette::new();
    let all = |_: &str| Availability::Available;
    palette.refresh(&all);
    assert_eq!(
        palette.suggestions.len(),
        mantra_tui::command::COMMANDS.len()
    );
    palette.set("pl fit");
    palette.refresh(&all);
    assert_eq!(palette.resolve(), Some(("plot".into(), "fit".into())));
    palette.select_next();
    palette.select_prev();
    assert_eq!(palette.selected, 0);
    palette.set("plot x");
    palette.refresh(&all);
    assert_eq!(palette.resolve(), Some(("plot".into(), "x".into())));
    palette.set("zzz");
    palette.refresh(&all);
    assert!(palette.suggestions.is_empty());
    assert_eq!(palette.resolve(), None);
    palette.clear();
    assert_eq!(palette.resolve(), None);
    palette.set("héllo");
    palette.left();
    palette.backspace();
    palette.right();
    palette.delete();
    palette.delete();
    assert_eq!(palette.input, "hélo");
    palette.remember();
    palette.set("  ");
    palette.remember();
    assert_eq!(palette.history, vec!["hélo".to_string()]);
    let busy = |id: &str| {
        if id == "plot" {
            Availability::Unavailable("nothing".into())
        } else {
            Availability::Available
        }
    };
    palette.set("plot");
    palette.refresh(&busy);
    assert_eq!(
        palette.suggestions[0].spec.id, "plot",
        "an exact word stays first"
    );
    palette.set("p");
    palette.refresh(&busy);
    assert_ne!(
        palette.suggestions[0].spec.id, "plot",
        "an unavailable match ranks after available ones"
    );
}
