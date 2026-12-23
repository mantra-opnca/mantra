//! Interaction sequences on a `TestBackend`: the palette stays, focus cycles, every record
//! state has its word and glyph, an invalid bundle keeps its reason, a feed drives the monitor.

use mantra_tui::action::Action;
use mantra_tui::theme::Theme;
use mantra_tui::{screen_lines, App, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> Vec<String> {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer())
}

fn text(lines: &[String]) -> String {
    lines.join("\n")
}

fn harness(paths: Vec<PathBuf>, w: u16, h: u16) -> (App, Terminal<TestBackend>) {
    let app = App::open(paths, Theme::plain());
    let terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    (app, terminal)
}

#[test]
fn the_palette_stays_visible_while_focus_is_in_the_table_and_plot() {
    let (mut app, mut terminal) = harness(vec![golden()], 120, 40);
    for action in [Action::Char('p'), Action::Char('l')] {
        app.handle(action);
    }
    let shown = draw(&mut app, &mut terminal);
    assert!(shown[2].contains("> pl"), "{}", shown[2]);
    // A first Tab fills the highlighted command; the word complete, Tab then moves on.
    app.handle(Action::FocusNext);
    assert_eq!(app.focus, Focus::Palette);
    assert_eq!(app.palette.input, "plot ");
    for target in [Focus::Runs, Focus::Plot, Focus::Events, Focus::Details] {
        app.handle(Action::FocusNext);
        assert_eq!(app.focus, target);
        let shown = draw(&mut app, &mut terminal);
        assert!(
            shown[2].contains("> plot"),
            "palette text kept in {:?}: {}",
            target,
            shown[2]
        );
    }
}

#[test]
fn tab_cycles_focus_and_escape_returns_to_the_palette_without_clearing_it() {
    let (mut app, mut terminal) = harness(vec![golden()], 120, 40);
    app.handle(Action::Paste("subject".into()));
    assert_eq!(app.focus, Focus::Palette);
    let order: Vec<Focus> = (0..5)
        .map(|_| {
            app.handle(Action::FocusNext);
            app.focus
        })
        .collect();
    assert_eq!(
        order,
        [
            Focus::Runs,
            Focus::Plot,
            Focus::Events,
            Focus::Details,
            Focus::Palette
        ]
    );
    app.handle(Action::FocusPrev);
    assert_eq!(app.focus, Focus::Details);
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
    assert_eq!(app.palette.input, "subject");
    let shown = draw(&mut app, &mut terminal);
    assert!(shown[2].contains("> subject"));
    // In the palette, Escape clears the text; a second one leaves for the runs.
    app.handle(Action::Escape);
    assert_eq!(app.palette.input, "");
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Runs);
}

#[test]
fn a_narrow_terminal_collapses_to_one_column_without_panicking() {
    let (mut app, mut terminal) = harness(vec![golden()], 40, 12);
    let shown = draw(&mut app, &mut terminal);
    assert!(
        text(&shown).contains("RUNS"),
        "the focused column's panel shows"
    );
    assert!(!text(&shown).contains("DETAILS"));
    app.handle(Action::FocusNext);
    app.handle(Action::FocusNext);
    let shown = draw(&mut app, &mut terminal);
    assert!(
        text(&shown).contains("OBSERVATIONS") || text(&shown).contains("Observations"),
        "{}",
        text(&shown)
    );
    terminal.backend_mut().resize(200, 60);
    terminal.clear().unwrap();
    app.handle(Action::Resize(200, 60));
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(
        all.contains("RUNS") && all.contains("DETAILS") && all.contains("EVENTS"),
        "{all}"
    );
    terminal.backend_mut().resize(20, 6);
    terminal.clear().unwrap();
    app.handle(Action::Resize(20, 6));
    let _ = draw(&mut app, &mut terminal);
}

#[test]
fn the_event_table_shows_each_record_state_by_its_own_word_and_glyph() {
    let (mut app, mut terminal) = harness(vec![golden()], 140, 50);
    app.run_command("events", "").unwrap();
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("↑ dose"), "{all}");
    assert!(all.contains("○ observed"), "{all}");
    // Every state word the table can show is one of the declared ones, never a merged one.
    for line in &shown {
        if line.contains(" dose") || line.contains(" observed") {
            assert!(!line.contains("obs/dose"));
        }
    }
    // An ASCII theme keeps the words with ASCII glyphs.
    let mut ascii = App::open(
        vec![golden()],
        Theme {
            depth: mantra_tui::theme::ColorDepth::None,
            glyphs: false,
        },
    );
    ascii.run_command("events", "").unwrap();
    let shown = draw(&mut ascii, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("| dose"), "{all}");
    assert!(all.contains("o observed"), "{all}");
    assert!(!all.contains('↑'));
}

#[test]
fn every_status_colour_is_paired_with_a_word_under_no_color() {
    let (mut app, mut terminal) = harness(vec![golden()], 120, 40);
    let shown = draw(&mut app, &mut terminal);
    // The run's state is under its name, the glyph with its word.
    let run_row = shown
        .iter()
        .position(|l| l.contains("001"))
        .expect("a run row");
    let runs_line = &shown[run_row + 1];
    assert!(runs_line.contains("✓ completed"), "{runs_line}");
    // No colour at all in the plain theme, and the word is still there.
    let buffer = terminal.backend().buffer();
    let colored = buffer
        .content()
        .iter()
        .filter(|c| c.fg != ratatui::style::Color::Reset)
        .count();
    assert_eq!(colored, 0, "the plain theme paints no colour");
    assert!(text(&shown).contains("converged"), "{}", text(&shown));
}

#[test]
fn an_invalid_bundle_is_listed_with_its_verification_errors() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-tampered-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(&golden(), &dir);
    let estimates = dir.join("estimates.json");
    let mut bytes = std::fs::read(&estimates).unwrap();
    bytes.push(b' ');
    std::fs::write(&estimates, bytes).unwrap();
    let (mut app, mut terminal) = harness(vec![dir.clone(), golden()], 140, 50);
    assert_eq!(app.opened.len(), 2);
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("✕ invalid"), "{all}");
    assert!(
        all.contains("estimates.json"),
        "the error names the file: {all}"
    );
    // The valid one is still there, and the invalid one still opens its events.
    assert!(all.contains("✓ completed"), "{all}");
    assert!(app.opened[0].events().is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn an_unavailable_command_reports_why() {
    let (mut app, mut terminal) = harness(vec![], 120, 40);
    let error = app.run_command("subject", "next").unwrap_err();
    assert!(error.contains("nothing is opened"), "{error}");
    app.handle(Action::Paste("monitor".into()));
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("unavailable: nothing is opened"), "{all}");
    app.handle(Action::Enter);
    assert!(app.status.contains("nothing is opened"), "{}", app.status);
    let (mut app, _) = harness(vec![golden()], 120, 40);
    let error = app.run_command("monitor", "").unwrap_err();
    assert!(error.contains("not a progress stream"), "{error}");
    let error = app.run_command("plot", "spectrum").unwrap_err();
    assert!(
        error.contains("is not observations, timeline, fit"),
        "{error}"
    );
}

fn progress_line(sequence: u64, event: &str, extra: &str) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"{event}\",\"command\":\"fit\",\"status\":\"running\"{extra}}}\n",
        sequence * 100
    )
}

#[test]
fn a_progress_tail_updates_the_monitor_and_ends_in_the_run_outcome() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-progress-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("fit.progress.jsonl");
    let mut feed = progress_line(0, "run_started", ",\"started_unix_ms\":1000");
    feed += &progress_line(1, "phase_started", ",\"phase\":\"load\"");
    feed += &progress_line(2, "phase_completed", ",\"phase\":\"load\"");
    feed += &progress_line(3, "phase_started", ",\"phase\":\"fit\"");
    for i in 0..6u64 {
        let rejection = if i == 3 {
            ",\"rejection\":\"armijo_insufficient_decrease\""
        } else {
            ""
        };
        feed += &progress_line(
            4 + i,
            "fit_iteration",
            &format!(",\"completed\":{i},\"unit\":\"outer_iteration\",\"metrics\":{{\"objective\":{},\"gradient_norm\":{}}}{rejection}", 100.0 - i as f64 * 10.0, 1.0 / (i as f64 + 1.0)),
        );
    }
    std::fs::write(&path, &feed).unwrap();
    let (mut app, mut terminal) = harness(vec![path.clone()], 140, 50);
    assert_eq!(app.view, MainView::Monitor);
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("✓ LOAD"), "{all}");
    assert!(all.contains("● FIT"), "{all}");
    assert!(all.contains("EXECUTION STATE"), "{all}");
    assert!(all.contains("SCIENTIFIC STATE"), "{all}");
    assert!(all.contains("↻ running"), "{all}");
    assert!(all.contains("not yet"), "{all}");
    assert!(all.contains("step rejected"), "{all}");
    assert!(all.contains("no job attached"), "{all}");
    // The run ends: the tail picks the outcome up on a tick.
    let mut more = progress_line(10, "phase_completed", ",\"phase\":\"fit\"");
    more += &progress_line(11, "artifact_written", ",\"path\":\"/tmp/fit.json\"");
    more += "{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":12,\"elapsed_ms\":1200,\"level\":\"normal\",\"event\":\"run_partial\",\"command\":\"fit\",\"status\":\"partial\"}\n";
    std::fs::write(&path, format!("{feed}{more}")).unwrap();
    assert!(app.tick(), "the tail moved");
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("△ partial"), "{all}");
    assert!(all.contains("✓ FIT"), "{all}");
    assert!(all.contains("/tmp/fit.json"), "{all}");
    assert!(!app.tick(), "nothing new");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_monitor_separates_execution_state_from_scientific_state() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-states-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("progress.jsonl");
    let mut feed = progress_line(0, "run_started", "");
    feed += &progress_line(
        1,
        "fit_iteration",
        ",\"completed\":1,\"metrics\":{\"objective\":5.0,\"gradient_norm\":0.5}",
    );
    feed += "{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":2,\"elapsed_ms\":200,\"level\":\"normal\",\"event\":\"run_completed\",\"command\":\"fit\",\"status\":\"completed\"}\n";
    std::fs::write(&path, &feed).unwrap();
    let (mut app, mut terminal) = harness(vec![path], 140, 50);
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    // A completed execution is not a converged fit: the monitor says to read the result.
    assert!(all.contains("✓ completed"), "{all}");
    assert!(all.contains("see result"), "{all}");
    assert!(!all.contains("converged\n"), "{all}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn unicode_subject_ids_do_not_misalign_columns() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-unicode-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let events =
        std::fs::read_to_string(root().join("fixtures/one_compartment_oral.events.json")).unwrap();
    let events = events
        .replace("\"subject\": \"subject-1\"", "\"subject\": \"主体-1\"")
        .replace("\"subject\":\"subject-1\"", "\"subject\":\"主体-1\"");
    let model = root().join("fixtures/one_compartment_oral.model.json");
    let events_path = dir.join("events.json");
    std::fs::write(&events_path, events).unwrap();
    let (mut app, mut terminal) = harness(vec![model, events_path], 140, 50);
    assert!(
        app.opened[0].events().is_some(),
        "{:?}",
        app.opened[0].kind_word()
    );
    app.run_command("events", "").unwrap();
    let shown = draw(&mut app, &mut terminal);
    let events_start = shown
        .iter()
        .position(|l| l.contains(" EVENTS "))
        .expect("the events panel");
    let rows: Vec<&String> = shown[events_start..]
        .iter()
        .filter(|l| l.contains("↑ dose") || l.contains("○ observed"))
        .collect();
    assert!(!rows.is_empty());
    // The state column starts at the same screen column on every row, whatever the subject id.
    let column = |line: &str| {
        line.find("↑ dose")
            .or_else(|| line.find("○ observed"))
            .map(|i| line[..i].chars().count())
    };
    let columns: std::collections::BTreeSet<usize> =
        rows.iter().filter_map(|l| column(l)).collect();
    assert_eq!(
        columns.len(),
        1,
        "state column positions: {columns:?}\n{}",
        text(&shown)
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn paste_into_the_palette_is_one_action() {
    let (mut app, _) = harness(vec![golden()], 120, 40);
    app.handle(Action::Paste("subject simple-01\n".into()));
    assert_eq!(app.palette.input, "subject simple-01");
    app.handle(Action::Enter);
    assert_eq!(app.subject.as_deref(), Some("simple-01"));
    assert_eq!(app.palette.input, "", "a run command clears the palette");
    assert!(app.status.contains("subject simple-01"));
}

#[test]
fn the_fit_trace_and_observations_plots_render_with_a_cursor() {
    let (mut app, mut terminal) = harness(vec![golden()], 140, 50);
    app.run_command("plot", "fit").unwrap();
    assert_eq!(app.view, MainView::FitTrace);
    for _ in 0..3 {
        app.handle(Action::Right);
    }
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(all.contains("FIT TRACE"), "{all}");
    assert!(all.contains("objective (7)"), "{all}");
    assert!(
        all.contains("iteration 3"),
        "the cursor's record shows: {all}"
    );
    app.run_command("subject", "simple-01").unwrap();
    app.run_command("plot", "observations").unwrap();
    let shown = draw(&mut app, &mut terminal);
    let all = text(&shown);
    assert!(
        all.contains("LaplaceContinuous"),
        "the objective is named: {all}"
    );
    assert!(all.contains("individual prediction"), "{all}");
    app.run_command("plot", "timeline").unwrap();
    let shown = draw(&mut app, &mut terminal);
    assert!(text(&shown).contains("EVENT TIMELINE"), "{}", text(&shown));
    app.run_command("search", "nothing-matches").unwrap();
    assert!(app.visible_runs().is_empty());
    let _ = draw(&mut app, &mut terminal);
    app.run_command("help", "").unwrap();
    let shown = draw(&mut app, &mut terminal);
    assert!(
        text(&shown).contains("help · lines 1") && text(&shown).contains("Home End · Esc closes")
    );
}

#[test]
fn an_idle_tick_draws_nothing() {
    let (mut app, mut terminal) = harness(vec![golden()], 120, 40);
    let _ = draw(&mut app, &mut terminal);
    assert!(!app.dirty);
    for _ in 0..5 {
        app.handle(Action::Tick);
        assert!(!app.dirty, "a tick with no feed change must not redraw");
    }
    app.handle(Action::Down);
    assert!(app.dirty);
}
