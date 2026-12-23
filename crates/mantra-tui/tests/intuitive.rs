//! The workspace does what a user expects of it: the palette fills before it runs, the cursor's
//! point is highlighted and the strip follows it, Esc leaves a subject, the view keys work from
//! every panel, the timeline is lanes, the help overlay never breaks an entry, the observations
//! carry the population prediction, and the time window clips and counts.

use mantra_api::data::{CensoringDirection, EventKind, EventRecord};
use mantra_api::plot::SeriesRole;
use mantra_tui::action::Action;
use mantra_tui::theme::Theme;
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::style::{Color, Modifier};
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

fn harness(paths: Vec<PathBuf>, theme: Theme) -> (App, Terminal<TestBackend>) {
    let app = App::open(paths, theme);
    let terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    (app, terminal)
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.handle(Action::Char(c));
    }
}

#[test]
fn the_palette_fills_the_highlighted_command_before_it_runs() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    // Tab completes the one match and leaves the focus in the palette.
    type_text(&mut app, "sub");
    app.handle(Action::FocusNext);
    assert_eq!(app.palette.input, "subject ");
    assert_eq!(app.focus, Focus::Palette);
    // Enter on a filled command that takes an argument runs it with its default.
    app.handle(Action::Enter);
    assert_eq!(app.subject.as_deref(), Some("simple-01"));
    assert_eq!(app.palette.input, "");
    // Enter on a highlighted command that takes an argument fills and waits.
    type_text(&mut app, "op");
    app.handle(Action::Enter);
    assert_eq!(app.palette.input, "open ");
    assert!(app.status.contains("open: type its PATH"), "{}", app.status);
    app.handle(Action::Escape);
    // A typed argument runs at once.
    type_text(&mut app, "pl fit");
    app.handle(Action::Enter);
    assert_eq!(app.view, MainView::FitTrace);
    assert_eq!(app.palette.input, "");
    // A command without an argument runs as soon as it is filled.
    app.handle(Action::FocusPalette);
    type_text(&mut app, "ref");
    app.handle(Action::Enter);
    assert!(app.status.starts_with("re-read"), "{}", app.status);
    assert_eq!(app.palette.input, "");
    // Nothing typed: a row number fills that row's command.
    app.handle(Action::FocusPalette);
    let shown = draw(&mut app, &mut terminal);
    let third = shown[5].clone();
    assert!(third.contains(" 3 "), "{third}");
    let id = third.split_whitespace().nth(2).unwrap().to_string();
    app.handle(Action::Char('3'));
    assert!(
        app.palette.input.trim_end() == id,
        "row 3 ({id}) fills: {}",
        app.palette.input
    );
    assert_eq!(app.focus, Focus::Palette);
    // A digit after a command word is its argument.
    app.palette.set("replicate ");
    app.handle(Action::Char('2'));
    assert_eq!(app.palette.input, "replicate 2");
    app.palette.clear();
    // Nothing typed, Enter fills the highlighted row and never runs it unseen: the second row
    // is refresh, which takes no argument, and the status says Enter runs it.
    app.refresh_palette();
    assert_eq!(app.palette.suggestions[0].spec.id, "open", "registry order");
    app.handle(Action::Down);
    app.handle(Action::Enter);
    assert_eq!(app.palette.input, "refresh");
    assert!(
        app.status.contains("refresh: Enter runs it"),
        "{}",
        app.status
    );
    app.handle(Action::Enter);
    assert!(app.status.starts_with("re-read"), "{}", app.status);
    app.palette.clear();
    // A row beyond the list says so (the list is shown: Ctrl+P).
    app.palette.clear();
    app.handle(Action::FocusPalette);
    app.handle(Action::Char('9'));
    assert!(app.status.contains("no suggestion 9"), "{}", app.status);
    // The ghost text shows what Enter fills in.
    app.palette.clear();
    type_text(&mut app, "pl");
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown[2].contains("> plot observations|timeline"),
        "{}",
        shown[2]
    );
    // A word that matches nothing still runs nothing.
    app.palette.clear();
    type_text(&mut app, "fly");
    app.handle(Action::Enter);
    assert_eq!(app.palette.input, "fly");
}

fn with_censored_record(app: &mut App) -> String {
    let Some(Opened::Bundle(bundle)) = app.opened.get_mut(0) else {
        panic!("the golden bundle");
    };
    let events = bundle.events.as_mut().unwrap();
    let subject = events.records[0].subject.clone();
    events.records.push(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: subject.clone(),
        time: 30.0,
        order: None,
        source_row: 9_001,
        endpoint: None,
        event: EventKind::CensoredObservation {
            direction: CensoringDirection::Left,
            lloq: Some(0.05),
            uloq: None,
        },
    });
    subject.0
}

#[test]
fn the_cursor_reaches_every_marker_highlights_its_point_and_moves_the_strip() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::full());
    let subject = with_censored_record(&mut app);
    app.run_command("subject", &subject).unwrap();
    app.focus = Focus::Plot;
    app.handle(Action::End);
    let point = app.cursor_point().unwrap();
    assert_eq!(point.role, SeriesRole::Censored, "{point:?}");
    assert_eq!(point.source_row, Some(9_001));
    assert_eq!(point.subject.as_deref(), Some(subject.as_str()));
    // The strip's row followed the cursor to the censored record.
    let rows: Vec<u64> = app
        .filtered_records()
        .iter()
        .map(|r| r.source_row as u64)
        .collect();
    assert_eq!(rows[app.events_cursor], 9_001);
    // And the strip's row moves the cursor back.
    app.focus = Focus::Events;
    app.handle(Action::Home);
    app.handle(Action::Down);
    let point = app.cursor_point().unwrap();
    assert_eq!(
        point.source_row,
        Some(rows[1]),
        "the plot cursor follows the row"
    );
    // The highlighted point is drawn in the accent, bold, where the dim line crosses it.
    app.focus = Focus::Plot;
    app.handle(Action::Home);
    let shown = draw(&mut app, &mut terminal);
    let accent = Theme::full().accent();
    let buffer = terminal.backend().buffer();
    let strip_top = shown.iter().position(|l| l.contains("┌ EVENTS")).unwrap();
    let width = buffer.area.width as usize;
    let highlighted = buffer
        .content()
        .iter()
        .enumerate()
        .filter(|(i, cell)| {
            i / width < strip_top
                && cell.symbol() == "○"
                && cell.fg == accent.fg.unwrap_or(Color::Reset)
                && cell.modifier.contains(Modifier::BOLD)
        })
        .count();
    assert_eq!(
        highlighted,
        1,
        "one highlighted marker:\n{}",
        shown.join("\n")
    );
    assert!(
        shown.iter().any(|l| l.contains("ipred")),
        "the inspector names ipred"
    );
    assert!(shown.iter().any(|l| l.contains("pred")), "and pred");
}

#[test]
fn escape_leaves_the_subject_and_the_view_keys_work_from_every_panel() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    app.focus = Focus::Runs;
    app.handle(Action::Char('n'));
    assert!(app.subject.is_some());
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.iter().any(|l| l.contains("Esc all")),
        "the way back is shown:\n{}",
        shown.join("\n")
    );
    app.handle(Action::Escape);
    assert_eq!(app.subject, None);
    assert_eq!(app.focus, Focus::Runs);
    assert_eq!(app.status, "all subjects");
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
    for (focus, key, view) in [
        (Focus::Runs, 't', MainView::Timeline),
        (Focus::Details, 'f', MainView::FitTrace),
        (Focus::Events, 'o', MainView::Observations),
        (Focus::Runs, 'e', MainView::Residuals),
    ] {
        app.focus = focus;
        app.handle(Action::Char(key));
        assert_eq!(app.view, view, "{key} from {focus:?}");
    }
    // `v` cycles the views the bundle supports and skips the rest.
    app.run_command("plot", "observations").unwrap();
    let mut seen = vec![app.view];
    for _ in 0..11 {
        app.focus = Focus::Runs;
        app.handle(Action::Char('v'));
        seen.push(app.view);
    }
    assert_eq!(
        seen,
        [
            MainView::Observations,
            MainView::Timeline,
            MainView::FitTrace,
            MainView::Residuals,
            MainView::Diagnostic(mantra_tui::app::DiagnosticView::GoodnessOfFit),
            MainView::Diagnostic(mantra_tui::app::DiagnosticView::ResidualHistogram),
            MainView::Diagnostic(mantra_tui::app::DiagnosticView::ResidualQq),
            MainView::Shrinkage,
            MainView::Diagnostic(mantra_tui::app::DiagnosticView::EffectDistribution),
            MainView::Diagnostic(mantra_tui::app::DiagnosticView::EffectQq),
            MainView::Model(mantra_tui::app::ModelView::Listing),
            MainView::Model(mantra_tui::app::ModelView::Map),
        ]
    );
    app.focus = Focus::Runs;
    app.handle(Action::Char('v'));
    app.handle(Action::Char('v'));
    assert_eq!(app.view, MainView::Timeline, "and round to the plots again");
    app.handle(Action::Char('V'));
    assert_eq!(app.view, MainView::Observations);
    assert!(app
        .run_command("plot", "sideways")
        .unwrap_err()
        .contains("next or prev"));
}

#[test]
fn the_timeline_is_one_lane_per_record_state() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    app.run_command("subject", "simple-01").unwrap();
    app.run_command("plot", "timeline").unwrap();
    let shown = draw(&mut app, &mut terminal);
    let dose_rows: Vec<usize> = shown
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("│↑ dose") || l.contains("│dose "))
        .map(|(i, _)| i)
        .collect();
    let observed_rows: Vec<usize> = shown
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("│observed "))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        dose_rows.len(),
        2,
        "legend and lane label:\n{}",
        shown.join("\n")
    );
    assert_eq!(observed_rows.len(), 1, "{}", shown.join("\n"));
    // The dose glyph sits on its own lane row, the observations on theirs.
    let dose_lane = shown[dose_rows[1]].clone();
    assert!(dose_lane.contains('↑'), "{dose_lane}");
    assert!(!dose_lane.contains('○'), "{dose_lane}");
    let marks: Vec<&String> = shown.iter().filter(|l| l.contains("○○")).collect();
    assert_eq!(marks.len(), 1, "{}", shown.join("\n"));
    // The lane's word is beside its marks, on their row or the one next to it.
    let marks_row = shown.iter().position(|l| l.contains("○○")).unwrap();
    assert!(
        observed_rows[0].abs_diff(marks_row) <= 1,
        "{}",
        shown.join("\n")
    );
    assert!(shown
        .iter()
        .any(|l| l.contains("one lane per record state")));
}

#[test]
fn the_help_overlay_keeps_every_entry_on_one_line_and_scrolls() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    app.focus = Focus::Runs;
    app.handle(Action::Char('?'));
    let shown = draw(&mut app, &mut terminal);
    let all = shown.join("\n");
    assert!(
        all.contains("help · lines 1") && all.contains("Home End · Esc closes"),
        "{all}"
    );
    for entry in [
        "Tab / Shift+Tab   next / previous panel",
        "n / p             next / previous subject",
        "+ / -             zoom the time window",
    ] {
        assert!(all.contains(entry), "one line: {entry}\n{all}");
    }
    // No line of the overlay starts mid-entry: every row inside the popup begins at a key or
    // is blank.
    let inside: Vec<&String> = shown
        .iter()
        .filter(|l| l.contains("│Tab") || l.contains("│n / p"))
        .collect();
    assert!(!inside.is_empty());
    app.handle(Action::Down);
    assert!(app.help);
    assert_eq!(app.help_scroll, 1);
    app.handle(Action::PageDown);
    let scrolled = draw(&mut app, &mut terminal).join("\n");
    assert!(
        !scrolled.contains("Tab / Shift+Tab"),
        "scrolled past the top:\n{scrolled}"
    );
    assert!(scrolled.contains("Commands") || scrolled.contains("open      PATH"));
    app.handle(Action::Home);
    assert_eq!(app.help_scroll, 0);
    app.handle(Action::Escape);
    assert!(!app.help);
}

#[test]
fn the_observations_carry_the_population_prediction_from_the_diagnostics_report() {
    // The bundle: both predictions, from the fit's and the diagnostics report's own numbers.
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    app.run_command("subject", "simple-01").unwrap();
    let spec = app.plot_spec().unwrap();
    let population = spec
        .series
        .iter()
        .find(|s| s.role == SeriesRole::PopulationPredicted)
        .expect("population prediction series");
    assert_eq!(population.points.len(), 8);
    let shown = draw(&mut app, &mut terminal).join("\n");
    assert!(shown.contains("population prediction (8)"), "{shown}");
    // A fit output that carries its own diagnostics has the same series from them.
    let (mut app, _) = harness(vec![golden().join("estimates.json")], Theme::plain());
    app.run_command("plot", "observations").unwrap();
    app.run_command("subject", "simple-01").unwrap();
    assert!(app
        .plot_spec()
        .unwrap()
        .series
        .iter()
        .any(|s| s.role == SeriesRole::PopulationPredicted));
    // A fit output with no diagnostics has none, and says so.
    let mut bare: serde_json::Value =
        serde_json::from_slice(&std::fs::read(golden().join("estimates.json")).unwrap()).unwrap();
    bare.as_object_mut().unwrap().remove("diagnostics");
    let path = std::env::temp_dir().join(format!(
        "mantra-tui-intuitive-bare-{}.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_vec(&bare).unwrap()).unwrap();
    let (mut app, _) = harness(vec![path.clone()], Theme::plain());
    let _ = std::fs::remove_file(&path);
    app.run_command("plot", "observations").unwrap();
    app.run_command("subject", "simple-01").unwrap();
    let spec = app.plot_spec().unwrap();
    assert!(spec
        .series
        .iter()
        .all(|s| s.role != SeriesRole::PopulationPredicted));
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("no population prediction")),
        "{:?}",
        spec.notes
    );
    // A diagnostics report alone has an observations view with both predictions.
    let (mut app, mut terminal) = harness(vec![golden().join("diagnostics.json")], Theme::plain());
    assert_eq!(app.view, MainView::Residuals);
    app.run_command("plot", "observations").unwrap();
    app.run_command("subject", "simple-01").unwrap();
    let spec = app.plot_spec().unwrap();
    let roles: Vec<SeriesRole> = spec.series.iter().map(|s| s.role).collect();
    assert!(roles.contains(&SeriesRole::Predicted), "{roles:?}");
    assert!(
        roles.contains(&SeriesRole::PopulationPredicted),
        "{roles:?}"
    );
    let shown = draw(&mut app, &mut terminal).join("\n");
    assert!(shown.contains("OBSERVATIONS"), "{shown}");
    assert!(shown.contains("pred"), "{shown}");
}

#[test]
fn the_time_window_clips_counts_and_is_moved_by_keys() {
    let (mut app, mut terminal) = harness(vec![golden()], Theme::plain());
    app.run_command("subject", "simple-01").unwrap();
    let status = app.run_command("window", "0 4").unwrap();
    assert!(status.starts_with("window 0 … 4"), "{status}");
    let shown = draw(&mut app, &mut terminal).join("\n");
    assert!(shown.contains("3 markers outside the window"), "{shown}");
    assert!(shown.contains("(window)"), "{shown}");
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        mantra_tui::views::plot::cursor_count(&spec, app.window_for(&spec)),
        5,
        "the cursor walks the points inside"
    );
    app.focus = Focus::Plot;
    app.handle(Action::End);
    assert_eq!(app.cursor_point().unwrap().x, 4.0);
    // Zoom out twice covers the data: the window is gone.
    app.handle(Action::Char('-'));
    assert!(app.x_window.is_some());
    app.handle(Action::Char('-'));
    app.handle(Action::Char('-'));
    assert_eq!(app.x_window, None, "{}", app.status);
    // Zoom in about the cursor, pan, reset.
    app.handle(Action::Char('+'));
    let (lo, hi) = app.x_window.expect("a narrower window");
    assert!(hi - lo < 24.0 - 0.25 && lo >= 0.25 && hi <= 24.0);
    app.handle(Action::Char('>'));
    let (lo2, _) = app.x_window.unwrap();
    assert!(lo2 > lo);
    app.handle(Action::Char('0'));
    assert_eq!(app.x_window, None);
    assert!(app
        .run_command("window", "4 0")
        .unwrap_err()
        .contains("FROM must be below TO"));
    assert!(app
        .run_command("window", "x")
        .unwrap_err()
        .contains("FROM TO, or all"));
    // The fit trace is not against time: the window does not apply, and the keys say so.
    app.run_command("window", "0 4").unwrap();
    app.run_command("plot", "fit").unwrap();
    let spec = app.plot_spec().unwrap();
    assert_eq!(app.window_for(&spec), None);
    app.handle(Action::Char('+'));
    assert!(app.status.contains("against time"), "{}", app.status);
    // A re-read of the same artifact keeps the window; `window all` drops it.
    assert_eq!(app.x_window, Some((0.0, 4.0)));
    app.run_command("refresh", "").unwrap();
    assert_eq!(app.x_window, Some((0.0, 4.0)));
    app.run_command("window", "all").unwrap();
    assert_eq!(app.x_window, None);
}
