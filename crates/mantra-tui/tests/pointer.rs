//! The mouse beyond a row and a marker: the wheel over each panel and over an overlay, every
//! footer hint, a palette suggestion that takes no argument, the monitor's records, and a
//! click that lands on no element. And `/` over a report's record strip, which searches the
//! records the strip lists. Each coordinate is read from the screen the frame drew.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn simulation() -> PathBuf {
    root().join("validation/simulation/reports/oral_simulation_replicates.json")
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tui-pointer-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One progress record of a fit's feed.
fn iteration(sequence: u64) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"fit_iteration\",\"command\":\"fit\",\"status\":\"running\",\"completed\":{sequence},\"unit\":\"outer_iteration\",\"metrics\":{{\"objective\":{},\"gradient_norm\":0.5}}}}\n",
        sequence * 250,
        100.0 - sequence as f64
    )
}

struct Session {
    app: App,
    terminal: Terminal<TestBackend>,
}

impl Session {
    fn open(paths: Vec<PathBuf>) -> Self {
        Self::sized(paths, 140, 40)
    }

    fn sized(paths: Vec<PathBuf>, width: u16, height: u16) -> Self {
        let mut app = App::open(paths, plain());
        app.handle(Action::Resize(width, height));
        let mut session = Self {
            app,
            terminal: Terminal::new(TestBackend::new(width, height)).unwrap(),
        };
        session.draw();
        session
    }

    /// The column and row of a key hint in the footer: the screen's last row.
    fn hint(&mut self, needle: &str) -> (u16, u16) {
        let lines = self.draw();
        let y = lines.len() - 1;
        let byte = lines[y]
            .find(needle)
            .unwrap_or_else(|| panic!("`{needle}` is not in the footer: {}", lines[y]));
        (lines[y][..byte].chars().count() as u16, y as u16)
    }

    fn draw(&mut self) -> Vec<String> {
        let app = &mut self.app;
        self.terminal.draw(|frame| app.render(frame)).unwrap();
        screen_lines(self.terminal.backend().buffer())
    }

    /// The column and row of the first cell of `needle` on the screen.
    fn at(&mut self, needle: &str) -> (u16, u16) {
        let lines = self.draw();
        for (y, line) in lines.iter().enumerate() {
            if let Some(byte) = line.find(needle) {
                return (line[..byte].chars().count() as u16, y as u16);
            }
        }
        panic!("`{needle}` is not on the screen:\n{}", lines.join("\n"));
    }

    fn act(&mut self, action: Action) {
        self.app.handle(action);
        self.draw();
    }

    fn keys(&mut self, text: &str) {
        for c in text.chars() {
            self.act(Action::Char(c));
        }
    }
}

#[test]
fn the_wheel_scrolls_the_panel_under_it_and_never_moves_the_focus() {
    let mut s = Session::open(vec![golden(), golden().join("diagnostics.json")]);
    s.app.focus = Focus::Details;
    s.draw();

    // Over the runs it moves the selection, one run a notch.
    let (x, y) = s.at("001 ");
    s.act(Action::WheelDown(x + 2, y));
    assert_eq!(s.app.selected, 1);
    s.act(Action::WheelUp(x + 2, y));
    assert_eq!(s.app.selected, 0);
    s.act(Action::WheelUp(x + 2, y));
    assert_eq!(s.app.selected, 0, "nothing before the first run");
    assert_eq!(s.app.focus, Focus::Details);

    // Over a plot it steps the cursor by one marker a notch, back and forth.
    s.act(Action::Char('n'));
    let (x, y) = s.at("OBSERVATIONS");
    assert_eq!(s.app.plot_cursor, 0);
    s.act(Action::WheelDown(x + 20, y + 6));
    s.act(Action::WheelDown(x + 20, y + 6));
    assert_eq!(s.app.plot_cursor, 2);
    s.act(Action::WheelUp(x + 20, y + 6));
    assert_eq!(s.app.plot_cursor, 1);
    assert_eq!(s.app.focus, Focus::Details);
    assert_eq!(s.app.details_scroll, 0, "the inspector was not under it");

    // Over the palette it walks the suggestions while the list is shown, and only then.
    s.act(Action::FocusPalette);
    s.keys("pl");
    assert!(s.app.palette.suggestions.len() > 1);
    assert_eq!(s.app.palette.selected, 0);
    let (x, y) = s.at("> pl");
    s.act(Action::WheelDown(x + 2, y + 1));
    assert_eq!(s.app.palette.selected, 1);
    s.act(Action::WheelUp(x + 2, y + 1));
    assert_eq!(s.app.palette.selected, 0);
    assert_eq!(s.app.palette.input, "pl", "the wheel fills nothing");
    s.app.focus = Focus::Runs;
    s.draw();
    s.act(Action::WheelDown(x + 2, y));
    assert_eq!(s.app.palette.selected, 0, "no list is shown to walk");
    assert_eq!(s.app.focus, Focus::Runs);
}

#[test]
fn the_wheel_scrolls_a_page_of_text_three_lines_a_notch_and_a_click_on_it_selects_nothing() {
    // A screen short enough that the model's listing does not fit its panel.
    let mut s = Session::sized(vec![golden()], 140, 24);
    assert!(
        s.app.dispatch("model", "listing", "palette"),
        "{}",
        s.app.status
    );
    assert!(matches!(s.app.view, MainView::Model(_)));
    s.app.focus = Focus::Details;
    let (x, y) = s.at("MODEL");
    s.act(Action::WheelDown(x + 20, y + 6));
    assert_eq!(s.app.model_scroll.0, 3);
    s.act(Action::WheelDown(x + 20, y + 6));
    assert_eq!(s.app.model_scroll.0, 6);
    s.act(Action::WheelUp(x + 20, y + 6));
    s.act(Action::WheelUp(x + 20, y + 6));
    s.act(Action::WheelUp(x + 20, y + 6));
    assert_eq!(s.app.model_scroll.0, 0);
    assert_eq!(s.app.focus, Focus::Details, "the wheel moves no focus");
    // A click on the page focuses it and selects nothing.
    let cursor = s.app.plot_cursor;
    s.act(Action::Click(x + 20, y + 6));
    assert_eq!(s.app.focus, Focus::Plot);
    assert_eq!(s.app.plot_cursor, cursor);
    assert!(matches!(s.app.view, MainView::Model(_)));
    assert_eq!(s.app.details_scroll, 0);
}

#[test]
fn the_wheel_scrolls_an_overlay_wherever_it_is_and_a_click_inside_one_does_nothing() {
    let mut s = Session::open(vec![golden(), golden().join("diagnostics.json")]);
    s.app.focus = Focus::Runs;
    let (runs_x, runs_y) = s.at("001 ");
    // The help: the wheel over the run list scrolls the help, not the runs.
    s.act(Action::Char('?'));
    assert!(s.app.help);
    s.act(Action::WheelDown(runs_x, runs_y));
    assert_eq!(s.app.help_scroll, 3);
    s.act(Action::WheelDown(runs_x, runs_y));
    assert_eq!(s.app.help_scroll, 6);
    s.act(Action::WheelUp(runs_x, runs_y));
    assert_eq!(s.app.help_scroll, 3);
    assert_eq!(s.app.selected, 0);
    // A click inside the overlay leaves it open.
    let (x, y) = s.at("Ctrl+P or :");
    s.act(Action::Click(x, y));
    assert!(s.app.help, "a click inside the help closes nothing");
    s.act(Action::Escape);
    assert!(!s.app.help);

    // The diagnostic record.
    assert!(s.app.dispatch("report", "", "palette"), "{}", s.app.status);
    let scroll = |app: &App| app.report.as_ref().map(|(_, _, scroll)| *scroll);
    assert_eq!(scroll(&s.app), Some(0));
    s.act(Action::WheelDown(0, 0));
    assert_eq!(scroll(&s.app), Some(3));
    s.act(Action::WheelUp(0, 0));
    s.act(Action::WheelUp(0, 0));
    assert_eq!(scroll(&s.app), Some(0));
    // A click outside it closes it and selects nothing under the pointer.
    s.act(Action::Click(0, 0));
    assert!(s.app.report.is_none());
}

#[test]
fn each_footer_hint_does_what_its_key_does() {
    let mut s = Session::open(vec![golden()]);
    s.app.set_status("", mantra_tui::theme::StateKind::Neutral);
    s.app.focus = Focus::Runs;
    s.draw();

    // `Tab panel` moves to the next panel, as Tab does.
    let (x, y) = s.hint("Tab panel");
    s.act(Action::Click(x + 1, y));
    assert_eq!(s.app.focus, Focus::Plot, "runs, then the plot");
    // Between two hints nothing is clicked.
    let focus = s.app.focus;
    s.act(Action::Click(x - 2, y));
    assert_eq!(s.app.focus, focus);
    assert!(!s.app.quit && !s.app.help);

    // `v view` is the next view the artifact supports, journaled as the mouse's.
    let before = s.app.view;
    let (x, y) = s.hint("v view");
    s.act(Action::Click(x, y));
    assert_ne!(s.app.view, before);
    let last = s.app.journal.back().unwrap();
    assert_eq!(
        (last.source, last.command.as_str(), last.argument.as_str()),
        ("mouse", "plot", "next")
    );

    // `Esc back` leaves the selected subject first, as Esc does.
    s.act(Action::Char('n'));
    assert!(s.app.subject.is_some());
    s.app.set_status("", mantra_tui::theme::StateKind::Neutral);
    let (x, y) = s.hint("Esc back");
    s.act(Action::Click(x + 4, y));
    assert_eq!(s.app.subject, None);
    assert_ne!(s.app.focus, Focus::Palette, "one Esc, one step back");

    // `Ctrl+P palette` focuses the palette with its list shown.
    s.app.set_status("", mantra_tui::theme::StateKind::Neutral);
    s.app.palette_list = false;
    let (x, y) = s.hint("Ctrl+P palette");
    s.act(Action::Click(x + 3, y));
    assert_eq!(s.app.focus, Focus::Palette);
    assert!(s.app.palette_list);

    // `q quit` quits.
    s.app.set_status("", mantra_tui::theme::StateKind::Neutral);
    let (x, y) = s.hint("q quit");
    assert!(!s.app.quit);
    s.act(Action::Click(x, y));
    assert!(s.app.quit);
}

#[test]
fn a_clicked_suggestion_that_takes_no_argument_is_filled_and_waits_for_enter() {
    let mut s = Session::open(vec![golden()]);
    s.act(Action::FocusPalette);
    s.keys("refr");
    let (x, y) = s.at("1 refresh");
    s.act(Action::Click(x + 3, y));
    assert_eq!(s.app.focus, Focus::Palette);
    assert_eq!(s.app.palette.input.trim_end(), "refresh");
    assert_eq!(s.app.status, "refresh: Enter runs it");
    assert!(
        s.app.journal.is_empty(),
        "a click fills and runs nothing: {:?}",
        s.app.journal.back().map(|entry| entry.command.clone())
    );

    // A click on the palette's own line focuses it and fills nothing.
    s.app.palette.clear();
    s.app.focus = Focus::Runs;
    s.draw();
    let (x, y) = s.at(">");
    s.act(Action::Click(x + 30, y));
    assert_eq!(s.app.focus, Focus::Palette);
    assert!(s.app.palette.input.is_empty(), "{}", s.app.palette.input);

    // A click in the inspector focuses it.
    let (x, y) = s.at("-- GENERAL");
    s.act(Action::Click(x + 2, y + 1));
    assert_eq!(s.app.focus, Focus::Details);
    assert_eq!(s.app.selected, 0);
}

#[test]
fn a_click_on_the_plot_that_is_on_no_marker_column_moves_no_cursor() {
    let mut s = Session::open(vec![golden()]);
    s.app.focus = Focus::Runs;
    s.act(Action::Char('n'));
    let (x, y) = s.at("OBSERVATIONS");
    // Onto the canvas first, at the far right: the last marker.
    s.act(Action::Click(x + 60, y + 6));
    let cursor = s.app.plot_cursor;
    assert!(cursor > 0);
    // The panel's border row is outside the canvas: the panel is focused, the cursor stays.
    s.app.focus = Focus::Runs;
    s.draw();
    assert_eq!(s.at("OBSERVATIONS"), (x, y), "the panel has not moved");
    s.act(Action::Click(x + 1, y));
    assert_eq!(s.app.focus, Focus::Plot);
    assert_eq!(s.app.plot_cursor, cursor);

    // A figure the terminal does not draw (a 3-D scene) has no canvas to click: its panel is
    // focused and nothing else changes.
    let mut s = Session::open(vec![
        root().join("validation/surfaces/figures/levels.global.figure.json")
    ]);
    assert_eq!(s.app.view, MainView::Document);
    s.app.focus = Focus::Runs;
    let (x, y) = s.at("001 ");
    // The middle of the main column, well right of the run list.
    s.act(Action::Click(x + 60, y + 8));
    assert_eq!(s.app.focus, Focus::Plot);
    assert_eq!(s.app.plot_cursor, 0);
    assert!(s.app.cursor_point().is_none());
}

#[test]
fn the_monitors_records_follow_the_wheel_and_a_click_holds_the_record_clicked() {
    let dir = scratch("monitor");
    let feed = dir.join("feed.jsonl");
    let text: String = (0..10).map(iteration).collect();
    std::fs::write(&feed, text).unwrap();
    let mut s = Session::open(vec![feed]);
    assert_eq!(s.app.view, MainView::Monitor);
    assert_eq!(s.app.monitor_hold, None, "it follows the tail");
    let (x, y) = s.at("PROGRESS RECORDS");
    // Three records a notch, up from the last one (sequence 9).
    s.act(Action::WheelUp(x + 2, y + 3));
    assert_eq!(s.app.monitor_hold, Some(6));
    assert_ne!(s.app.focus, Focus::Events, "the wheel moves no focus");
    s.act(Action::WheelDown(x + 2, y + 3));
    assert_eq!(
        s.app.monitor_hold, None,
        "back on the last record it follows again"
    );

    // A click on a row holds that record: the row's own sequence number, read off the row.
    let lines = s.draw();
    let header = lines
        .iter()
        .position(|line| line.contains("iter") && line.contains("event"))
        .expect("the records' header");
    let row = header + 3;
    let sequence: u64 = lines[row]
        .split('│')
        .nth(3)
        .and_then(|cells| cells.split_whitespace().next())
        .and_then(|first| first.parse().ok())
        .unwrap_or_else(|| panic!("no sequence in `{}`", lines[row]));
    assert!(sequence < 9, "{sequence}");
    s.act(Action::Click(x + 2, row as u16));
    assert_eq!(s.app.focus, Focus::Events);
    assert_eq!(s.app.monitor_hold, Some(sequence));
    // Another row, from the held one.
    let lines = s.draw();
    let other: u64 = lines[row - 1]
        .split('│')
        .nth(3)
        .and_then(|cells| cells.split_whitespace().next())
        .and_then(|first| first.parse().ok())
        .unwrap();
    s.act(Action::Click(x + 2, (row - 1) as u16));
    assert_eq!(s.app.monitor_hold, Some(other));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_search_over_a_reports_strip_walks_the_records_it_lists() {
    // A simulation report: its records by replicate, subject, time, state and values.
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(simulation()).unwrap()).unwrap();
    let records = report["records"].as_array().unwrap();
    let censored: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record["record_state"] == "censored")
        .map(|(index, _)| index)
        .collect();
    assert!(censored.len() > 1 && censored[0] > 0, "{censored:?}");
    let mut s = Session::open(vec![simulation()]);
    assert!(s.app.strip_is_records());
    s.app.focus = Focus::Events;
    s.draw();
    s.keys("/censored");
    assert_eq!(
        s.app.status,
        format!("`censored`: match 1 of {}", censored.len()),
        "every censored record and no other"
    );
    assert_eq!(s.app.events_cursor, censored[0]);
    s.act(Action::Enter);
    assert_eq!(s.app.events_cursor, censored[1]);
    s.act(Action::Escape);
    // With a replicate chosen the search is over that replicate's records alone.
    assert!(
        s.app.dispatch("replicate", "3", "palette"),
        "{}",
        s.app.status
    );
    let listed: Vec<&serde_json::Value> = records
        .iter()
        .filter(|record| record["replicate"] == 3)
        .collect();
    let matches: Vec<usize> = listed
        .iter()
        .enumerate()
        .filter(|(_, record)| record["record_state"] == "missing")
        .map(|(index, _)| index)
        .collect();
    assert!(!matches.is_empty());
    s.app.focus = Focus::Events;
    s.draw();
    s.keys("/missing");
    assert_eq!(
        s.app.status,
        format!("`missing`: match 1 of {}", matches.len())
    );
    assert_eq!(s.app.events_cursor, matches[0]);
    s.act(Action::Escape);

    // A diagnostics report: its residual records, by subject.
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(golden().join("diagnostics.json")).unwrap()).unwrap();
    let residuals = report["residuals"].as_array().unwrap();
    let third: Vec<usize> = residuals
        .iter()
        .enumerate()
        .filter(|(_, record)| record["subject"] == "simple-03")
        .map(|(index, _)| index)
        .collect();
    let mut s = Session::open(vec![golden().join("diagnostics.json")]);
    assert!(s.app.strip_is_records());
    s.app.focus = Focus::Events;
    s.draw();
    s.keys("/simple-03");
    assert_eq!(
        s.app.status,
        format!("`simple-03`: match 1 of {}", third.len())
    );
    assert_eq!(s.app.events_cursor, third[0]);
    s.act(Action::Up);
    assert_eq!(
        s.app.events_cursor,
        *third.last().unwrap(),
        "the previous match of the first is the last"
    );
}
