//! The polish pass: scrolling that stops where the content does, keys that act on what the
//! row is, an ended job's result read once, and strips that build only the rows they show.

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

#[test]
fn the_details_pane_stops_at_its_last_line_and_end_reaches_it() {
    let mut app = App::open(vec![golden()], plain());
    let mut terminal = Terminal::new(TestBackend::new(140, 30)).unwrap();
    app.handle(Action::Resize(140, 30));
    app.focus = Focus::Details;
    draw(&mut app, &mut terminal);
    // Far more presses than the pane has lines: the offset is held at the last page.
    for _ in 0..500 {
        app.handle(Action::Down);
        draw(&mut app, &mut terminal);
    }
    let held = app.details_scroll;
    assert!(held > 0 && held < 400, "held at the content's end: {held}");
    let at_end = draw(&mut app, &mut terminal);
    assert!(
        !at_end.contains(" more (Tab here"),
        "nothing more below the last page: {at_end}"
    );
    // One key back moves at once: nothing accumulated past the end.
    app.handle(Action::Up);
    assert_eq!(app.details_scroll, held - 1);
    // End from the top is the same place; Home is the top.
    app.handle(Action::Home);
    assert_eq!(app.details_scroll, 0);
    app.handle(Action::End);
    draw(&mut app, &mut terminal);
    app.handle(Action::Tick);
    app.handle(Action::Up);
    app.handle(Action::Down);
    assert_eq!(app.details_scroll, held);
}

#[test]
fn the_model_page_and_the_help_stop_at_their_last_lines() {
    let mut app = App::open(vec![golden()], plain());
    let mut terminal = Terminal::new(TestBackend::new(140, 30)).unwrap();
    app.handle(Action::Resize(140, 30));
    assert!(app.dispatch("model", "listing", "palette"));
    app.focus = Focus::Plot;
    draw(&mut app, &mut terminal);
    app.handle(Action::End);
    let end = app.model_scroll.0;
    assert!(end > 0 && end < u16::MAX, "the listing's last page: {end}");
    for _ in 0..5 {
        app.handle(Action::Down);
    }
    assert_eq!(app.model_scroll.0, end);
    // A listing narrower than the panel does not scroll sideways into nothing.
    for _ in 0..40 {
        app.handle(Action::Right);
    }
    draw(&mut app, &mut terminal);
    app.handle(Action::Tick);
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("MODEL"), "{shown}");
    assert!(app.model_scroll.1 < 200, "{:?}", app.model_scroll);

    app.focus = Focus::Runs;
    app.handle(Action::Char('?'));
    draw(&mut app, &mut terminal);
    app.handle(Action::End);
    let last = app.help_scroll;
    assert!(last > 0 && last < u16::MAX);
    app.handle(Action::PageDown);
    assert_eq!(app.help_scroll, last);
}

#[test]
fn a_log_axis_prints_values_and_says_it_is_log() {
    let mut app = App::open(vec![golden()], plain());
    let mut terminal = Terminal::new(TestBackend::new(140, 40)).unwrap();
    app.handle(Action::Resize(140, 40));
    assert!(app.dispatch("plot", "observations", "palette"));
    assert!(app.dispatch("log", "", "palette"));
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("(log)"), "{shown}");
    assert!(
        !shown.contains("1e-") && !shown.contains("1e0.") && !shown.contains("1e1."),
        "an axis end is a value, never `1e` and a fraction of a decade: {shown}"
    );
}

#[test]
fn the_ascii_theme_draws_no_unicode_in_headings_or_warnings() {
    let mut app = App::open(vec![golden()], plain());
    let mut terminal = Terminal::new(TestBackend::new(160, 60)).unwrap();
    app.handle(Action::Resize(160, 60));
    let shown = draw(&mut app, &mut terminal);
    for line in shown.lines() {
        // Borders are the frame's; everything inside them is the theme's charset.
        let inner: String = line.chars().filter(|c| !"│┌┐└┘─".contains(*c)).collect();
        assert!(
            !inner.contains('△') && !inner.contains("──"),
            "a glyph in the ascii theme: {line}"
        );
    }
    assert!(shown.contains("-- GENERAL"), "{shown}");
}

#[test]
fn a_record_strip_builds_the_rows_it_shows_and_counts_every_record() {
    let mut app = App::open(vec![golden()], plain());
    assert!(app.view_available(MainView::Residuals).is_ok());
    assert!(app.dispatch("plot", "residuals", "palette"));
    let count = mantra_tui::views::records::keys(&app).len();
    let all = mantra_tui::views::records::rows(&app).2;
    assert_eq!(count, all.len());
    assert!(count > 5);
    let some = mantra_tui::views::records::rows_in(&app, 2..5).2;
    assert_eq!(some.len(), 3.min(all.len().saturating_sub(2)));
    assert_eq!(
        some.iter().map(|r| r.source_row).collect::<Vec<_>>(),
        all[2..5.min(all.len())]
            .iter()
            .map(|r| r.source_row)
            .collect::<Vec<_>>()
    );
}

#[test]
fn clipping_counts_columns_and_keeps_a_name_s_tail() {
    use mantra_tui::views::{clip, clip_middle, display_width, wrap_lines};
    // A wide character takes two columns: the clipped text never exceeds its room.
    let wide = "被験者一二三四五六";
    assert!(display_width(&clip(wide, 8)) <= 8);
    assert_eq!(clip("abc", 3), "abc");
    let theme = plain();
    let middle = clip_middle("import-20261017-120000-0004", 14, &theme);
    assert!(
        middle.starts_with("import") && middle.ends_with("0004"),
        "{middle}"
    );
    assert!(display_width(&middle) <= 14);
    // Wrapping is one line per row, broken at a space where there is one.
    let lines = wrap_lines(
        vec![ratatui::text::Line::from(
            "optimizer riemannian_trust_region_product_manifold",
        )],
        20,
    );
    assert!(lines.len() >= 3);
    assert!(lines.iter().all(|l| l.width() <= 20));
    assert_eq!(lines[0].to_string(), "optimizer");
}
