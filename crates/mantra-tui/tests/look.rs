//! The look of the screen (the layout sweep): names that keep the end telling them apart, tick
//! labels on a plot's axes, tables as wide as what they hold, rows that break at a separator,
//! the panel strip of a one-column screen, and an ASCII theme with no other glyph on it.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::views::plot::{nice_ticks, tick_label};
use mantra_tui::views::{clip_middle, wrap_lines};
use mantra_tui::{screen_lines, App, Focus};
use ratatui::backend::TestBackend;
use ratatui::text::Line;
use ratatui::Terminal;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn theme(glyphs: bool) -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs,
    }
}

fn draw(app: &mut App, width: u16, height: u16) -> Vec<String> {
    app.handle(Action::Resize(width, height));
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer())
}

#[test]
fn ticks_are_round_values_inside_the_range_with_no_more_decimals_than_their_step() {
    let (ticks, step) = nice_ticks(0.25, 24.0, 5);
    assert_eq!(ticks, vec![5.0, 10.0, 15.0, 20.0]);
    assert_eq!(step, 5.0);
    assert_eq!(tick_label(15.0, step, false), "15");
    // A step of a half has one decimal, and a multiple that rounding left off zero is zero.
    let (ticks, step) = nice_ticks(-1.1, 1.1, 4);
    assert_eq!(step, 1.0);
    assert_eq!(ticks, vec![-1.0, 0.0, 1.0]);
    let (ticks, step) = nice_ticks(-1.0, 1.0, 5);
    assert_eq!(step, 0.5);
    assert_eq!(ticks.len(), 5);
    assert_eq!(tick_label(1e-17, step, false), "0.0");
    assert_eq!(tick_label(-0.5, step, false), "-0.5");
    assert_eq!(tick_label(0.75, 0.25, false), "0.75");
    // A log axis is in decades and its tick is the value.
    assert_eq!(tick_label(-1.0, 1.0, true), "0.1");
    assert_eq!(tick_label(2.0, 1.0, true), "100");
    // No range, no ticks; and never a runaway count.
    assert!(nice_ticks(3.0, 3.0, 4).0.is_empty());
    assert!(nice_ticks(f64::NAN, 1.0, 4).0.is_empty());
    assert!(nice_ticks(0.0, 1e9, 4).0.len() <= 6);
}

#[test]
fn a_long_name_keeps_both_ends_and_a_long_row_breaks_after_a_separator() {
    let plain = theme(true);
    let cut = clip_middle("import-20261017-120000-0001", 17, &plain);
    assert_eq!(cut.chars().count(), 17);
    assert!(
        cut.starts_with("import-2") && cut.ends_with("000-0001"),
        "{cut}"
    );
    assert_eq!(clip_middle("short", 17, &plain), "short");
    assert!(clip_middle("import-20261017", 8, &theme(false)).contains('~'));

    // A path with no space breaks after a `/`, and what follows is set in by two columns.
    let rows = wrap_lines(
        vec![Line::from(
            "validation/project/fixtures/store/manifests/runs/run.json",
        )],
        30,
    );
    let text: Vec<String> = rows.iter().map(|l| l.to_string()).collect();
    assert!(text.len() >= 2, "{text:?}");
    assert!(text[0].ends_with('/'), "{text:?}");
    assert!(
        text[1].starts_with("  ") && !text[1].starts_with("   "),
        "{text:?}"
    );
    for row in &text {
        assert!(row.chars().count() <= 30, "{row}");
    }
    // Nothing is lost at a break.
    let joined: String = text.iter().map(|row| row.trim_start()).collect();
    assert_eq!(
        joined,
        "validation/project/fixtures/store/manifests/runs/run.json"
    );
    // A line that starts indented keeps its own shape: no second indent.
    let rows = wrap_lines(
        vec![Line::from("  an indented line of words that is long")],
        24,
    );
    assert!(
        !rows[1].to_string().starts_with("  "),
        "{:?}",
        rows[1].to_string()
    );
}

#[test]
fn the_run_list_shows_each_runs_tail_its_state_by_glyph_and_word_and_the_plot_has_ticks() {
    let mut app = App::open(
        vec![root().join("validation/project/fixtures/store")],
        theme(true),
    );
    let lines = draw(&mut app, 120, 36);
    // Four runs whose names differ only at the end: every end is on screen.
    for tail in ["0001", "0002", "0003", "0004"] {
        assert!(
            lines
                .iter()
                .any(|l| l.contains("00") && l.contains(&format!("-{tail}│"))),
            "{tail}\n{}",
            lines.join("\n")
        );
    }
    let title = lines.iter().find(|l| l.contains(" RUNS ")).unwrap();
    assert!(title.contains("4 of 4"), "{title}");
    // The state is the glyph with its word, and what the list counts against a run follows.
    assert!(
        lines.iter().any(|l| l.contains("✓ completed")),
        "{}",
        lines.join("\n")
    );
    assert!(
        lines.iter().any(|l| l.contains("△ partial  1 warn")),
        "{}",
        lines.join("\n")
    );
    // The header keeps the view's word whatever the name's length.
    assert!(lines[0].contains("observations"), "{}", lines[0]);

    // One subject's observations: round ticks under the x axis and beside the y axis.
    app.run_command("subject", "simple-01").unwrap();
    let lines = draw(&mut app, 120, 36);
    let ticks = lines
        .iter()
        .find(|l| l.contains(" 5 ") && l.contains(" 10 ") && l.contains(" 20 "))
        .unwrap_or_else(|| panic!("no x ticks:\n{}", lines.join("\n")));
    assert!(
        !ticks.contains("Time"),
        "the ticks have their own row: {ticks}"
    );
    assert!(
        lines.iter().any(|l| l.contains("││2 ")),
        "{}",
        lines.join("\n")
    );
    // The events table shows the subject's id whole and has no endpoint column for a
    // document with no endpoint on any record.
    let header = lines
        .iter()
        .find(|l| l.contains("subject") && l.contains("state"))
        .unwrap();
    assert!(!header.contains("endpoint"), "{header}");
    assert!(
        lines.iter().any(|l| l.contains("│simple-01 ")),
        "{}",
        lines.join("\n")
    );
}

#[test]
fn a_comparison_names_its_rows_on_the_plot_and_keeps_a_covariance_cells_end_in_the_table() {
    let mut app = App::open(
        vec![root().join("validation/project/fixtures/store")],
        theme(true),
    );
    draw(&mut app, 130, 40);
    app.focus = Focus::Runs;
    for _ in 0..2 {
        app.handle(Action::Char('m'));
        app.handle(Action::Down);
    }
    app.handle(Action::Char('C'));
    let lines = draw(&mut app, 130, 40);
    let screen = lines.join("\n");
    // The plot's rows carry parameter names where the axis had row numbers.
    assert!(
        lines.iter().any(|l| l.contains("SIGMA_PROP ")
            && l.chars().any(|c| ('\u{2800}'..='\u{28ff}').contains(&c))),
        "{screen}"
    );
    // The marks sit under the names, with their roles.
    assert!(
        screen.contains("A ref ") && screen.contains("B shown "),
        "{screen}"
    );
    // The table's numbers are set right under right-set headers, and a name too long for
    // its column keeps the bracket that tells the cells apart.
    app.focus = Focus::Events;
    app.handle(Action::End);
    let lines = draw(&mut app, 130, 40);
    let screen = lines.join("\n");
    assert!(
        screen.contains("[ETA_KA]") || screen.contains("ETA_KA]"),
        "{screen}"
    );
    let header = lines.iter().find(|l| l.contains("A estimate")).unwrap();
    let row = lines.iter().find(|l| l.contains("││▸ ")).unwrap();
    let end_of = |line: &str, needle: &str| {
        line.find(needle)
            .map(|at| line[..at + needle.len()].chars().count())
    };
    let header_end = end_of(header, "A estimate").unwrap();
    let cell: String = row.chars().take(header_end).collect();
    assert!(
        cell.ends_with(|c: char| c.is_ascii_digit()),
        "{header}\n{row}"
    );
}

#[test]
fn one_column_has_a_panel_strip_and_the_ascii_theme_draws_no_other_glyph() {
    let mut app = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        theme(false),
    );
    app.focus = Focus::Plot;
    let lines = draw(&mut app, 80, 24);
    let strip = lines
        .iter()
        .position(|l| l.contains("[plot]"))
        .expect("the panel strip");
    assert!(
        lines[strip].contains(" runs ") && lines[strip].contains(" details "),
        "{}",
        lines[strip]
    );
    // A click on a panel's word shows that panel.
    let column = lines[strip].find("details").unwrap() as u16;
    app.handle(Action::Click(column + 1, strip as u16));
    assert_eq!(app.focus, Focus::Details);
    let lines = draw(&mut app, 80, 24);
    assert!(lines[strip].contains("[details]"), "{}", lines[strip]);
    // Three columns have no strip.
    let wide = draw(&mut app, 130, 30);
    assert!(
        !wide.iter().any(|l| l.contains("[details]")),
        "{}",
        wide.join("\n")
    );

    // Every screen of the ASCII theme is 7-bit but for the box-drawing borders and the signs
    // with no stand-in.
    for script in [vec![], vec!['f'], vec!['t'], vec!['?']] {
        app.focus = Focus::Plot;
        for key in script {
            app.handle(Action::Char(key));
        }
        for size in [(80, 24), (140, 40)] {
            for line in draw(&mut app, size.0, size.1) {
                let stray: Vec<char> = line
                    .chars()
                    .filter(|c| !c.is_ascii() && !('\u{2500}'..='\u{257f}').contains(c))
                    .filter(|c| !matches!(c, '±' | '≤' | '≥' | 'σ'))
                    .collect();
                assert!(stray.is_empty(), "{stray:?} in `{line}`");
            }
        }
        app.handle(Action::Escape);
    }
}
