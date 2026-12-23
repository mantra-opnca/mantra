//! Paging by the panel's own height, `/` in a panel, the palette's history and line editing,
//! and the mouse: each read from the screen the frame drew.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus};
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

struct Session {
    app: App,
    terminal: Terminal<TestBackend>,
}

impl Session {
    fn open(paths: Vec<PathBuf>) -> Self {
        let mut app = App::open(paths, plain());
        app.handle(Action::Resize(140, 40));
        let mut session = Self {
            app,
            terminal: Terminal::new(TestBackend::new(140, 40)).unwrap(),
        };
        session.draw();
        session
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
fn a_page_is_the_panels_own_height_and_g_and_capital_g_are_its_top_and_end() {
    let mut s = Session::open(vec![golden()]);
    s.app.focus = Focus::Details;
    s.draw();
    s.act(Action::PageDown);
    // The inspector shows 33 rows of the 40: a page keeps one of them for context. The old
    // page was a third of the screen whatever the panel's height.
    assert_eq!(s.app.details_scroll, 32, "one page of the panel");
    s.act(Action::Char('G'));
    let end = s.app.details_scroll;
    assert!(end > 32, "the end is past one page: {end}");
    s.act(Action::PageDown);
    assert_eq!(s.app.details_scroll, end, "nothing past the end");
    s.act(Action::Char('g'));
    assert_eq!(s.app.details_scroll, 0);
    // In the events table a page is the table's rows, and the corner says where the cursor is.
    s.app.focus = Focus::Events;
    let screen = s.draw().join("\n");
    assert!(screen.contains("row 1 of 72"), "{screen}");
    s.act(Action::PageDown);
    let page = s.app.events_cursor;
    assert!((5..=12).contains(&page), "the strip's own rows: {page}");
    s.act(Action::Char('G'));
    assert_eq!(s.app.events_cursor, 71);
    assert!(s.draw().join("\n").contains("row 72 of 72"));
    // In the palette `g` is a letter.
    s.app.focus = Focus::Palette;
    s.keys("gG");
    assert_eq!(s.app.palette.input, "gG");
}

#[test]
fn a_search_in_a_panel_steps_through_its_matches_and_leaves_the_panel_where_it_found_them() {
    let mut s = Session::open(vec![golden()]);
    // The inspector: lines of text.
    s.app.focus = Focus::Details;
    s.draw();
    s.keys("/eta_");
    let screen = s.draw().join("\n");
    assert!(
        screen.contains("/eta_"),
        "the search is typed in the palette's box: {screen}"
    );
    assert!(s.app.status.contains("match 1 of "), "{}", s.app.status);
    let first = s.app.details_scroll;
    assert!(first > 0, "the first match is below the first page");
    s.act(Action::Enter);
    assert!(s.app.status.contains("match 2 of "), "{}", s.app.status);
    assert_eq!(s.app.search.as_ref().unwrap().current, 1);
    assert!(s.app.details_scroll >= first);
    s.act(Action::Up);
    assert_eq!(s.app.search.as_ref().unwrap().current, 0);
    assert_eq!(s.app.details_scroll, first);
    // Letters that are keys elsewhere are text here, and Esc closes the search only.
    s.keys("q");
    assert!(!s.app.quit);
    assert!(
        s.app.status.contains("no match for `eta_q`"),
        "{}",
        s.app.status
    );
    s.act(Action::Escape);
    assert!(s.app.search.is_none());
    assert_eq!(s.app.focus, Focus::Details);
    assert_eq!(
        s.app.details_scroll, first,
        "left where the search found it"
    );

    // The events table: rows.
    s.app.focus = Focus::Events;
    s.draw();
    s.keys("/simple-03");
    let cursor = s.app.events_cursor;
    assert_eq!(cursor, 18, "the first record of the third subject");
    assert!(s.app.status.contains("match 1 of 9"), "{}", s.app.status);
    s.act(Action::Enter);
    assert_eq!(s.app.events_cursor, cursor + 1);
    // Tab closes the search and moves on.
    s.act(Action::FocusNext);
    assert!(s.app.search.is_none());
    assert_eq!(s.app.focus, Focus::Details);

    // The help: `/` searches it while it is open.
    s.act(Action::Char('?'));
    s.keys("/mouse");
    assert!(s.app.help && s.app.help_scroll > 0, "{}", s.app.help_scroll);
    s.act(Action::Escape);
    assert!(s.app.help, "Esc closed the search, not the help");
}

#[test]
fn the_palette_walks_its_history_and_edits_its_line_as_a_shell_does() {
    let mut s = Session::open(vec![golden()]);
    s.app.focus = Focus::Palette;
    for command in ["plot fit", "plot observations", "plot observations"] {
        s.app.focus = Focus::Palette;
        s.keys(command);
        s.act(Action::Enter);
        assert!(
            s.app.palette.input.is_empty(),
            "{command} ran: {}",
            s.app.status
        );
    }
    s.app.focus = Focus::Palette;
    s.app.palette_list = false;
    s.act(Action::Up);
    assert_eq!(s.app.palette.input, "plot observations");
    s.act(Action::Up);
    assert_eq!(s.app.palette.input, "plot fit", "a repeat is one entry");
    s.act(Action::Up);
    assert_eq!(s.app.palette.input, "plot fit", "nothing older");
    s.act(Action::Down);
    assert_eq!(s.app.palette.input, "plot observations");
    s.act(Action::Down);
    assert!(
        s.app.palette.input.is_empty(),
        "past the latest is an empty line"
    );

    s.app.palette.set("open  some/path second");
    s.act(Action::KillWord);
    assert_eq!(s.app.palette.input, "open  some/path ");
    s.act(Action::WordLeft);
    assert_eq!(s.app.palette.cursor, 6);
    s.act(Action::WordRight);
    assert_eq!(s.app.palette.cursor, 15);
    s.act(Action::WordLeft);
    s.act(Action::KillLine);
    assert_eq!(s.app.palette.input, "some/path ");
    assert_eq!(s.app.palette.cursor, 0);

    // A line longer than the box shows the part around the cursor, and the cursor stays in it.
    let long = format!("open {}", "directory/".repeat(30));
    s.app.palette.set(&long);
    let lines = s.draw();
    let input = &lines[2];
    assert!(
        input.contains("< "),
        "the start is marked as scrolled off: {input}"
    );
    assert!(
        input.trim_end().ends_with("directory/ |") || input.contains("directory/"),
        "{input}"
    );
    let cursor = s.terminal.get_cursor_position().unwrap();
    assert!(cursor.x < 139, "the cursor is inside the box: {cursor:?}");
    s.act(Action::Home);
    assert!(s.draw()[2].contains("> open directory/"));
}

#[test]
fn a_click_selects_what_is_under_it_and_the_wheel_scrolls_without_moving_the_focus() {
    let mut s = Session::open(vec![golden(), golden().join("diagnostics.json")]);
    assert_eq!(s.app.selected, 0);
    // The second run in the list.
    let (x, y) = s.at("002 ");
    s.act(Action::Click(x + 2, y));
    assert_eq!(s.app.selected, 1);
    assert_eq!(s.app.focus, Focus::Runs);
    let last = s.app.journal.back().unwrap();
    assert_eq!((last.source, last.command.as_str()), ("mouse", "select"));
    // Its name row is the same run.
    let (x, y) = s.at("001 ");
    s.act(Action::Click(x, y + 1));
    assert_eq!(s.app.selected, 0);

    // A row of the events table: the fourth record.
    let (x, y) = s.at("simple-01    1.0000");
    s.act(Action::Click(x + 3, y));
    assert_eq!(s.app.focus, Focus::Events);
    assert_eq!(s.app.events_cursor, 3);
    // The table's header is no row.
    let (x, y) = s.at("state        value");
    s.act(Action::Click(x, y));
    assert_eq!(s.app.events_cursor, 3);

    // The wheel over the inspector scrolls it; the focus stays in the table.
    let (x, y) = s.at("-- GENERAL");
    s.act(Action::WheelDown(x, y + 2));
    assert_eq!(s.app.details_scroll, 3);
    assert_eq!(s.app.focus, Focus::Events);
    s.act(Action::WheelUp(x, y + 2));
    s.act(Action::WheelUp(x, y + 2));
    assert_eq!(s.app.details_scroll, 0);
    // Over the table it moves the cursor.
    let (x, y) = s.at("state        value");
    s.act(Action::WheelDown(x, y + 1));
    assert_eq!(s.app.events_cursor, 6);

    // The plot: the marker nearest the column clicked. The far right is the last time.
    s.act(Action::Char('n'));
    let (x, y) = s.at("OBSERVATIONS");
    s.act(Action::Click(x + 60, y + 6));
    assert_eq!(s.app.focus, Focus::Plot);
    let far = s.app.cursor_point().expect("a marker under the cursor").x;
    s.act(Action::Click(x + 1, y + 6));
    let near = s.app.cursor_point().unwrap().x;
    assert!(near <= 1.0 && far > 10.0, "near {near}, far {far}");

    // A footer hint does what its key does.
    s.app.set_status("", mantra_tui::theme::StateKind::Neutral);
    let (x, y) = s.at("? help");
    s.act(Action::Click(x + 1, y));
    assert!(s.app.help);
    // A click outside the overlay closes it.
    s.act(Action::Click(0, 0));
    assert!(!s.app.help);

    // Off, the workspace reads no click: the terminal has the mouse.
    assert!(s.app.dispatch("mouse", "off", "palette"));
    let (x, y) = s.at("002 ");
    s.act(Action::Click(x + 2, y));
    assert_eq!(s.app.selected, 0);
    assert!(!s.app.dispatch("mouse", "sideways", "palette"));
    assert!(s.app.dispatch("mouse", "on", "palette"));
    s.act(Action::Click(x + 2, y));
    assert_eq!(s.app.selected, 1);
}

#[test]
fn a_palette_suggestion_is_filled_by_a_click_and_the_new_actions_have_script_names() {
    let mut s = Session::open(vec![golden()]);
    s.act(Action::FocusPalette);
    s.keys("res");
    let (x, y) = s.at("1 residual");
    s.act(Action::Click(x + 4, y));
    assert!(
        s.app.palette.input.starts_with("residual"),
        "filled, not run: {}",
        s.app.palette.input
    );
    for action in [
        Action::Click(12, 7),
        Action::WheelUp(0, 3),
        Action::WheelDown(130, 39),
        Action::KillLine,
        Action::KillWord,
        Action::WordLeft,
        Action::WordRight,
    ] {
        let name = action.script().unwrap();
        assert_eq!(Action::parse(&name), Some(action), "{name}");
    }
    assert_eq!(Action::parse("click:12"), None);
}

/// `@` in a panel is the agent's key, and a proposal clicked is `accept N` typed, never run:
/// the mouse reaches the agent's commands only through the palette's own Enter.
#[cfg(unix)]
#[test]
fn the_agents_key_opens_the_palette_for_a_question_and_a_clicked_proposal_is_filled_never_run() {
    let mut s = Session::open(vec![
        root().join("validation/basic/fixtures/simple_initial.model.json"),
        root().join("validation/basic/fixtures/simple_population.events.json"),
    ]);
    // With no agent the key still opens the palette, and says how to have one.
    s.app.focus = Focus::Plot;
    s.act(Action::Char('@'));
    assert_eq!(s.app.focus, Focus::Palette);
    assert_eq!(s.app.palette.input, "@");
    assert!(s.app.status.contains("--agent CMD"), "{}", s.app.status);
    s.act(Action::Escape);

    s.app.agent = Some(
        mantra_tui::agent::AgentConfig::parse(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/fake-agent")
                .display()
                .to_string(),
        )
        .unwrap(),
    );
    // The empty palette names the agent among what it takes.
    s.app.focus = Focus::Palette;
    let lines = s.draw();
    assert!(
        lines[2].contains("or @ and a question for the agent"),
        "{}",
        lines[2]
    );
    s.app.focus = Focus::Plot;
    s.act(Action::Char('@'));
    assert!(s.app.status.contains("Enter asks it"), "{}", s.app.status);
    s.keys("propose a plan");
    s.act(Action::Enter);
    let start = std::time::Instant::now();
    while s.app.agent_waiting.is_some() {
        s.app.handle(Action::Tick);
        assert!(start.elapsed().as_secs() < 30, "{}", s.app.status);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // The second proposal's rationale row: its number is the numbered row above it.
    let (x, y) = s.at("why: the records first");
    let before = s.app.view;
    s.act(Action::Click(x, y));
    assert_eq!(s.app.focus, Focus::Palette);
    assert_eq!(s.app.palette.input, "accept 2");
    assert_eq!(s.app.view, before, "nothing ran");
    let exchange = s.app.exchange.as_ref().unwrap();
    assert!(
        matches!(
            exchange.proposals[1].status,
            mantra_tui::agent::ProposalStatus::Pending
        ),
        "the click accepted nothing"
    );
    // A click on the message above the proposals fills nothing.
    s.act(Action::Escape);
    s.app.palette.clear();
    let (x, y) = s.at("Fit with a small budget");
    s.act(Action::Click(x, y));
    assert!(s.app.palette.input.is_empty(), "{}", s.app.palette.input);
}
