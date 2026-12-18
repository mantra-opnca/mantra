//! Interaction consistency (issue #189, the 11 November workflow comment): a path with spaces
//! opens, a key's refusal reaches the status line, the selection is an identity that a re-read
//! or a move keeps where it still exists and names where it does not, the monitor's strip holds
//! the record being read while new ones arrive, and the help says what the focused panel's keys
//! act on.

use mantra_tui::action::Action;
use mantra_tui::command::{complete_path, escape_word, last_word, split_arguments};
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-consistency-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn harness(paths: Vec<PathBuf>) -> (App, Terminal<TestBackend>) {
    let app = App::open(paths, ascii());
    let terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    (app, terminal)
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.handle(Action::Char(c));
    }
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

fn iteration(sequence: u64) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"fit_iteration\",\"command\":\"fit\",\"status\":\"running\",\"completed\":{sequence},\"unit\":\"outer_iteration\",\"metrics\":{{\"objective\":{},\"gradient_norm\":0.5}}}}\n",
        sequence * 250,
        100.0 - sequence as f64
    )
}

#[test]
fn arguments_are_read_as_a_shell_reads_them_and_an_open_quote_is_refused() {
    assert_eq!(
        split_arguments(r#"a\ b "c d" 'e "f"' g"#).unwrap(),
        vec!["a b", "c d", "e \"f\"", "g"]
    );
    // An empty quoted word is a word; whitespace alone is none.
    assert_eq!(split_arguments(r#""" x"#).unwrap(), vec!["", "x"]);
    assert!(split_arguments("   ").unwrap().is_empty());
    assert!(split_arguments("\"a b")
        .unwrap_err()
        .contains("quote is not closed"));
    #[cfg(unix)]
    assert!(split_arguments("a\\").unwrap_err().contains("backslash"));
    // On Windows a backslash separates names; it escapes only a space or a quote, and nothing
    // inside quotes (issue #369).
    #[cfg(windows)]
    {
        assert_eq!(
            split_arguments(r#"C:\a\ b\c.json "C:\d e\" C:\"#).unwrap(),
            vec![r"C:\a b\c.json", r"C:\d e\", r"C:\"]
        );
        assert_eq!(last_word(r"open C:\x\y"), (5, r"C:\x\y".to_string()));
        assert_eq!(escape_word(r"C:\my runs"), r"C:\my\ runs");
    }
    // The last word is what a completion replaces, wherever its quote stands.
    assert_eq!(last_word("open a\\ b"), (5, "a b".to_string()));
    assert_eq!(last_word("open \"a b"), (5, "a b".to_string()));
    assert_eq!(last_word("open x "), (7, String::new()));
    assert_eq!(last_word("open x y"), (7, "y".to_string()));
    // An escaped word reads back as itself.
    let odd = "a b'c\"d\\e";
    assert_eq!(split_arguments(&escape_word(odd)).unwrap(), vec![odd]);
}

#[test]
fn a_path_with_spaces_opens_typed_quoted_escaped_or_completed() {
    let dir = scratch("spaces");
    let spaced = dir.join("my runs");
    copy_dir(&golden(), &spaced.join("bundle one"));
    let model = dir.join("the model.json");
    let events = dir.join("the events.json");
    fs::copy(
        root().join("fixtures/one_compartment_oral.model.json"),
        &model,
    )
    .unwrap();
    fs::copy(
        root().join("fixtures/one_compartment_oral.events.json"),
        &events,
    )
    .unwrap();
    let (mut app, _terminal) = harness(Vec::new());
    // As it is on disk, spaces and all: one path, not three.
    let bundle = spaced.join("bundle one");
    assert_eq!(
        app.run_command("open", &bundle.display().to_string())
            .unwrap(),
        "opened 1 more"
    );
    assert_eq!(app.opened.len(), 1);
    assert_eq!(app.opened[0].kind_word(), "bundle");
    // A quoted model and an escaped events file are a pair.
    let argument = format!(
        "\"{}\" {}",
        model.display(),
        escape_word(&events.display().to_string())
    );
    assert_eq!(app.run_command("open", &argument).unwrap(), "opened 1 more");
    assert_eq!(app.opened[1].kind_word(), "model + events");
    // An open quote and a path that is not there are refused, and nothing is listed for them.
    let refused = app
        .run_command("open", &format!("\"{}", model.display()))
        .unwrap_err();
    assert!(refused.contains("quote is not closed"), "{refused}");
    let refused = app
        .run_command("open", &dir.join("absent.json").display().to_string())
        .unwrap_err();
    assert!(refused.contains("does not exist"), "{refused}");
    assert!(refused.contains("quotes or a backslash"), "{refused}");
    assert_eq!(app.opened.len(), 2);

    // Tab completes the path being typed: one match is filled, a directory with its slash.
    app.handle(Action::FocusPalette);
    type_text(&mut app, &format!("open {}/my", dir.display()));
    app.handle(Action::FocusNext);
    assert_eq!(
        app.palette.input,
        format!("open {}/my\\ runs/", dir.display())
    );
    assert_eq!(app.focus, Focus::Palette, "Tab stayed in the palette");
    // Several matches: what they share, and how many.
    app.palette.set(&format!("open {}/the", dir.display()));
    app.handle(Action::FocusNext);
    assert_eq!(app.palette.input, format!("open {}/the\\ ", dir.display()));
    assert!(app.status.contains("2 match"), "{}", app.status);
    assert!(app.status.contains("the events.json"), "{}", app.status);
    // Nothing matches: the input is left alone and the status says so.
    app.palette.set(&format!("open {}/zzz", dir.display()));
    app.handle(Action::FocusNext);
    assert_eq!(app.palette.input, format!("open {}/zzz", dir.display()));
    assert!(app.status.contains("nothing starts with"), "{}", app.status);
    assert_eq!(app.status_kind, StateKind::Fail);
    // A directory that does not read.
    app.palette.set(&format!("open {}/absent/x", dir.display()));
    app.handle(Action::FocusNext);
    assert!(
        app.status.contains("directory that reads"),
        "{}",
        app.status
    );
    // Tab on another command keeps its old meaning.
    app.palette.set("log");
    app.refresh_palette();
    app.handle(Action::FocusNext);
    assert_ne!(app.focus, Focus::Palette);

    let completion = complete_path(&format!("{}/the", dir.display())).unwrap();
    assert_eq!(
        completion.matches,
        vec!["the events.json", "the model.json"]
    );
    assert!(complete_path(&format!("{}/absent/x", dir.display())).is_none());
}

#[test]
fn a_key_that_cannot_act_says_why_instead_of_leaving_the_last_status() {
    let dir = scratch("stale");
    let feed = dir.join("feed.jsonl");
    fs::write(&feed, iteration(0) + &iteration(1)).unwrap();
    let (mut app, _terminal) = harness(vec![feed]);
    app.focus = Focus::Runs;
    app.set_status("an older message", StateKind::Ok);
    // A progress stream has no subjects: `n` used to leave the older message standing.
    app.handle(Action::Char('n'));
    assert!(
        app.status.starts_with("subject:"),
        "the refusal is on the status line: {}",
        app.status
    );
    assert_eq!(app.status_kind, StateKind::Fail);
    app.set_status("an older message", StateKind::Ok);
    app.handle(Action::Char('p'));
    assert_eq!(app.status_kind, StateKind::Fail);
    // Every key and every typed command is in the journal with how it ended.
    let last = app.journal.back().unwrap();
    assert_eq!(
        (last.source, last.command.as_str(), last.ok),
        ("key", "subject", false)
    );
    app.handle(Action::FocusPalette);
    type_text(&mut app, "log");
    app.handle(Action::Enter);
    let last = app.journal.back().unwrap();
    assert_eq!(
        (last.source, last.command.as_str(), last.ok),
        ("palette", "log", true)
    );
    assert_eq!(last.message, app.status);
    // The journal is bounded.
    for _ in 0..(mantra_tui::app::JOURNAL_CAPACITY + 5) {
        app.dispatch("log", "", "key");
    }
    assert_eq!(app.journal.len(), mantra_tui::app::JOURNAL_CAPACITY);
}

#[test]
fn a_reread_keeps_the_subject_the_window_the_view_and_the_record() {
    let dir = scratch("reread");
    let bundle = dir.join("bundle");
    copy_dir(&golden(), &bundle);
    let (mut app, _terminal) = harness(vec![bundle.clone()]);
    let subjects = app.subjects();
    let subject = subjects[2].clone();
    app.run_command("subject", &subject).unwrap();
    app.run_command("plot", "timeline").unwrap();
    app.run_command("window", "0 6").unwrap();
    app.focus = Focus::Events;
    app.handle(Action::Down);
    app.handle(Action::Down);
    let row = app.events_cursor;
    assert_eq!(row, 2);
    assert!(app.dispatch("refresh", "", "key"));
    assert_eq!(app.subject.as_deref(), Some(subject.as_str()));
    assert_eq!(app.view, MainView::Timeline);
    assert_eq!(app.x_window, Some((0.0, 6.0)));
    assert_eq!(app.events_cursor, row, "the strip is on the same record");
    assert_eq!(app.status, "re-read 1 paths");
    assert_eq!(app.status_kind, StateKind::Ok);
    // A change of view keeps the record under the cursor too.
    app.run_command("plot", "observations").unwrap();
    assert_eq!(app.events_cursor, row);
    assert_eq!(app.x_window, Some((0.0, 6.0)), "and the window");

    // The artifact changes on disk and loses the subject: the fallback is named.
    let events_path = bundle.join(
        app.opened[0]
            .events()
            .map(|_| "events.json")
            .expect("the golden bundle carries its events"),
    );
    let events_file = find_events(&bundle).unwrap_or(events_path);
    let text = fs::read_to_string(&events_file).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    records.retain(|r| r["subject"].as_str() != Some(subject.as_str()));
    fs::write(&events_file, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    assert!(app.dispatch("refresh", "", "key"));
    assert_eq!(app.subject, None);
    assert!(
        app.status.contains(&format!("subject {subject} is not in")),
        "{}",
        app.status
    );
    assert!(app.status.contains("every subject shown"), "{}", app.status);
    assert_eq!(app.status_kind, StateKind::Warn);
    assert_eq!(
        app.x_window,
        Some((0.0, 6.0)),
        "the window is the artifact's still"
    );

    // The artifact itself goes: the selection falls to what is there, by name.
    fs::remove_dir_all(&bundle).unwrap();
    let message = app.run_command("refresh", "").unwrap();
    assert!(message.contains("is no longer there"), "{message}");
}

/// The events document of a bundle directory, by its manifest.
fn find_events(bundle: &Path) -> Option<PathBuf> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(bundle.join("manifest.json")).ok()?).ok()?;
    let path = manifest["events"]["path"].as_str()?;
    Some(bundle.join(path))
}

#[test]
fn moving_to_another_artifact_keeps_what_it_has_and_names_what_it_has_not() {
    let dir = scratch("moved");
    let feed = dir.join("feed.jsonl");
    fs::write(&feed, iteration(0)).unwrap();
    let (mut app, _terminal) = harness(vec![golden(), golden(), feed]);
    let subject = app.subjects()[1].clone();
    app.run_command("subject", &subject).unwrap();
    app.run_command("plot", "fit").unwrap();
    app.run_command("window", "0 6").unwrap();
    app.focus = Focus::Runs;
    // The same subject and view exist in the second bundle; the window was the first one's.
    app.handle(Action::Down);
    assert_eq!(app.selected, 1);
    assert_eq!(app.subject.as_deref(), Some(subject.as_str()));
    assert_eq!(app.view, MainView::FitTrace);
    assert_eq!(app.x_window, None);
    assert_eq!(app.status, "the time window was dropped with the artifact");
    assert_eq!(app.status_kind, StateKind::Warn);
    // A progress stream has neither: the view falls to its own and the status says why.
    app.handle(Action::Down);
    assert_eq!(app.view, MainView::Monitor);
    assert_eq!(app.subject, None);
    assert!(
        app.status
            .contains(&format!("subject {subject} is not in feed.jsonl")),
        "{}",
        app.status
    );
    // Back with nothing to carry: nothing to say, and no stale message.
    app.handle(Action::Up);
    assert_eq!(app.status, "");
}

#[test]
fn the_monitor_holds_the_record_being_read_while_new_ones_arrive() {
    let dir = scratch("hold");
    let feed = dir.join("feed.jsonl");
    let mut text: String = (0..20).map(iteration).collect();
    fs::write(&feed, &text).unwrap();
    let (mut app, mut terminal) = harness(vec![feed.clone()]);
    assert_eq!(app.view, MainView::Monitor);
    app.focus = Focus::Events;
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("20 iterations"), "{shown}");
    assert_eq!(app.monitor_hold, None, "following the tail");
    // Up leaves the tail: the record reached is held by its sequence number.
    app.handle(Action::Up);
    app.handle(Action::Up);
    assert_eq!(app.monitor_hold, Some(17));
    assert!(app.status.contains("holding record 17"), "{}", app.status);
    let before = draw(&mut app, &mut terminal);
    assert!(before.contains("held - 0 new - End follows"), "{before}");
    // A record's row is found by its objective, which is its own (100 less its sequence).
    let row_of = |screen: &str, sequence: u64| {
        screen
            .lines()
            .position(|l| l.contains(&format!("obj {}.0000 ", 100 - sequence)))
    };
    let held_row =
        row_of(&before, 17).unwrap_or_else(|| panic!("record 17 is on screen: {before}"));
    // Five records arrive: the held one stays on its row and they are counted.
    for sequence in 20..25 {
        text += &iteration(sequence);
    }
    fs::write(&feed, &text).unwrap();
    app.handle(Action::Tick);
    assert!(app.dirty, "the feed moved");
    let after = draw(&mut app, &mut terminal);
    assert_eq!(app.monitor_hold, Some(17));
    assert_eq!(app.monitor_unseen(), 5);
    assert!(after.contains("held - 5 new - End follows"), "{after}");
    assert_eq!(row_of(&after, 17), Some(held_row), "{after}");
    // End follows again; the count goes.
    app.handle(Action::End);
    assert_eq!(app.monitor_hold, None);
    assert_eq!(app.monitor_unseen(), 0);
    assert_eq!(app.status, "following the tail");
    let following = draw(&mut app, &mut terminal);
    assert!(following.contains("25 iterations"), "{following}");
    // Home holds the first record; walking down to the last one follows.
    app.handle(Action::Home);
    assert_eq!(app.monitor_hold, Some(0));
    app.handle(Action::PageDown);
    app.handle(Action::Char('j'));
    app.handle(Action::Char('k'));
    app.handle(Action::PageUp);
    assert!(app.monitor_hold.is_some());
    app.handle(Action::End);
    app.handle(Action::Down);
    assert_eq!(app.monitor_hold, None);
    // A shortcut and Esc still work from the strip.
    app.handle(Action::Char('l'));
    assert!(app.log_y);
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
}

#[test]
fn a_held_record_that_leaves_the_feeds_window_is_let_go_by_name() {
    let dir = scratch("window");
    let feed = dir.join("feed.jsonl");
    let mut text: String = (0..10).map(iteration).collect();
    fs::write(&feed, &text).unwrap();
    let (mut app, _terminal) = harness(vec![feed.clone()]);
    app.focus = Focus::Events;
    app.handle(Action::Home);
    assert_eq!(app.monitor_hold, Some(0));
    // The feed's window is 2000 records: 2100 more push record 0 out of it.
    text.extend((10..2110).map(iteration));
    fs::write(&feed, &text).unwrap();
    app.handle(Action::Tick);
    assert_eq!(app.monitor_hold, None);
    assert!(
        app.status.contains("record 0 left the feed's window"),
        "{}",
        app.status
    );
    assert_eq!(app.status_kind, StateKind::Warn);
}

#[test]
fn the_help_opens_on_the_focused_panels_keys_and_what_they_act_on() {
    let (mut app, mut terminal) = harness(vec![golden()]);
    let first_help_line = |app: &App| {
        app.help_lines(100)[0]
            .spans
            .iter()
            .map(|s| s.content.to_string())
            .collect::<String>()
    };
    let panel_text = |app: &App| {
        app.panel_keys()
            .iter()
            .map(|(k, t)| format!("{k}: {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(first_help_line(&app), "This panel: palette");
    let text = panel_text(&app);
    assert!(
        text.contains("nothing runs until it is in the input"),
        "{text}"
    );
    type_text(&mut app, "plot fit");
    let text = panel_text(&app);
    assert!(text.contains("runs `plot fit`"), "{text}");
    app.palette.clear();
    type_text(&mut app, "log");
    assert!(panel_text(&app).contains("runs `log`"));
    app.palette.clear();

    app.focus = Focus::Runs;
    assert_eq!(first_help_line(&app), "This panel: runs");
    let name = app.selected_entry().unwrap().name();
    let text = panel_text(&app);
    assert!(text.contains(&format!("selected: {name}")), "{text}");
    assert!(text.contains("now: every subject"), "{text}");
    assert!(text.contains("Esc: to the palette"), "{text}");
    assert!(
        !text.contains("mark or unmark"),
        "a bundle is not a project run"
    );

    let subject = app.subjects()[0].clone();
    app.run_command("subject", &subject).unwrap();
    app.run_command("window", "0 6").unwrap();
    app.focus = Focus::Plot;
    let text = panel_text(&app);
    assert!(text.contains(&format!("subject {subject}")), "{text}");
    assert!(text.contains("the time window (window 0 .. 6"), "{text}");
    assert!(text.contains("Esc: back to every subject"), "{text}");
    app.run_command("window", "all").unwrap();
    assert!(panel_text(&app).contains("the whole range now"));

    app.focus = Focus::Events;
    let text = panel_text(&app);
    assert!(
        text.contains(&format!("select subject {subject}, the row's")),
        "{text}"
    );
    app.focus = Focus::Details;
    assert!(panel_text(&app).contains("scroll the details of"));

    // The overlay draws that section first, and the header says what is selected.
    app.help = true;
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("This panel: details"), "{shown}");
    let header = shown.lines().next().unwrap().to_string();
    assert!(
        header.contains(&format!(
            "{name} - bundle - completed - subject {subject} -"
        )),
        "{header}"
    );
}

#[test]
fn the_help_names_a_jobs_and_a_project_runs_keys_and_the_monitors_strip() {
    let dir = scratch("help-feed");
    let feed = dir.join("feed.jsonl");
    fs::write(&feed, iteration(0)).unwrap();
    let store = root().join("validation/project/fixtures/store");
    let (mut app, _terminal) = harness(vec![feed, store]);
    let panel_text = |app: &App| {
        app.panel_keys()
            .iter()
            .map(|(k, t)| format!("{k}: {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    app.focus = Focus::Events;
    assert!(panel_text(&app).contains("follow the tail again"));
    // A project run can be marked.
    app.focus = Focus::Runs;
    let run = app
        .opened
        .iter()
        .position(|e| e.project_run().is_some())
        .expect("the store has a run");
    app.selected = run;
    assert!(panel_text(&app).contains("mark or unmark"));
}

#[test]
fn an_empty_workspace_says_what_works_from_here() {
    let (mut app, mut terminal) = harness(Vec::new());
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("nothing opened"), "{shown}");
    assert!(shown.contains("open MODEL EVENTS"), "{shown}");
    assert!(shown.contains("a path with spaces takes quotes"), "{shown}");
    assert!(shown.lines().next().unwrap().contains("no artifact"));
    let text = app
        .panel_keys()
        .iter()
        .map(|(_, t)| t.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("highlighted"), "{text}");
    // A home-relative path is read from the home directory.
    let refused = app
        .run_command("open", "~/no-such-mantra-path")
        .unwrap_err();
    assert!(!refused.contains('~'), "{refused}");
}
