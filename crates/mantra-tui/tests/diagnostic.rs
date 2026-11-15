//! The diagnostic record (issue #189): a confusing sequence is reported as state by identity
//! and commands with their outcomes, withholds what is private unless asked, and in its full
//! form replays to the same screen.

use mantra_api::project::fixtures::STORE_FIXTURE;
use mantra_tui::action::Action;
use mantra_tui::diagnostic::{self, base64, osc52, parse_script, redact, SCHEMA_VERSION};
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn open() -> App {
    let mut app = App::open(
        vec![
            root().join("validation/run-bundle/golden_bundle"),
            root().join(STORE_FIXTURE),
        ],
        ascii(),
    );
    app.handle(Action::Resize(150, 45));
    app
}

fn type_command(app: &mut App, text: &str) {
    app.handle(Action::FocusPalette);
    app.handle(Action::Paste(text.to_string()));
    app.handle(Action::Enter);
}

/// A sequence with a subject selected, a refused key, a comparison and a changed candidate.
fn confusing_sequence(app: &mut App) -> String {
    let subject = app.subjects()[1].clone();
    type_command(app, &format!("subject {subject}"));
    type_command(app, "window 0 6");
    app.handle(Action::FocusNext);
    app.handle(Action::Down);
    app.handle(Action::Char('m'));
    app.handle(Action::Down);
    app.handle(Action::Char('m'));
    app.handle(Action::Down);
    app.handle(Action::Down);
    app.handle(Action::Char('m'));
    app.handle(Action::Char('C'));
    app.handle(Action::Char('b'));
    app.handle(Action::Char('N'));
    subject
}

#[test]
fn the_record_names_the_state_and_withholds_paths_subjects_and_typed_text() {
    let mut app = open();
    let subject = confusing_sequence(&mut app);
    let record = diagnostic::record(&app, false);
    assert_eq!(record["schema_version"], SCHEMA_VERSION);
    assert_eq!(record["full"], false);
    assert_eq!(record["terminal"]["columns"], 150);
    assert_eq!(record["terminal"]["color"], "none");
    assert_eq!(record["focus"], app.focus.word());
    assert_eq!(record["view"], "compare: estimates");
    // The pair, by identity, with every candidate's standing.
    let comparison = &record["comparison"];
    assert_eq!(comparison["reference"], "import-20261017-120000-0001");
    assert_eq!(comparison["candidate"], "import-20261017-120000-0004");
    assert_eq!(comparison["candidate_letter"], "C");
    assert_eq!(comparison["shown"], true);
    assert_eq!(comparison["candidates"].as_array().unwrap().len(), 3);
    assert_eq!(record["marks"].as_array().unwrap().len(), 3);
    // The artifacts by kind, name and identity; the selected one flagged.
    let artifacts = record["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 5);
    assert_eq!(artifacts[0]["kind"], "bundle");
    assert!(artifacts[0]["identity"]["model_semantic_hash"].is_string());
    assert_eq!(artifacts[0]["identity"]["verified"], true);
    assert_eq!(artifacts[4]["selected"], true);
    assert_eq!(artifacts[4]["attempt"], "import-20261017-120000-0004");
    // The commands with how each ended, and the latest refusal by name.
    let commands = record["commands"].as_array().unwrap();
    let ran: Vec<(String, bool)> = commands
        .iter()
        .map(|c| {
            (
                c["command"].as_str().unwrap().to_string(),
                c["ok"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(ran.first().unwrap(), &("subject".to_string(), true));
    assert_eq!(ran.last().unwrap(), &("replicate".to_string(), false));
    assert_eq!(record["latest_error"]["command"], "replicate");
    assert_eq!(record["latest_error"]["source"], "key");
    assert_eq!(record["status"]["kind"], "fail");
    assert_eq!(
        record["selection"]["time_window"],
        Value::Null,
        "dropped with the artifact"
    );
    assert_eq!(record["selection"]["subject"], "<subject>");

    // Nothing private: no directory, no subject id, no typed text, no script.
    let text = diagnostic::text(&app, false);
    let home = root().canonicalize().unwrap();
    assert!(!text.contains(&home.display().to_string()), "{text}");
    assert!(!text.contains("validation/"), "{text}");
    assert!(
        !text.contains(&subject),
        "the subject id is withheld: {text}"
    );
    assert_eq!(record["script"], Value::Null);
    assert!(record["script_note"]
        .as_str()
        .unwrap()
        .contains("report --full"));
    assert_eq!(commands[0]["argument"], "<subject>");
    assert_eq!(commands[0]["message"], "subject <subject>");

    // The full form includes them.
    let full = diagnostic::record(&app, true);
    assert_eq!(full["selection"]["subject"], subject.as_str());
    assert_eq!(full["commands"][0]["argument"], subject.as_str());
    assert!(full["artifacts"][0]["path"]
        .as_str()
        .unwrap()
        .contains("golden_bundle"));
    assert!(full["script"]
        .as_str()
        .unwrap()
        .contains(&format!("type:subject {subject}")));
}

#[test]
fn the_full_record_replays_to_the_same_focus_view_pair_and_status() {
    let mut app = open();
    confusing_sequence(&mut app);
    let record = diagnostic::record(&app, true);
    let actions = parse_script(record["script"].as_str().unwrap()).unwrap();
    assert_eq!(actions.len() as u64, record["actions"].as_u64().unwrap());
    // An agent with the same artifacts and the script reaches the reported state.
    let mut replay = App::open(
        vec![
            root().join("validation/run-bundle/golden_bundle"),
            root().join(STORE_FIXTURE),
        ],
        ascii(),
    );
    for action in actions {
        replay.handle(action);
    }
    let replayed = diagnostic::record(&replay, true);
    for field in [
        "focus",
        "view",
        "selection",
        "marks",
        "status",
        "latest_error",
        "commands",
    ] {
        assert_eq!(replayed[field], record[field], "{field}");
    }
    for field in [
        "reference",
        "candidate",
        "candidate_letter",
        "pair",
        "ranking",
        "uncertainty",
    ] {
        assert_eq!(
            replayed["comparison"][field], record["comparison"][field],
            "{field}"
        );
    }
    assert!(parse_script("tab,sideways")
        .unwrap_err()
        .contains("`sideways` is not an action"));
}

#[test]
fn the_overlay_shows_what_will_be_written_and_report_path_writes_it() {
    let mut app = open();
    let mut terminal = Terminal::new(TestBackend::new(150, 45)).unwrap();
    confusing_sequence(&mut app);
    type_command(&mut app, "report");
    assert!(app.report.is_some());
    assert!(
        app.status.contains("this is what `report PATH` writes"),
        "{}",
        app.status
    );
    terminal.draw(|frame| app.render(frame)).unwrap();
    let shown = screen_lines(terminal.backend().buffer()).join("\n");
    assert!(
        shown.contains("diagnostic record - y copy - f full form - Esc closes"),
        "{shown}"
    );
    assert!(
        shown.contains("\"schema_version\": \"mantra.ui-diagnostic/v1alpha1\""),
        "{shown}"
    );
    // The text is the record, key for key, in reading order.
    let text = app.report.as_ref().unwrap().0.clone();
    // It parses as the record taken when the command ran: the state then, the refusal that
    // was on the status line, and the commands before `report` itself.
    let parsed: Value = serde_json::from_str(&text).unwrap();
    let now = diagnostic::record(&app, false);
    for field in [
        "view",
        "focus",
        "comparison",
        "selection",
        "artifacts",
        "latest_error",
    ] {
        assert!(parsed[field] == now[field], "{field} differs");
    }
    assert_eq!(parsed["status"]["kind"], "fail");
    assert_eq!(
        parsed["commands"].as_array().unwrap().len() + 1,
        now["commands"].as_array().unwrap().len()
    );
    assert!(text.find("\"latest_error\"").unwrap() < text.find("\"artifacts\"").unwrap());
    // The overlay takes the keys: it scrolls, and the workspace under it does not move.
    let (focus, selected) = (app.focus, app.selected);
    app.handle(Action::Down);
    app.handle(Action::Char('j'));
    app.handle(Action::PageDown);
    assert!(app.report.as_ref().unwrap().2 > 2);
    app.handle(Action::Up);
    app.handle(Action::Char('k'));
    app.handle(Action::PageUp);
    app.handle(Action::Home);
    app.handle(Action::Left);
    assert_eq!(app.report.as_ref().unwrap().2, 0);
    assert_eq!((app.focus, app.selected), (focus, selected));
    // `f` is the full form and back; `y` hands the text to the terminal's clipboard.
    app.handle(Action::Char('f'));
    assert!(app.report.as_ref().unwrap().1);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let shown = screen_lines(terminal.backend().buffer()).join("\n");
    assert!(
        shown.contains("diagnostic record (full) - y copy - f redacted form"),
        "{shown}"
    );
    app.handle(Action::Char('f'));
    assert!(!app.report.as_ref().unwrap().1);
    app.handle(Action::Char('y'));
    let copied = app
        .clipboard
        .take()
        .expect("the record is on its way to the clipboard");
    assert_eq!(copied, app.report.as_ref().unwrap().0);
    assert!(app.status.contains("OSC 52"), "{}", app.status);
    app.handle(Action::Escape);
    assert!(app.report.is_none());

    // Written: the same record, and the status says where and in which form.
    let dir = std::env::temp_dir().join(format!("mantra-tui-report-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("with space")).unwrap();
    let path = dir.join("with space/report.json");
    let status = app
        .run_command("report", &format!("--full \"{}\"", path.display()))
        .unwrap();
    assert!(
        status.contains("wrote the diagnostic record to"),
        "{status}"
    );
    assert!(status.contains("full:"), "{status}");
    let written: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(written["schema_version"], SCHEMA_VERSION);
    assert_eq!(written["full"], true);
    let redacted = dir.join("redacted.json");
    let status = app
        .run_command("report", &redacted.display().to_string())
        .unwrap();
    assert!(
        status.contains("subject ids and typed text withheld"),
        "{status}"
    );
    for (argument, expect) in [
        ("a b", "at most one PATH"),
        ("\"open", "quote is not closed"),
        (
            &dir.join("absent/x.json").display().to_string() as &str,
            "write",
        ),
    ] {
        let refused = app.run_command("report", argument).unwrap_err();
        assert!(refused.contains(expect), "{argument}: {refused}");
    }
    // Enter and q close it too; a quit under it still quits.
    app.run_command("report", "").unwrap();
    app.handle(Action::Enter);
    assert!(app.report.is_none());
    app.run_command("report", "--full").unwrap();
    app.handle(Action::Quit);
    assert!(app.quit);
}

#[test]
fn a_script_is_refused_by_name_where_the_actions_cannot_be_written_as_one() {
    let mut app = open();
    app.focus = Focus::Palette;
    app.handle(Action::Char(','));
    let record = diagnostic::record(&app, true);
    assert_eq!(record["script"], Value::Null);
    assert!(record["script_note"]
        .as_str()
        .unwrap()
        .contains("has no script form"));
    let mut app = open();
    app.handle(Action::Paste("a,b".into()));
    assert!(diagnostic::script(&app)
        .unwrap_err()
        .contains("has no script form"));
    // Past the bound the front is dropped and the script says so.
    let mut app = open();
    for _ in 0..(mantra_tui::app::ACTIONS_CAPACITY + 3) {
        app.handle(Action::Down);
    }
    assert_eq!(app.actions.len(), mantra_tui::app::ACTIONS_CAPACITY);
    assert!(diagnostic::script(&app)
        .unwrap_err()
        .contains("the first 4 actions"));
    // Every action round-trips through its script form; ticks are never recorded.
    for action in [
        Action::Quit,
        Action::FocusNext,
        Action::FocusPrev,
        Action::FocusPalette,
        Action::Up,
        Action::Down,
        Action::Left,
        Action::Right,
        Action::PageUp,
        Action::PageDown,
        Action::Home,
        Action::End,
        Action::Enter,
        Action::Escape,
        Action::Backspace,
        Action::Delete,
        Action::Tick,
        Action::Char('x'),
        Action::Paste("open a b".into()),
        Action::Resize(80, 24),
    ] {
        assert_eq!(Action::parse(&action.script().unwrap()), Some(action));
    }
    let mut app = open();
    let before = app.actions.len();
    app.handle(Action::Tick);
    assert_eq!(app.actions.len(), before);
}

#[test]
fn redaction_and_the_clipboard_sequence_are_exact() {
    let subjects: BTreeSet<String> = ["12".to_string(), "simple-01".to_string()].into();
    assert_eq!(
        redact(
            "opened /home/me/study/run.json; re-read 12 paths",
            &subjects
        ),
        "opened run.json; re-read 12 paths",
        "a path is its file name, and a number that is not after `subject` stays"
    );
    assert_eq!(
        redact(
            "subject 12 is not in `a/b/`: every subject shown",
            &subjects
        ),
        "subject <subject> is not in `b`: every subject shown"
    );
    assert_eq!(
        redact("subject: `99` is not one of the 8 subjects", &subjects),
        "subject: `99` is not one of the 8 subjects"
    );
    assert_eq!(redact("a / b", &subjects), "a / b");
    assert_eq!(base64(b""), "");
    assert_eq!(base64(b"f"), "Zg==");
    assert_eq!(base64(b"fo"), "Zm8=");
    assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    assert_eq!(osc52("hi"), "\x1b]52;c;aGk=\x07");
}

#[test]
fn a_directory_whose_name_holds_a_space_is_withheld_whole() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-private-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let bundle = dir.join("secret study").join("bundle");
    std::fs::create_dir_all(&bundle).unwrap();
    for entry in std::fs::read_dir(root().join("validation/run-bundle/golden_bundle"))
        .unwrap()
        .flatten()
    {
        if entry.path().is_file() {
            std::fs::copy(entry.path(), bundle.join(entry.file_name())).unwrap();
        }
    }
    let mut app = App::open(vec![bundle.clone()], ascii());
    // A refusal that prints the whole path.
    assert!(!app.dispatch("jobs", &bundle.display().to_string(), "key"));
    assert!(app.status.contains("secret study"), "{}", app.status);
    let text = diagnostic::text(&app, false);
    assert!(!text.contains("secret"), "{text}");
    assert!(!text.contains("study"), "{text}");
    assert!(text.contains("is already opened"), "{text}");
    assert!(diagnostic::text(&app, true).contains("secret study"));
}
