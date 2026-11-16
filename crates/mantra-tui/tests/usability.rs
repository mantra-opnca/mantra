//! What four cold-user walkthroughs tripped on (issue #189: fresh agents given a task and the
//! screen, no documentation; `validation/tui/README.md` "Usability" lists every finding), each
//! held here as the behaviour that answers it.

use mantra_tui::action::Action;
use mantra_tui::command::SuggestionKind;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-usability-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(app: &mut App, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.handle(Action::Char(c));
    }
}

fn typed(app: &mut App, text: &str) {
    app.handle(Action::FocusPalette);
    type_text(app, text);
    app.handle(Action::Enter);
}

fn oral_pair(dir: &Path) -> App {
    let model = dir.join("model.json");
    let events = dir.join("events.json");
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
    App::open(vec![model, events], ascii())
}

#[test]
fn the_first_key_a_new_user_presses_does_what_the_footer_says() {
    // Every walkthrough typed `?` first: the palette, focused at start, took it as text.
    let mut app = App::open(vec![], ascii());
    assert_eq!(app.focus, Focus::Palette);
    app.handle(Action::Char('?'));
    assert!(app.help, "`?` on an empty palette is the footer's help");
    assert_eq!(app.palette.input, "");
    // The help says where it is and scrolls to its end.
    let shown = draw(&mut app, 120, 20);
    assert!(shown.contains("help - lines 1"), "{shown}");
    app.handle(Action::End);
    let end = draw(&mut app, 120, 20);
    assert!(!end.contains("help - lines 1-"), "End moved: {end}");
    app.handle(Action::Escape);
    // Typed after a word, `?` is text.
    app.handle(Action::FocusPalette);
    type_text(&mut app, "search a?");
    assert_eq!(app.palette.input, "search a?");
    assert!(!app.help);
}

#[test]
fn an_unknown_word_is_refused_by_name_and_a_familiar_one_finds_the_command() {
    let mut app = App::open(vec![], ascii());
    // `save events.json` did nothing and said nothing.
    typed(&mut app, "frobnicate now");
    assert!(
        app.status.contains("no command `frobnicate`"),
        "{}",
        app.status
    );
    // `decision` found nothing; it is `decide` here, filled in, never run.
    app.palette.clear();
    app.handle(Action::FocusPalette);
    type_text(&mut app, "decision");
    let first = &app.palette.suggestions[0];
    assert_eq!(first.kind, SuggestionKind::Alias);
    assert_eq!(first.spec.id, "decide");
    let journal = app.journal.len();
    app.handle(Action::Enter);
    assert_eq!(app.palette.input, "decide ");
    assert!(app.status.contains("filled in"), "{}", app.status);
    assert_eq!(app.journal.len(), journal, "nothing ran");
    // `save` is part of three commands, and says which.
    app.palette.clear();
    type_text(&mut app, "save");
    let saves: Vec<String> = app
        .palette
        .suggestions
        .iter()
        .filter(|s| s.kind == SuggestionKind::Alias)
        .filter_map(|s| s.fill.clone())
        .collect();
    assert_eq!(saves, vec!["bind save ", "model save", "compare save "]);
    // bind's own description says first that nothing is written until `bind save`.
    let bind = mantra_tui::command::spec("bind").unwrap();
    assert!(bind.description.starts_with(
        "preview a CSV bound by its profile; nothing is written until `bind save EVENTS`"
    ));
    assert!(
        !bind.argument.unwrap().contains('|'),
        "a usage line that reads like a pipe"
    );
}

#[test]
fn a_command_run_from_the_palette_leaves_the_palette_ready_for_the_next() {
    // After `fit`, typing `set ...` went to the panel keys, silently.
    let dir = scratch("focus");
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        ascii(),
    );
    app.jobs_root = Some(dir.join("jobs"));
    typed(&mut app, "fit");
    assert_eq!(app.view, MainView::Request);
    assert_eq!(app.focus, Focus::Palette);
    type_text(&mut app, "set --max-iterations 5");
    app.handle(Action::Enter);
    assert!(
        app.status.starts_with("set --max-iterations 5"),
        "{}",
        app.status
    );
    // A command whose point is a panel still moves there.
    typed(&mut app, "runs");
    assert_eq!(app.focus, Focus::Runs);
    // The request says which result path the workspace chose and what the budget means.
    let page = app.request.as_ref().unwrap().text(false);
    assert!(page.contains("(chosen by the workspace)"), "{page}");
    assert!(page.contains("reported not converged"), "{page}");
}

#[test]
fn a_draft_is_checked_in_one_line_and_its_page_wraps_and_names_both_hashes() {
    let dir = scratch("draft");
    let mut app = oral_pair(&dir);
    typed(&mut app, "model set-parameter CL --value 3");
    // `model check` replaced the draft with a page of JSON and a temporary path.
    typed(&mut app, "model check");
    assert_eq!(app.status, "model check: the draft compiles, no notices");
    assert!(matches!(app.view, MainView::Model(_)));
    let page = draw(&mut app, 100, 40);
    assert!(page.contains("MODEL DRAFT"), "{page}");
    // Its hint was cut at the panel's edge: it wraps now.
    assert!(page.contains("`model revert` all of"), "{page}");
    // The details pane said a hash with nothing to say whose.
    let details = mantra_tui::views::details::lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(details.contains("(the file as read)"), "{details}");
    assert!(details.contains("draft hash"), "{details}");
    // The undo and the save say what they did, in the right number.
    typed(&mut app, "model undo");
    assert!(
        app.status.starts_with("undid the last edit"),
        "{}",
        app.status
    );
    assert!(
        app.status.ends_with("0 edits left in the draft"),
        "{}",
        app.status
    );
    typed(&mut app, "model set-parameter CL --value 3");
    typed(&mut app, "model save");
    assert!(app.status.starts_with("saved 1 edit to"), "{}", app.status);
    assert!(app.status.contains("layout may differ"), "{}", app.status);
}

#[test]
fn the_details_pane_says_there_is_more_below_and_names_what_each_block_follows() {
    let mut app = App::open(
        vec![
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/all_states.csv"),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/all_states.binding.json"),
        ],
        ascii(),
    );
    app.focus = Focus::Events;
    app.handle(Action::Down);
    let shown = draw(&mut app, 140, 30);
    assert!(shown.contains("more (Tab here, then down)"), "{shown}");
    let details = mantra_tui::views::details::lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>();
    let at = |text: &str| {
        details
            .iter()
            .position(|l| l.contains(text))
            .unwrap_or(usize::MAX)
    };
    // The counts come before the selected record, which says it is the table's.
    assert!(
        at("source rows") < at("SELECTED RECORD (EVENT TABLE)"),
        "{details:#?}"
    );
    assert!(at("PLOT CURSOR") < usize::MAX, "{details:#?}");
    assert!(details
        .iter()
        .any(|l| l.contains("counted from 0 after the header")));
    assert!(details
        .iter()
        .any(|l| l.contains("why canonical records outnumber source rows")));
}

#[test]
fn a_comparison_says_what_commensurate_is_about_and_where_a_decision_went() {
    let dir = scratch("compare");
    let store = dir.join("store");
    copy_dir(&root().join("validation/project/fixtures/store"), &store);
    let mut app = App::open(vec![store.clone()], ascii());
    for attempt in ["import-20261017-120000-0001", "import-20261017-120000-0002"] {
        let index = app
            .opened
            .iter()
            .position(|e| e.project_run().is_some_and(|(_, a)| a == attempt))
            .unwrap();
        app.selected = index;
        assert!(app.dispatch("mark", "", "key"));
    }
    assert!(app.dispatch("compare", "", "key"), "{}", app.status);
    let inspector = mantra_tui::views::compare::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        inspector.contains("it says nothing of convergence"),
        "{inspector}"
    );
    assert!(
        inspector.contains("A fit") && inspector.contains("converged"),
        "{inspector}"
    );
    assert!(
        inspector.contains("B fit") && inspector.contains("not converged"),
        "{inspector}"
    );
    assert!(
        inspector.contains("weigh its estimates with that"),
        "{inspector}"
    );
    assert!(
        inspector.contains("1 decision(s) already in this project"),
        "{inspector}"
    );
    // The names fit: no covariance cell is cut to the same stem as another.
    let shown = draw(&mut app, 160, 50);
    assert!(shown.contains("omega_covariance"), "{shown}");
    // A decision says where it went and that the comparison was recorded with it.
    assert!(app.dispatch("decide", "A it converged", "palette"));
    assert!(
        app.status.starts_with("decision recorded in the project ("),
        "{}",
        app.status
    );
    assert!(
        app.status.contains("(the comparison was recorded with it)"),
        "{}",
        app.status
    );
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

#[test]
fn a_finished_fit_says_whether_it_converged_and_its_result_opens_from_the_job() {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(exe.is_file(), "{} is not built", exe.display());
    let dir = scratch("result");
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        ascii(),
    );
    app.jobs_root = Some(dir.join("jobs"));
    app.mantra = Ok(exe);
    typed(&mut app, "fit --max-iterations 2");
    let result = app.request.as_ref().unwrap().destination.path.clone();
    typed(&mut app, "submit");
    assert_eq!(app.view, MainView::Monitor);
    // Opening the printed path too early is said to be the job's, not missing.
    let early = app.run_command("open", &result.display().to_string());
    if let Err(said) = early {
        assert!(said.contains("which has not written it"), "{said}");
    }
    let start = Instant::now();
    while !matches!(
        app.selected_entry().unwrap().status_word().as_str(),
        "completed" | "partial" | "failed"
    ) {
        app.handle(Action::Tick);
        assert!(start.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(50));
    }
    let inspector = mantra_tui::views::monitor::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        inspector.contains("fit not converged after 2 iteration(s) of a budget of 2"),
        "{inspector}"
    );
    assert!(inspector.contains("`result` opens it"), "{inspector}");
    assert!(app.dispatch("result", "", "palette"), "{}", app.status);
    assert_eq!(app.selected_entry().unwrap().kind_word(), "bundle");
}

#[test]
fn a_jobs_root_not_made_yet_is_not_an_invalid_artifact() {
    let dir = scratch("jobsroot");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_mantra-ui"))
        .args([
            "--headless",
            "120x30",
            "--theme",
            "none",
            "--jobs-root",
            dir.join("not-yet").to_str().unwrap(),
            "--dump",
        ])
        .output()
        .unwrap();
    let screen = String::from_utf8_lossy(&output.stdout);
    assert!(!screen.contains("invalid"), "{screen}");
    assert!(screen.contains("nothing opened"), "{screen}");
}
