//! Authoring on a draft (issue #189, Stage 5; the 11 November workflow comment, section 3): a
//! model is edited by the CLI's own `mantra model` leaves on an in-memory draft, each edit
//! shown with its operations, diff, compile status and hash before anything is written; the
//! file changes only on an explicit, atomic save that refuses a file changed under it.

use mantra_tui::action::Action;
use mantra_tui::app::ModelView;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::Value;
use std::fs;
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

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-authoring-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

const FIXTURE: &str = "fixtures/one_compartment_oral.model.json";

fn fixture_copy(dir: &Path) -> PathBuf {
    let path = dir.join("oral.model.json");
    fs::copy(root().join(FIXTURE), &path).unwrap();
    path
}

fn semantic_hash(path: &Path) -> String {
    mantra_api::model::load_model_package(&fs::read(path).unwrap())
        .unwrap()
        .package
        .semantic_hash()
        .unwrap()
}

/// What the CLI prints for `mantra model ARGS...`.
fn cli(args: &[&str]) -> Value {
    let words: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    serde_json::from_str(&mantra_tui::draft::run_model_leaf(&words).unwrap()).unwrap()
}

#[test]
fn a_committed_fixture_is_rebuilt_from_nothing_through_the_palette_to_its_semantic_hash() {
    // The commands are the committed authoring study's own, for this fixture: the CLI's leaves
    // between `model new` and `model check`, the model path left out.
    let report: Value = serde_json::from_slice(
        &fs::read(root().join("validation/model_authoring/reports/model_authoring.json")).unwrap(),
    )
    .unwrap();
    let study = report["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["fixture"] == FIXTURE)
        .expect("the study rebuilds this fixture");
    let scratch_path = "'$SCRATCH/one_compartment_oral.rebuilt.model.json'";
    let edits: Vec<String> = study["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_string())
        .filter(|c| c.contains(scratch_path))
        .filter(|c| {
            !["new", "check", "show"]
                .iter()
                .any(|leaf| c.starts_with(&format!("mantra model {leaf} ")))
        })
        .map(|c| {
            c.trim_start_matches("mantra ")
                .replace(&format!("{scratch_path} "), "")
        })
        .collect();
    assert!(edits.len() >= 14, "{edits:?}");

    let dir = scratch("rebuild");
    let path = dir.join("rebuilt.model.json");
    let mut app = App::open(Vec::new(), ascii());
    let mut terminal = Terminal::new(TestBackend::new(170, 60)).unwrap();
    // `model new` writes the empty model and opens it: it loads and does not compile yet.
    let status = app
        .run_command(
            "model",
            &format!("new {} --id oral-one-compartment", path.display()),
        )
        .unwrap();
    assert!(
        status.starts_with("model new: wrote and opened"),
        "{status}"
    );
    assert!(matches!(app.selected_entry(), Some(Opened::Model(m)) if m.compile_error.is_some()));
    let empty = fs::read(&path).unwrap();

    // Each edit is typed in the palette, as a user types it.
    for (index, edit) in edits.iter().enumerate() {
        app.handle(Action::FocusPalette);
        app.handle(Action::Paste(edit.clone()));
        app.handle(Action::Enter);
        assert_eq!(app.status_kind, StateKind::Ok, "{edit}: {}", app.status);
        assert_eq!(app.palette.input, "", "the palette is cleared after {edit}");
        assert_eq!(app.view, MainView::Model(ModelView::Draft));
        let draft = app.draft().expect("the edit started or extended the draft");
        assert_eq!(draft.steps.len(), index + 1);
        assert_eq!(
            fs::read(&path).unwrap(),
            empty,
            "no edit touches the file: {edit}"
        );
        // An incomplete model is an in-progress draft, named so with the compiler's reason.
        if index + 1 < edits.len() {
            assert!(
                app.status.contains("does not compile yet"),
                "{edit}: {}",
                app.status
            );
            assert!(draft.entry.compile_error.is_some());
        }
    }
    let committed = semantic_hash(&root().join(FIXTURE));
    let draft = app.draft().unwrap();
    assert!(
        draft.entry.compile_error.is_none(),
        "the last edit completes the model"
    );
    assert_eq!(
        draft.entry.model_semantic_hash.as_deref(),
        Some(committed.as_str())
    );
    assert!(app.status.contains("the draft compiles"), "{}", app.status);
    // The last edit's report is the CLI's own, and carries the same hash.
    let last = draft.steps.last().unwrap();
    assert_eq!(last.report["semantic_hash"], committed.as_str());
    assert_eq!(last.report["compiles"], true);
    assert!(last.report["operations"]
        .as_array()
        .is_some_and(|o| !o.is_empty()));
    // The draft page shows the edits, and the listing is the draft's.
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains(&format!(
            "draft of rebuilt.model.json: {} edits not saved",
            edits.len()
        )),
        "{shown}"
    );
    assert!(shown.contains("compiles: yes"), "{shown}");
    assert!(
        shown.contains(&format!("draft: {} edits, compiles", edits.len())),
        "{shown}"
    );
    app.run_command("model", "listing").unwrap();
    let listing = mantra_tui::views::model::text(&app, ModelView::Listing, 100).unwrap();
    let fixture_listing = mantra_api::authoring::render::render(
        &mantra_api::model::load_model_package(&fs::read(root().join(FIXTURE)).unwrap())
            .unwrap()
            .package,
    );
    assert_eq!(
        listing, fixture_listing,
        "`show` of the draft is `show` of the fixture"
    );
    assert!(app.run_command("model", "map").unwrap().contains("nodes"));

    // Save is explicit: the file is the draft, the draft is gone, the entry is read again.
    let status = app.run_command("model", "save").unwrap();
    assert!(
        status.starts_with(&format!("saved {} edits to", edits.len())),
        "{status}"
    );
    assert!(status.contains("compiles, semantic hash"), "{status}");
    assert!(app.draft().is_none());
    assert_eq!(semantic_hash(&path), committed);
    assert!(matches!(app.selected_entry(), Some(Opened::Model(m)) if m.compile_error.is_none()));
}

#[test]
fn an_edit_is_the_clis_edit_and_undo_revert_and_dry_run_leave_what_they_should() {
    let dir = scratch("parity");
    let path = fixture_copy(&dir);
    let original = fs::read(&path).unwrap();
    let mut app = App::open(vec![path.clone()], ascii());
    let mut terminal = Terminal::new(TestBackend::new(170, 50)).unwrap();

    // A dry run reports and starts nothing.
    let status = app
        .run_command("model", "set-parameter CL --value 5 --dry-run")
        .unwrap();
    assert!(
        status.contains("--dry-run") && status.contains("the draft is unchanged"),
        "{status}"
    );
    assert_eq!(app.draft().map(|d| d.steps.len()), Some(0));

    let status = app
        .run_command("model", "set-parameter CL --value 5")
        .unwrap();
    assert!(status.contains("1 operations, 1 changes"), "{status}");
    assert!(status.contains("1 edits not saved"), "{status}");
    // The CLI, given the same leaf on a copy of the file, prints the same operations, diff,
    // compile report and hash.
    let copy = dir.join("cli.model.json");
    fs::copy(&path, &copy).unwrap();
    let expected = cli(&[
        "set-parameter",
        copy.to_str().unwrap(),
        "CL",
        "--value",
        "5",
    ]);
    let report = &app.draft().unwrap().steps[0].report;
    for field in [
        "operations",
        "diff",
        "compiles",
        "compile_error",
        "semantic_hash",
        "scientific_model",
    ] {
        assert_eq!(report[field], expected[field], "{field}");
    }
    assert_eq!(
        app.draft().unwrap().current,
        fs::read(&copy).unwrap(),
        "and the same bytes"
    );
    assert_eq!(fs::read(&path).unwrap(), original);

    // A rename and an expression on top; the page lists all three and the diff from the file.
    app.run_command("model", "rename --class parameter Ka KA")
        .unwrap();
    app.run_command(
        "model",
        "set-expression CL_i --expression \"CL * exp(ETA_CL) * 1.0\"",
    )
    .unwrap();
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("1. set-parameter CL --value 5"), "{shown}");
    assert!(
        shown.contains("2. rename --class parameter Ka KA"),
        "{shown}"
    );
    assert!(shown.contains("3. set-expression CL_i"), "{shown}");
    assert!(
        shown.contains("scientific_model.parameters[id=CL].value: 4.0 -> 5.0"),
        "{shown}"
    );
    assert!(shown.contains("draft: 3 edits, compiles"), "{shown}");
    // The details pane says it shows the file, not the draft.
    assert!(shown.contains("editing"), "{shown}");
    assert_eq!(
        app.draft_word().as_deref(),
        Some("draft: 3 edits, compiles")
    );

    // Undo takes one back, exactly; revert the rest.
    let after_two = {
        let status = app.run_command("model", "undo").unwrap();
        assert!(
            status.starts_with("undid the last edit, `model set-expression CL_i"),
            "{status}"
        );
        assert!(status.contains("2 edits left"), "{status}");
        app.draft().unwrap().current.clone()
    };
    let second = dir.join("two.model.json");
    fs::copy(&copy, &second).unwrap();
    cli(&[
        "rename",
        second.to_str().unwrap(),
        "--class",
        "parameter",
        "Ka",
        "KA",
    ]);
    assert_eq!(after_two, fs::read(&second).unwrap());
    assert_eq!(
        app.run_command("model", "revert").unwrap(),
        "reverted 2 edits: the draft is the file as read"
    );
    assert_eq!(app.draft().unwrap().current, original);
    assert!(app
        .run_command("model", "undo")
        .unwrap_err()
        .contains("nothing to undo"));
    let page = app.draft_text();
    assert!(
        page.contains("none: the draft is the file as read"),
        "{page}"
    );
    assert!(page.contains("(0 changes)"), "{page}");
    assert_eq!(
        fs::read(&path).unwrap(),
        original,
        "nothing was ever written"
    );

    // `check` reports on the draft; `kinds` and `templates` are the CLI's own pages.
    app.run_command("model", "set-parameter CL --value 6")
        .unwrap();
    // On a draft, `check` says it in one line and keeps the draft page (a cold-user walkthrough
    // lost the draft to a page of JSON); the CLI's full report is `model output`.
    let status = app.run_command("model", "check").unwrap();
    assert_eq!(status, "model check: the draft compiles, no notices");
    assert_eq!(app.view, MainView::Model(ModelView::Draft));
    app.run_command("model", "output").unwrap();
    assert_eq!(app.view, MainView::Model(ModelView::Output));
    assert!(
        app.model_output.contains("\"compiles\": true"),
        "{}",
        app.model_output
    );
    assert_eq!(
        app.draft().unwrap().steps.len(),
        1,
        "a check is not an edit"
    );
    app.run_command("model", "kinds").unwrap();
    assert!(
        app.model_output.contains("one_compartment_linear"),
        "{}",
        app.model_output
    );
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("MODEL OUTPUT"), "{shown}");
    app.run_command("model", "templates").unwrap();
    assert!(!app.model_output.is_empty());
    // The status, the review and `explain` (issue #336) are the CLI's leaves too: read on the
    // draft, as text, and never an edit.
    let said = app.run_command("model", "status").unwrap();
    assert_eq!(
        said,
        "model status: what `mantra model status` says of the draft"
    );
    assert_eq!(app.model_output.trim(), "model: compiles");
    app.run_command("model", "review").unwrap();
    assert!(
        app.model_output.contains("An audit aid")
            && app.model_output.contains("mapping: exponential"),
        "{}",
        app.model_output
    );
    // The draft's CL is the edited 6, not the file's value: the review read the draft.
    app.run_command("model", "review --format json").unwrap();
    let review: serde_json::Value = serde_json::from_str(&app.model_output).unwrap();
    let cl = review["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap();
    assert_eq!(cl["value"], 6.0);
    app.run_command("model", "explain likelihood combined_normal")
        .unwrap();
    assert!(
        app.model_output.contains("scale: sd"),
        "{}",
        app.model_output
    );
    assert_eq!(
        app.draft().unwrap().steps.len(),
        1,
        "reading is not an edit"
    );
    app.run_command("model", "draft").unwrap();
    assert_eq!(app.view, MainView::Model(ModelView::Draft));
    app.run_command("model", "diff").unwrap();
    // A check of a file with no draft is the CLI's check of the file.
    app.run_command("model", "revert").unwrap();
    app.run_command("model", "reload").unwrap();
    assert!(app.draft().is_none());
    app.run_command("model", "check").unwrap();
    assert!(
        app.model_output.contains("\"compiles\": true"),
        "{}",
        app.model_output
    );
}

#[test]
fn a_refused_edit_changes_nothing_and_a_parse_error_puts_the_cursor_on_its_column() {
    let dir = scratch("refused");
    let path = fixture_copy(&dir);
    let original = fs::read(&path).unwrap();
    let mut app = App::open(vec![path.clone()], ascii());
    // The expression is missing its closing parenthesis: the column after its last character.
    let typed = "model set-expression CL_i --expression \"2 * CL * exp(ETA_CL\"";
    app.handle(Action::FocusPalette);
    app.handle(Action::Paste(typed.to_string()));
    app.handle(Action::Enter);
    assert_eq!(app.status_kind, StateKind::Fail);
    assert!(app.status.contains("column 20"), "{}", app.status);
    assert!(
        !app.status.contains("mantra-ui-draft"),
        "the working copy is not named: {}",
        app.status
    );
    assert_eq!(
        app.palette.input, typed,
        "the text stays for the correction"
    );
    let expression_start = typed.find("2 * CL").unwrap();
    assert_eq!(app.palette.cursor, expression_start + 19);
    assert!(
        app.draft().is_none(),
        "a refused first edit starts no draft"
    );
    assert_eq!(app.focus, Focus::Palette);
    // The correction typed at the cursor completes the expression.
    app.handle(Action::Char(')'));
    app.handle(Action::Enter);
    assert_eq!(app.status_kind, StateKind::Ok, "{}", app.status);
    assert_eq!(app.draft().unwrap().steps.len(), 1);
    let before = app.draft().unwrap().current.clone();

    // Refusals with a draft in hand leave it byte for byte.
    for (argument, expect) in [
        ("set-parameter NOPE --value 1", "NOPE"),
        (
            "set-parameter CL --value 5 --output elsewhere.json",
            "`model save [PATH]` writes the draft",
        ),
        ("set-parameter CL", ""),
        ("no-such-leaf CL", "no-such-leaf"),
        ("set-parameter \"CL", "quote is not closed"),
        ("save a b", "at most one PATH"),
    ] {
        let refused = app.run_command("model", argument).unwrap_err();
        assert!(refused.contains(expect), "model {argument}: {refused}");
        assert_eq!(app.draft().unwrap().current, before, "model {argument}");
        assert_eq!(app.draft().unwrap().steps.len(), 1);
    }
    assert_eq!(fs::read(&path).unwrap(), original);
    // A rename that would collide is refused by the classifier, in its words.
    let refused = app
        .run_command("model", "rename --class parameter CL V")
        .unwrap_err();
    assert!(refused.starts_with("model rename:"), "{refused}");

    // What cannot be edited says why.
    let golden = root().join("validation/run-bundle/golden_bundle");
    let mut app = App::open(vec![golden], ascii());
    for leaf in [
        "set-parameter CL --value 5",
        "undo",
        "revert",
        "save",
        "reload",
        "draft",
        "check",
    ] {
        let refused = app.run_command("model", leaf).unwrap_err();
        assert!(
            refused.contains("is a run's record and is not edited"),
            "model {leaf}: {refused}"
        );
    }
    let mut empty = App::open(Vec::new(), ascii());
    assert!(empty
        .run_command("model", "undo")
        .unwrap_err()
        .contains("nothing is opened"));
    assert!(empty
        .run_command("model", "")
        .unwrap_err()
        .contains("`model new PATH` starts a model"));
    assert!(empty.run_command("model", "new").is_err());
    assert_eq!(empty.draft_text().split(':').next(), Some("no draft"));
    let dir2 = scratch("fit");
    let fit = dir2.join("fit.json");
    fs::write(
        &fit,
        r#"{"iterations":[],"objective":1.0,"converged":true}"#,
    )
    .unwrap();
    let mut fit_app = App::open(vec![fit], ascii());
    if matches!(fit_app.selected_entry(), Some(Opened::FitOutput(_))) {
        let refused = fit_app.run_command("model", "undo").unwrap_err();
        assert!(
            refused.contains("(fit output) carries no model package"),
            "{refused}"
        );
    }
    // With no draft: undo, revert and save say so.
    let mut app = App::open(vec![path], ascii());
    for leaf in ["undo", "revert", "save"] {
        assert!(
            app.run_command("model", leaf)
                .unwrap_err()
                .contains("no draft"),
            "{leaf}"
        );
    }
}

#[test]
fn save_is_atomic_refuses_a_file_changed_under_the_draft_and_writes_elsewhere_only_where_free() {
    let dir = scratch("save");
    let path = fixture_copy(&dir);
    let original = fs::read(&path).unwrap();
    let events = root().join("fixtures/one_compartment_oral.events.json");
    // A model opened with its events is edited the same way; its plots stay the file's.
    let mut app = App::open(vec![path.clone(), events], ascii());
    assert_eq!(app.selected_entry().unwrap().kind_word(), "model + events");
    app.run_command("model", "set-parameter CL --value 5")
        .unwrap();
    app.run_command("model", "set-parameter V --value 25")
        .unwrap();

    // To another path: written whole, the draft kept; an existing path is refused.
    let elsewhere = dir.join("copy.model.json");
    let status = app
        .run_command("model", &format!("save {}", elsewhere.display()))
        .unwrap();
    assert!(status.contains("keeps its 2 unsaved edits"), "{status}");
    assert_eq!(fs::read(&elsewhere).unwrap(), app.draft().unwrap().current);
    assert_eq!(fs::read(&path).unwrap(), original);
    let refused = app
        .run_command("model", &format!("save {}", elsewhere.display()))
        .unwrap_err();
    assert!(
        refused.contains("exists: a draft is written to its own file or to a new one"),
        "{refused}"
    );

    // Someone else edits the file: the save is refused, by name, and nothing is written.
    let mut other: Value = serde_json::from_slice(&original).unwrap();
    other["scientific_model"]["parameters"][0]["value"] = serde_json::json!(4.5);
    let external = serde_json::to_vec_pretty(&other).unwrap();
    fs::write(&path, &external).unwrap();
    let refused = app.run_command("model", "save").unwrap_err();
    assert!(
        refused.contains("changed on disk since it was read: nothing was written"),
        "{refused}"
    );
    assert!(
        refused.contains("`model reload`") && refused.contains("2 edits"),
        "{refused}"
    );
    assert_eq!(
        fs::read(&path).unwrap(),
        external,
        "the external change is intact"
    );
    assert_eq!(app.draft().unwrap().steps.len(), 2, "and so is the draft");
    // A re-read says so too, and keeps the draft.
    assert!(app.dispatch("refresh", "", "key"));
    assert!(
        app.status.contains("changed on disk under its draft"),
        "{}",
        app.status
    );
    assert_eq!(app.status_kind, StateKind::Warn);
    assert!(app.draft().is_some());
    // `model reload` takes the file's.
    let status = app.run_command("model", "reload").unwrap();
    assert!(status.contains("2 draft edits dropped"), "{status}");
    assert!(app.draft().is_none());
    assert_eq!(
        app.shown_model().unwrap().scientific_model.parameters[0].value,
        4.5
    );

    // A save to the draft's own file by its name is the plain save; no temporary file stays.
    app.run_command("model", "set-parameter CL --value 5")
        .unwrap();
    let status = app
        .run_command("model", &format!("save {}", path.display()))
        .unwrap();
    assert!(status.starts_with("saved 1 edit to"), "{status}");
    let saved: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(saved["scientific_model"]["parameters"][0]["value"], 5.0);
    let names: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names.len(),
        2,
        "the model and the copy, nothing left behind: {names:?}"
    );
    // The file deleted under a draft is a change too.
    app.run_command("model", "set-parameter CL --value 7")
        .unwrap();
    fs::remove_file(&path).unwrap();
    assert!(app
        .run_command("model", "save")
        .unwrap_err()
        .contains("changed on disk"));
}
