//! The comparison's interaction model (issue #189, the 12 November comment): the selected run,
//! the reference and the candidate shown are three things with three names, visible in every
//! panel; moving over the runs never changes the pair; each move says what it did; and the way
//! out and back keeps the place.

use mantra_api::project::fixtures::STORE_FIXTURE;
use mantra_api::project::{Agent, Recorder};
use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, CompareView, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};

const A: &str = "import-20261017-120000-0001";
const B: &str = "import-20261017-120000-0002";
const C: &str = "import-20261017-120000-0003";
const D: &str = "import-20261017-120000-0004";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn harness(paths: Vec<PathBuf>) -> (App, Terminal<TestBackend>) {
    let app = App::open(
        paths,
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    (app, Terminal::new(TestBackend::new(170, 50)).unwrap())
}

fn inspector(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn select(app: &mut App, attempt: &str) {
    let index = app
        .opened
        .iter()
        .position(|e| e.name() == attempt)
        .unwrap_or_else(|| panic!("{attempt} is not opened"));
    app.focus = Focus::Runs;
    app.handle(Action::Home);
    for _ in 0..index {
        app.handle(Action::Down);
    }
    assert_eq!(app.selected, index);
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

/// The pair, as (reference, candidate shown, its letter).
fn pair(app: &App) -> (String, Option<String>, char) {
    let state = app.comparison.as_ref().expect("a comparison");
    (
        state.comparison.reference.clone(),
        state.candidate_result().map(|c| c.attempt_id.clone()),
        state.candidate_letter(),
    )
}

#[test]
fn the_reference_the_candidate_and_the_selected_run_are_named_apart_in_every_panel() {
    let (mut app, mut terminal) = harness(vec![root().join(STORE_FIXTURE)]);
    // Marks say their role as they are made, and a run that is not a fit says so at once.
    select(&mut app, A);
    app.handle(Action::Char('m'));
    assert_eq!(app.status, format!("marked {A} as A, the reference"));
    select(&mut app, B);
    app.handle(Action::Char('m'));
    assert_eq!(app.status, format!("marked {B} as B, a candidate"));
    select(&mut app, C);
    app.handle(Action::Char('m'));
    assert!(
        app.status
            .contains("it is not a fit, so a comparison lists it indeterminate"),
        "{}",
        app.status
    );
    select(&mut app, D);
    app.handle(Action::Char('m'));
    let listed = draw(&mut app, &mut terminal);
    assert!(
        listed.contains("A ref") && listed.contains("B cand"),
        "{listed}"
    );
    assert!(
        !listed.contains("shown"),
        "nothing is shown before a comparison"
    );

    app.handle(Action::Char('C'));
    assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    assert_eq!(pair(&app), (A.into(), Some(B.into()), 'B'));
    // The run list still has D selected: that is the selection, not the pair.
    assert_eq!(app.selected_entry().unwrap().name(), D);
    let shown = draw(&mut app, &mut terminal);
    let header = shown.lines().next().unwrap();
    let label = format!("A reference {A} vs B candidate {B} (1 of 2)");
    assert!(header.contains(&label), "{header}");
    assert!(shown.contains("A ref"), "{shown}");
    assert!(shown.contains("B shown"), "{shown}");
    assert!(shown.contains("D cand"), "{shown}");
    assert!(
        shown.contains(&format!("B vs A: {B} (1 of 2) b/B")),
        "{shown}"
    );
    assert!(
        shown.contains("COMPARISON") && shown.contains("A vs B"),
        "{shown}"
    );
    let text = inspector(&app);
    assert!(
        text.contains("B - A (the candidate less the reference)"),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "{D}: D, a compared candidate (`compare show D` shows it)"
        )),
        "{text}"
    );

    // Walking the run list changes what is selected and never the pair.
    for expected in [C, B, A] {
        app.focus = Focus::Runs;
        app.handle(Action::Up);
        assert_eq!(app.selected_entry().unwrap().name(), expected);
        assert_eq!(pair(&app), (A.into(), Some(B.into()), 'B'));
        assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    }
    assert!(inspector(&app).contains(&format!("{A}: A, the reference")));
    app.handle(Action::Down);
    assert!(inspector(&app).contains(&format!("{B}: B, the candidate shown")));
    app.handle(Action::Down);
    let text = inspector(&app);
    assert!(text.contains(&format!("{C}: C, indeterminate:")), "{text}");

    // `b` changes the candidate and says which; the selection stays where it was.
    app.handle(Action::Char('b'));
    assert_eq!(pair(&app), (A.into(), Some(D.into()), 'D'));
    assert_eq!(app.selected_entry().unwrap().name(), C);
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("D shown") && shown.contains("B cand"),
        "{shown}"
    );
    assert!(
        shown
            .lines()
            .next()
            .unwrap()
            .contains(&format!("vs D candidate {D} (2 of 2)")),
        "{shown}"
    );
    // By letter: a compared candidate is shown, one that was not compared is refused with
    // its standing, and a letter nobody has is refused.
    assert_eq!(
        app.run_command("compare", "show b").unwrap(),
        format!("A reference {A} vs B candidate {B} (1 of 2)")
    );
    let refused = app.run_command("compare", "show C").unwrap_err();
    assert!(
        refused.contains(&format!("{C} is C, indeterminate")),
        "{refused}"
    );
    assert!(app
        .run_command("compare", "show E")
        .unwrap_err()
        .contains("no run is marked E"));
    assert!(app
        .run_command("compare", "show")
        .unwrap_err()
        .contains("by its letter"));
    assert_eq!(
        pair(&app).1.as_deref(),
        Some(B),
        "a refusal changed nothing"
    );
    // The help says what `b` acts on now.
    let keys = app
        .panel_keys()
        .iter()
        .map(|(k, t)| format!("{k}: {t}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        keys.contains("b / B: the next / previous compared candidate (now: B of 2)"),
        "{keys}"
    );
}

#[test]
fn a_run_of_the_pair_opens_on_its_own_and_the_comparison_is_where_it_was_left() {
    let (mut app, mut terminal) = harness(vec![root().join(STORE_FIXTURE)]);
    // Start from a place worth coming back to: run B's fit trace.
    select(&mut app, B);
    app.run_command("plot", "fit").unwrap();
    app.focus = Focus::Runs;
    select(&mut app, A);
    app.handle(Action::Char('m'));
    // One reference and a selected run: `compare with` is the two-run path.
    assert!(app
        .run_command("compare", "with")
        .unwrap_err()
        .contains("is the reference A; select the candidate"));
    select(&mut app, D);
    let status = app.run_command("compare", "with").unwrap();
    assert!(
        status.starts_with(&format!("compared {D} with {A}")),
        "{status}"
    );
    assert_eq!(app.marks.len(), 2);
    assert_eq!(pair(&app), (A.into(), Some(D.into()), 'B'));
    // Somewhere in the subject terms.
    app.run_command("compare", "subjects").unwrap();
    app.focus = Focus::Events;
    app.handle(Action::Down);
    app.handle(Action::Down);
    let (row, cursor) = (app.events_cursor, app.plot_cursor);
    assert_eq!(row, 2);

    // The candidate on its own: the comparison stands.
    let status = app.run_command("compare", "open B").unwrap();
    assert!(status.contains("the comparison stands"), "{status}");
    assert_eq!(app.selected_entry().unwrap().name(), D);
    assert!(!matches!(app.view, MainView::Compare(_)));
    assert_eq!(app.focus, Focus::Runs);
    let shown = draw(&mut app, &mut terminal);
    assert!(
        shown.contains("DETAILS"),
        "the pane is the run's again: {shown}"
    );
    assert!(app.comparison.is_some());
    // C returns to it: the same view, row and cursor, nothing recomputed.
    let id = app
        .comparison
        .as_ref()
        .unwrap()
        .comparison
        .comparison_id
        .clone();
    app.handle(Action::Char('C'));
    assert_eq!(app.view, MainView::Compare(CompareView::Subjects));
    assert_eq!((app.events_cursor, app.plot_cursor), (row, cursor));
    assert!(
        app.status
            .starts_with("back to the comparison: A reference"),
        "{}",
        app.status
    );
    assert_eq!(
        app.comparison.as_ref().unwrap().comparison.comparison_id,
        id
    );
    // With no letter, `open` takes the candidate shown; the reference by its own letter.
    app.run_command("compare", "open").unwrap();
    assert_eq!(app.selected_entry().unwrap().name(), D);
    app.handle(Action::Char('C'));
    app.run_command("compare", "open a").unwrap();
    assert_eq!(app.selected_entry().unwrap().name(), A);
    assert!(app
        .run_command("compare", "open Z")
        .unwrap_err()
        .contains("no run is marked Z"));
    // A change to the marks is a new comparison, not a return.
    select(&mut app, B);
    app.handle(Action::Char('m'));
    app.handle(Action::Char('C'));
    assert!(app.status.starts_with("compared"), "{}", app.status);
    assert_eq!(app.comparison.as_ref().unwrap().compared_candidates(), 2);

    // Clearing goes back to where the first comparison was started from.
    let status = app.run_command("compare", "clear").unwrap();
    assert_eq!(status, format!("comparison and marks cleared; back to {D}"));
    assert_eq!(app.selected_entry().unwrap().name(), D);
    assert!(app.comparison.is_none() && app.marks.is_empty());
    assert!(!matches!(app.view, MainView::Compare(_)));
    // Marks with no comparison built: clearing is only the marks.
    app.handle(Action::Char('m'));
    assert_eq!(
        app.run_command("compare", "clear").unwrap(),
        "marks cleared"
    );
    assert!(app.marks.is_empty());
}

#[test]
fn the_refusals_of_the_comparison_moves_name_what_is_missing() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-roles-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let store = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &store);
    let golden = root().join("validation/run-bundle/golden_bundle");
    let (mut app, _terminal) = harness(vec![golden, store.clone()]);
    // Nothing marked: every move says what comes first.
    for argument in ["", "with", "show B", "open B"] {
        let refused = app.run_command("compare", argument).unwrap_err();
        assert!(
            refused.contains("mark two project runs first (m)"),
            "compare {argument}: {refused}"
        );
    }
    assert_eq!(app.mark_role(0), "", "a bundle has no mark");
    select(&mut app, A);
    app.handle(Action::Char('m'));
    // One mark: the bare command names the missing candidate, and a bundle is no candidate.
    let refused = app.run_command("compare", "").unwrap_err();
    assert!(
        refused.contains("one run is marked; mark a candidate too"),
        "{refused}"
    );
    app.focus = Focus::Runs;
    app.handle(Action::Home);
    for (argument, expect) in [
        ("with", "is not a project run"),
        ("show B", "no comparison is shown"),
        ("open B", "no comparison is shown"),
    ] {
        let refused = app.run_command("compare", argument).unwrap_err();
        assert!(refused.contains(expect), "compare {argument}: {refused}");
    }
    select(&mut app, D);
    app.run_command("compare", "with").unwrap();
    // The marks cleared under a standing comparison: `with` has no reference to use.
    app.run_command("mark", "clear").unwrap();
    let refused = app.run_command("compare", "with").unwrap_err();
    assert!(refused.contains("mark the reference first"), "{refused}");
    select(&mut app, A);
    app.handle(Action::Char('m'));
    select(&mut app, D);
    app.run_command("compare", "with").unwrap();

    // The end of the task says what was written and where.
    app.fixed_recorder = Some(Recorder {
        agent: Agent {
            frontend: "mantra-ui".into(),
            user: None,
        },
        recorded_at: "2026-11-15T15:00:00Z".into(),
    });
    let saved = app.run_command("compare", "save").unwrap();
    assert!(saved.starts_with("recorded cmp:"), "{saved}");
    assert!(saved.contains("manifests/comparisons"), "{saved}");
    let decided = app
        .run_command("decide", "B the richer model is not supported")
        .unwrap();
    assert!(
        decided.contains(&format!("selected B {D}")) && decided.contains("over comparison cmp:"),
        "{decided}"
    );
    assert!(
        decided.contains("because: the richer model is not supported"),
        "{decided}"
    );
    assert!(decided.contains("manifests/decisions"), "{decided}");
    assert!(store.join("manifests/decisions").is_dir());

    // A run of the pair that is no longer in the list cannot be opened, by name.
    let index = app.opened.iter().position(|e| e.name() == D).unwrap();
    app.selected = index;
    app.run_command("detach", "").unwrap();
    let refused = app.run_command("compare", "open B").unwrap_err();
    assert!(
        refused.contains("is not opened in the run list"),
        "{refused}"
    );
    // A run outside the comparison says how to bring it in.
    let state = app.comparison.as_ref().unwrap();
    assert!(state.role_of(C).starts_with("not in this comparison"));
}
