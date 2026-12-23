//! The model view (issues #189 and #223): the workspace shows `mantra model show`'s listing and
//! the model map exactly as `mantra-authoring` renders them, for every artifact that carries a
//! model package, and names the refusal where there is no package or no compiled plan.

use mantra_api::authoring::{model_map, render};
use mantra_tui::action::Action;
use mantra_tui::app::ModelView;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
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

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-model-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

const ENTEROHEPATIC: &str = "fixtures/parent_metabolite_enterohepatic.model.json";

#[test]
fn a_model_file_opens_on_its_own_and_shows_the_clis_listing() {
    let path = root().join(ENTEROHEPATIC);
    let mut app = App::open(vec![path.clone()], ascii());
    let mut terminal = Terminal::new(TestBackend::new(200, 120)).unwrap();
    assert!(matches!(app.selected_entry(), Some(Opened::Model(_))));
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    let package = app.selected_entry().unwrap().model().unwrap();
    let listing = render::render(package);
    assert_eq!(
        mantra_tui::views::model::text(&app, ModelView::Listing, 80).unwrap(),
        listing
    );
    // Every line of the listing that fits is on screen as it is written.
    let shown = draw(&mut app, &mut terminal);
    for line in listing.lines().take(60).filter(|l| !l.trim().is_empty()) {
        // The ASCII theme writes a dash for the listing's long one.
        let clipped: String = line.chars().take(90).collect::<String>().replace('—', "-");
        assert!(
            shown.contains(clipped.trim_end()),
            "missing `{line}` in\n{shown}"
        );
    }
    assert!(shown.contains("compiles       yes"), "{shown}");
    // The details name the file and say how to reach the plots.
    assert!(shown.contains("open MODEL EVENTS"), "{shown}");
}

#[test]
fn the_map_is_the_projection_the_cli_prints_cell_for_cell_under_both_charsets() {
    let path = root().join(ENTEROHEPATIC);
    for (theme, charset) in [
        (ascii(), model_map::Charset::Ascii),
        (Theme::plain(), model_map::Charset::Unicode),
    ] {
        let mut app = App::open(vec![path.clone()], theme);
        let mut terminal = Terminal::new(TestBackend::new(220, 120)).unwrap();
        let status = app.run_command("model", "map").unwrap();
        assert_eq!(app.view, MainView::Model(ModelView::Map));
        assert_eq!(app.focus, Focus::Plot);
        let package = app.selected_entry().unwrap().model().unwrap();
        let map = model_map::project(package).unwrap();
        assert!(
            status.contains(&format!(
                "{} nodes, {} relations",
                map.nodes.len(),
                map.relations.len()
            )),
            "{status}"
        );
        assert!(status.contains("row source -> column target"), "{status}");
        let shown = draw(&mut app, &mut terminal);
        // The panel is 52% of 220 columns; the map is rendered at the panel's own width.
        let width = shown
            .lines()
            .find(|l| l.contains("MODEL MAP"))
            .map(|l| {
                let start = l.find("MODEL MAP").unwrap();
                l[start..].chars().take_while(|c| *c != '┐').count() + 2
            })
            .unwrap();
        let expected = model_map::render(&map, charset, width);
        let on_screen = mantra_tui::views::model::text(&app, ModelView::Map, width).unwrap();
        assert_eq!(on_screen, expected);
        // Every relation of the projection is a cell of the drawn matrix: row source, column
        // target, never the mirror.
        for (_, ids) in map.cells() {
            for id in ids {
                assert!(
                    shown.contains(&id),
                    "relation {id} is not on screen:\n{shown}"
                );
            }
        }
        // A ledger line longer than the panel scrolls horizontally: what fits is on screen.
        for line in expected.lines().take(40).filter(|l| !l.trim().is_empty()) {
            let visible: String = line.chars().take(width - 4).collect();
            assert!(
                shown.contains(visible.trim_end()),
                "missing `{line}` in\n{shown}"
            );
        }
        if charset == model_map::Charset::Ascii {
            let panel: String = expected.chars().collect();
            assert!(panel.is_ascii(), "the ASCII theme draws a 7-bit map");
        }
    }
}

#[test]
fn a_narrow_panel_gets_the_maps_list_form_and_the_text_scrolls() {
    let path = root().join(ENTEROHEPATIC);
    let mut app = App::open(vec![path], ascii());
    let mut terminal = Terminal::new(TestBackend::new(60, 30)).unwrap();
    app.run_command("model", "map").unwrap();
    let shown = draw(&mut app, &mut terminal);
    let package = app.selected_entry().unwrap().model().unwrap();
    let map = model_map::project(package).unwrap();
    let narrow = model_map::render(&map, model_map::Charset::Ascii, 58);
    let wide = model_map::render(&map, model_map::Charset::Ascii, 200);
    assert_ne!(
        narrow, wide,
        "at this width the matrix gives way to the list"
    );
    let first_difference = narrow
        .lines()
        .zip(wide.lines())
        .find(|(a, b)| a != b)
        .map(|(a, _)| a.to_string())
        .unwrap();
    assert!(
        shown.contains(
            first_difference
                .trim_end()
                .chars()
                .take(50)
                .collect::<String>()
                .as_str()
        ),
        "`{first_difference}` in\n{shown}"
    );
    // Rows and columns scroll; Home returns.
    app.handle(Action::Down);
    app.handle(Action::Char('j'));
    app.handle(Action::PageDown);
    app.handle(Action::Right);
    assert!(
        app.model_scroll.0 >= 2 && app.model_scroll.1 == 8,
        "{:?}",
        app.model_scroll
    );
    let scrolled = draw(&mut app, &mut terminal);
    assert_ne!(scrolled, shown);
    app.handle(Action::Up);
    app.handle(Action::Char('k'));
    app.handle(Action::PageUp);
    app.handle(Action::Left);
    assert_eq!(app.model_scroll, (0, 0));
    app.handle(Action::PageDown);
    app.handle(Action::Home);
    assert_eq!(app.model_scroll, (0, 0));
    // The strip's focus scrolls the same text; M goes back to the listing; Esc leaves.
    app.focus = Focus::Events;
    app.handle(Action::Down);
    assert_eq!(app.model_scroll.0, 1);
    app.handle(Action::Char('M'));
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    app.handle(Action::Char('M'));
    assert_eq!(app.view, MainView::Model(ModelView::Map));
    app.handle(Action::Escape);
    assert_eq!(app.focus, Focus::Palette);
}

#[test]
fn a_pair_a_bundle_and_a_project_run_show_their_model_and_a_fit_output_says_it_has_none() {
    let golden = root().join("validation/run-bundle/golden_bundle");
    let store = root().join("validation/project/fixtures/store");
    let pair = vec![
        root().join("fixtures/one_compartment_oral.model.json"),
        root().join("fixtures/one_compartment_oral.events.json"),
    ];
    let mut paths = pair.clone();
    paths.push(golden);
    paths.push(store);
    let mut app = App::open(paths, ascii());
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    // The pair opens on its plots; M reaches the model, and the view ring includes it.
    assert_eq!(app.view, MainView::Observations);
    app.focus = Focus::Runs;
    app.handle(Action::Char('M'));
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("model oral-one-compartment"), "{shown}");
    // The bundle's recorded model, and the view comes along.
    app.focus = Focus::Runs;
    app.handle(Action::Down);
    assert_eq!(app.selected_entry().unwrap().kind_word(), "bundle");
    assert_eq!(app.view, MainView::Model(ModelView::Listing));
    assert!(app.selected_entry().unwrap().model().is_some());
    assert!(app.selected_entry().unwrap().model_file().is_none());
    assert!(app.run_command("model", "map").unwrap().contains("nodes"));
    let run = app
        .opened
        .iter()
        .position(|e| e.project_run().is_some() && e.model().is_some())
        .expect("a project run records its model");
    app.selected = run;
    assert!(app.run_command("model", "").is_ok());
    // `plot next` walks into the model views.
    app.selected = 0;
    app.run_command("plot", "observations").unwrap();
    let mut seen = Vec::new();
    for _ in 0..13 {
        app.run_command("plot", "next").unwrap();
        seen.push(app.view);
    }
    assert!(
        seen.contains(&MainView::Model(ModelView::Listing)),
        "{seen:?}"
    );
    assert!(seen.contains(&MainView::Model(ModelView::Map)), "{seen:?}");
    // A word that is not the workspace's own is a `mantra model` leaf, refused by its parser.
    let refused = app.run_command("model", "sideways").unwrap_err();
    assert!(
        refused.starts_with("model sideways:") && refused.contains("unrecognized subcommand"),
        "{refused}"
    );

    // A fit output carries no package: the command is unavailable, by name.
    let dir = scratch("fit");
    let fit = dir.join("fit.json");
    fs::write(
        &fit,
        r#"{"iterations":[],"objective":1.0,"converged":true}"#,
    )
    .unwrap();
    let mut app = App::open(vec![fit], ascii());
    if matches!(app.selected_entry(), Some(Opened::FitOutput(_))) {
        let refused = app.run_command("model", "").unwrap_err();
        assert!(refused.contains("carries no model package"), "{refused}");
        assert!(refused.contains("fit output"), "{refused}");
    }
    assert!(mantra_tui::views::model::text(&app, ModelView::Listing, 80).is_err());
    let empty = App::open(Vec::new(), ascii());
    assert_eq!(
        mantra_tui::views::model::text(&empty, ModelView::Map, 80).unwrap_err(),
        "nothing opened"
    );
    assert!(empty
        .view_available(MainView::Model(ModelView::Map))
        .is_err());
}

#[test]
fn a_model_that_does_not_compile_shows_its_listing_and_the_maps_refusal_by_name() {
    let dir = scratch("draft");
    let path = dir.join("incomplete.model.json");
    // An empty model loads against the grammar and has no component to compile.
    let frontend = Silent;
    mantra_cli::run_args(
        ["mantra", "model", "new", path.to_str().unwrap()],
        &frontend,
    )
    .unwrap();
    let mut app = App::open(vec![path.clone()], ascii());
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    let Some(Opened::Model(entry)) = app.selected_entry() else {
        panic!(
            "an incomplete model still opens: {:?}",
            app.opened[0].status_word()
        );
    };
    assert!(entry.compile_error.is_some());
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("compiles       no"), "{shown}");
    let refused = app.run_command("model", "map").unwrap_err();
    assert!(
        refused.contains("this model does not compile"),
        "the projection's own refusal: {refused}"
    );
    // The panel says the same and points at the listing, which still reads.
    let shown = draw(&mut app, &mut terminal);
    assert!(shown.contains("does not compile"), "{shown}");
    assert!(
        shown.contains("`model listing` shows the package"),
        "{shown}"
    );
    assert!(app.run_command("model", "listing").is_ok());
    // A file that is a model package by its schema and does not load is listed with the reason.
    let broken = dir.join("broken.model.json");
    fs::write(
        &broken,
        r#"{"schema_version":"mantra.model-package/v1alpha5"}"#,
    )
    .unwrap();
    let app = App::open(vec![broken, dir.join("absent.model.json")], ascii());
    assert!(
        matches!(&app.opened[0], Opened::Invalid { reason, .. } if reason.starts_with("model package:")),
        "{:?}",
        app.opened[0].status_word()
    );
    assert!(matches!(
        mantra_tui::open::open_model(&dir.join("absent.model.json")),
        Opened::Invalid { .. }
    ));
}

struct Silent;

impl mantra_cli::Frontend for Silent {
    fn stdout(&self, _: &str) {}
    fn warning(&self, _: &str) {}
    fn environment(&self) -> mantra_api::bundle::BundleEnvironment {
        mantra_api::bundle::BundleEnvironment::capture(vec!["test".into()])
    }
}
