//! A registered contract with no reader of its own in the workspace (a report, a request, a
//! record) opens by its own fields under the catalog's name for it: every value on its page
//! is the document's, a list of records is a table whose row count is the list's, what a
//! table does not show is named, and a figure is one a `mantra plot` command drew from the
//! file. A version no contract registers stays invalid.

use mantra_tui::action::Action;
use mantra_tui::check::CheckDocument;
use mantra_tui::open::Opened;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn theme() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: true,
    }
}

fn open(path: &str) -> App {
    App::open(vec![root().join(path)], theme())
}

fn draw(app: &mut App) -> String {
    app.handle(Action::Resize(170, 60));
    let mut terminal = Terminal::new(TestBackend::new(170, 60)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn document(app: &App) -> &CheckDocument {
    app.selected_entry().unwrap().check().unwrap()
}

#[test]
fn a_report_opens_on_its_page_by_the_catalogs_name_with_its_own_fields_and_denominators() {
    let path = "validation/identifiability_design/reports/oral_monte_carlo.report.json";
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap();
    let mut app = open(path);
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.kind_word(), "identifiability report");
    assert_eq!(entry.status_word(), "opened");
    assert_eq!(app.view, MainView::Result);
    let doc = document(&app);
    assert_eq!(
        doc.contract,
        Some(("identifiability-report".to_string(), "output".to_string()))
    );
    let facts = doc.facts();
    let fact = |key: &str| {
        facts
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("no {key} in {facts:?}"))
            .1
            .clone()
    };
    // The status comes first after the contract, and is the document's word.
    assert_eq!(facts[0].0, "schema");
    assert_eq!(facts[1].0, "contract");
    assert_eq!(
        facts[2],
        (
            "status".to_string(),
            value["status"].as_str().unwrap().to_string()
        )
    );
    // Failed and indeterminate points are shown with the points assessed, never left out.
    for key in [
        "points_requested",
        "points_assessed",
        "points_failed",
        "points_indeterminate",
    ] {
        assert_eq!(
            fact(&format!("denominators: {}", key.replace('_', " "))),
            value["denominators"][key].to_string()
        );
    }
    // The information operator states its expectation, chart and random-effect treatment.
    for key in ["expectation", "chart", "random_effect_treatment"] {
        assert_eq!(
            fact(&format!("operator: {}", key.replace('_', " "))),
            value["operator"][key].as_str().unwrap()
        );
    }
    let page = draw(&mut app);
    assert!(page.contains("── IDENTIFIABILITY REPORT"), "{page}");
    assert!(page.contains("denominators: points failed 0"), "{page}");
    // No `mantra plot` command draws it from the file alone: said, not left blank.
    let refusal = app.run_command("plot", "document").unwrap_err();
    assert!(
        refusal.contains("no `mantra plot` command draws this document"),
        "{refusal}"
    );
    let refusal = app.run_command("check", "next").unwrap_err();
    assert!(
        refusal.contains("draws a identifiability report")
            || refusal.contains("identifiability report"),
        "{refusal}"
    );
}

#[test]
fn an_uncertainty_report_has_the_figures_the_plot_commands_draw_and_its_parameters_as_a_table() {
    let path = "validation/covariance_replication/reports/uncertainty_untied_fit.json";
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap();
    let mut app = open(path);
    let doc = document(&app);
    let names: Vec<&str> = doc.figures.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["forest", "correlation", "spectrum"]);
    for (name, figure) in &doc.figures {
        assert!(figure.is_ok(), "{name}: {:?}", figure.as_ref().err());
    }
    // A list of records is a table: as many rows as the list holds, a naming field first.
    let sections = doc.sections();
    let parameters = sections
        .iter()
        .find(|s| s.title.starts_with("parameter summaries ("))
        .unwrap_or_else(|| {
            panic!(
                "{:?}",
                sections.iter().map(|s| &s.title).collect::<Vec<_>>()
            )
        });
    let listed = value["parameter_summaries"].as_array().unwrap();
    assert_eq!(
        parameters.title,
        format!("parameter summaries ({})", listed.len())
    );
    assert_eq!(parameters.rows.len(), listed.len());
    assert_eq!(parameters.more, 0);
    assert!(parameters.header.len() <= 6, "{:?}", parameters.header);
    // The qualification is the report's own, shown as it states it.
    let facts = doc.facts();
    assert_eq!(facts[2].0, "status");
    assert!(
        facts.iter().any(|(k, _)| k.starts_with("qualification: ")),
        "{facts:?}"
    );
    let page = draw(&mut app);
    assert!(
        page.contains("POPULATION-PARAMETER UNCERTAINTY REPORT"),
        "{page}"
    );
    assert!(page.contains(" 3 figures "), "{page}");
    // A figure is shown by name, drawn by the command.
    assert_eq!(
        app.run_command("check", "spectrum").unwrap(),
        "check: spectrum (3 of 3)"
    );
    assert_eq!(app.view, MainView::Document);
    assert!(app.plot_figure().is_some());

    let geometry = open("validation/adjoint_laplace/reports/oral_ebe_sensitivity_geometry.json");
    let doc = document(&geometry);
    assert_eq!(doc.kind, "declared information geometry report");
    assert_eq!(doc.figures.len(), 1);
    assert!(
        doc.figures[0].1.is_ok(),
        "{:?}",
        doc.figures[0].1.as_ref().err()
    );
}

#[test]
fn a_table_names_what_it_leaves_out_and_how_many_records_are_past_its_rows() {
    let records: Vec<serde_json::Value> = (0..45)
        .map(|i| {
            serde_json::json!({
                "a": i, "b": 1.5, "c": "x", "d": true, "e": null, "f": 2, "g": 3,
                "name": format!("row-{i}"),
                "inner": {"deep": 1},
            })
        })
        .collect();
    let doc = CheckDocument {
        kind: "test report".into(),
        contract: Some(("test".into(), "output".into())),
        schema: "mantra.test/v1".into(),
        figures: Vec::new(),
        default: 0,
        value: serde_json::json!({
            "schema_version": "mantra.test/v1",
            "zeta": 1,
            "failures": [],
            "status": "partial",
            "warnings": ["first", "second"],
            "group": {"rows": records, "note": "kept"},
        }),
    };
    let facts = doc.facts();
    let keys: Vec<&str> = facts.iter().map(|(k, _)| k.as_str()).collect();
    // The status and the failures lead; an empty list of failures is still shown.
    assert_eq!(&keys[..4], ["schema", "contract", "status", "failures"]);
    assert_eq!(facts[3].1, "0 entries");
    assert!(
        keys.contains(&"group: note") && keys.contains(&"zeta"),
        "{keys:?}"
    );
    let sections = doc.sections();
    assert_eq!(sections.len(), 1);
    let table = &sections[0];
    assert_eq!(table.title, "group.rows (45)");
    assert_eq!(table.rows.len(), 40);
    assert_eq!(table.more, 5);
    assert_eq!(table.header.len(), 6);
    assert_eq!(table.header[0], "name");
    assert_eq!(table.rows[3][0], "row-3");
    // The nested field and the columns past the sixth are named.
    assert!(
        table.nested.contains(&"inner".to_string()),
        "{:?}",
        table.nested
    );
    assert_eq!(table.header.len() + table.nested.len(), 9);
    assert_eq!(doc.notes(), ["warnings: first", "warnings: second"]);
}

#[test]
fn only_a_document_a_command_writes_is_read_this_way_and_an_unregistered_version_stays_invalid() {
    // A request is an input: it is not opened as a report, and the reason names its version.
    for path in [
        "validation/sir/fixtures/simulation.sir-request.json",
        // A study's own evidence report is no registered contract.
        "validation/tui/reports/terminal_rows.json",
    ] {
        let app = open(path);
        let stated: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap();
        match &app.opened[0] {
            Opened::Invalid { reason, .. } => assert!(
                reason.contains(stated["schema_version"].as_str().unwrap()),
                "{path}: {reason}"
            ),
            other => panic!("{path}: {}", other.kind_word()),
        }
    }
    // Events on their own still say what they need.
    let app = open("validation/basic/fixtures/simple_population.events.json");
    assert!(matches!(&app.opened[0], Opened::Invalid { .. }));
}
