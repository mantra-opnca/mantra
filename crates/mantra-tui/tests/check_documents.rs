//! A predictive check's summary of each kind under its own name with the figures its own
//! builder draws, what its page says of the document (records in a state the check does not
//! compare, a declared selection, the request and the sources), a summary that does not read
//! refused by its kind, and the table of a registered contract's records as the page draws it.

use mantra_tui::action::Action;
use mantra_tui::check::{self, CheckDocument};
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::text::Line;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn summary(name: &str) -> PathBuf {
    root().join("validation/vpc/reports/summaries").join(name)
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-check-documents-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn draw(app: &mut App) -> String {
    app.handle(Action::Resize(240, 120));
    let mut terminal = Terminal::new(TestBackend::new(240, 120)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn document(app: &App) -> &CheckDocument {
    app.selected_entry().unwrap().check().unwrap()
}

fn fact(doc: &CheckDocument, key: &str) -> Option<String> {
    doc.facts()
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, value)| value)
}

fn text_of(lines: &[Line<'static>]) -> Vec<String> {
    lines
        .iter()
        .map(|line| line.spans.iter().map(|s| s.content.as_ref()).collect())
        .collect()
}

#[test]
fn each_kind_of_check_opens_under_its_own_name_on_the_figures_its_builder_draws() {
    for (file, kind, figures) in [
        (
            "seizure_chain_counts.json",
            "categorical VPC summary",
            vec!["proportions"],
        ),
        (
            "occupancy_decoded_viterbi.json",
            "state-occupancy VPC summary",
            vec!["occupancy"],
        ),
        (
            "survival_selected.json",
            "Kaplan-Meier VPC summary",
            vec!["survival"],
        ),
    ] {
        let path = summary(file);
        let value = read(&path);
        let mut app = App::open(vec![path], plain());
        let entry = app.selected_entry().unwrap();
        assert_eq!(entry.kind_word(), kind, "{file}");
        assert_eq!(entry.status_word(), "opened", "{file}");
        assert_eq!(entry.command(), "vpc", "{file}");
        // It opens on its figure, not on a page of fields.
        assert_eq!(app.view, MainView::Document, "{file}");
        let doc = document(&app);
        assert_eq!(doc.contract, None, "{file}");
        assert_eq!(doc.schema, value["schema_version"].as_str().unwrap());
        let names: Vec<&str> = doc.figures.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, figures, "{file}");
        let figure = doc.figures[0].1.as_ref().unwrap();
        // Every stratum is drawn: a panel each, or one per category or state within it.
        assert!(
            figure.panels().len() >= value["strata"].as_array().unwrap().len(),
            "{file}"
        );
        assert_eq!(
            fact(doc, "replicates").as_deref(),
            Some(value["replicates"].to_string().as_str()),
            "{file}"
        );
        assert_eq!(
            fact(doc, "strata"),
            Some(value["strata"].as_array().unwrap().len().to_string()),
            "{file}"
        );
        assert!(app.plot_figure().is_some(), "{file}");
        // Its page: one figure, said in the panel's corner, and the figure listed by name.
        assert_eq!(app.run_command("plot", "result").unwrap(), "plot: result");
        let page = draw(&mut app);
        assert!(page.contains("1 figure"), "{file}: {page}");
        // (The title is written in the ASCII theme's stand-ins, so the row is found by the
        // figure's name and closed by its own panel count.)
        let listed = page
            .lines()
            .find(|line| line.contains(&format!("> {}: ", figures[0])))
            .unwrap_or_else(|| panic!("{file}: {page}"));
        let panels = document(&app).figures[0].1.as_ref().unwrap().panels().len();
        assert!(
            listed.contains(&format!(
                " ({panels} panel{})",
                if panels == 1 { "" } else { "s" }
            )),
            "{file}: {listed}"
        );
        assert!(
            page.contains(&format!(
                "{:<22} {}",
                "schema",
                value["schema_version"].as_str().unwrap()
            )),
            "{file}: {page}"
        );
        // One figure: there is no other to step to.
        assert!(app.run_command("check", "nope").is_err(), "{file}");
    }
}

#[test]
fn a_derived_metric_check_has_a_figure_per_view_under_the_views_own_name() {
    let path = summary("derived_selected.json");
    let value = read(&path);
    let views: Vec<String> = value["views"]
        .as_array()
        .unwrap()
        .iter()
        .map(|view| view["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(views, ["fall_25", "cmax"]);
    let mut app = App::open(vec![path], plain());
    assert_eq!(
        app.selected_entry().unwrap().kind_word(),
        "derived-metric VPC summary"
    );
    assert_eq!(app.view, MainView::Document);
    let doc = document(&app);
    let names: Vec<String> = doc.figures.iter().map(|(name, _)| name.clone()).collect();
    assert_eq!(names, views, "the document's own views, in its order");
    assert_eq!(doc.default, 0);
    assert_eq!(app.shown_check(doc), 0);
    for (name, figure) in &doc.figures {
        assert!(figure.is_ok(), "{name}: {:?}", figure.as_ref().err());
    }
    assert_eq!(fact(doc, "views").as_deref(), Some("2"));
    assert_eq!(fact(doc, "endpoint"), None, "the document names none");
    // The second view by its name; the page then marks it and counts both.
    let status = app.run_command("check", "cmax").unwrap();
    assert!(status.starts_with("check: cmax (2 of 2)"), "{status}");
    assert_eq!(app.shown_check(document(&app)), 1);
    app.run_command("plot", "result").unwrap();
    let page = draw(&mut app);
    assert!(page.contains("2 figures"), "{page}");
    assert!(page.contains("> cmax: "), "{page}");
    assert!(page.contains("  fall_25: "), "{page}");
    assert!(!page.contains("> fall_25: "), "{page}");
}

#[test]
fn the_page_keeps_other_record_states_a_selection_the_request_and_the_sources() {
    // Records in a state the check does not compare are counted by state.
    let path = summary("seizure_chain_counts.json");
    let value = read(&path);
    assert_eq!(value["other_states"], json!({"missing": 20}));
    let app = App::open(vec![path], plain());
    let doc = document(&app);
    assert_eq!(fact(doc, "missing records").as_deref(), Some("20"));
    assert_eq!(fact(doc, "endpoint").as_deref(), Some("SEIZURES"));
    assert_eq!(fact(doc, "time unit").as_deref(), Some("wk"));
    assert_eq!(
        fact(doc, "request").as_deref(),
        value["request_digest"].as_str()
    );
    // The sources under their own names, as the document writes them.
    for (name, source) in value["sources"].as_object().unwrap() {
        assert_eq!(
            fact(doc, &name.replace('_', " ")).as_deref(),
            Some(source.as_str().unwrap()),
            "{name}"
        );
    }
    assert_eq!(fact(doc, "selection: left out"), None, "no selection");

    // A declared selection: the reasons records were left out are counted.
    let path = summary("survival_selected.json");
    let value = read(&path);
    let left_out = value["selection"]["left_out"].as_array().unwrap().len();
    assert_eq!(left_out, 1);
    let mut app = App::open(vec![path], plain());
    assert_eq!(
        fact(document(&app), "selection: left out").as_deref(),
        Some("1")
    );
    assert_eq!(fact(document(&app), "selection: selected"), None);
    app.run_command("plot", "result").unwrap();
    let page = draw(&mut app);
    assert!(
        page.contains(&format!("{:<22} 1", "selection: left out")),
        "{page}"
    );

    // A count is a list's length or a number; a field that is neither is not counted as one.
    let counted = |excluded: Value| {
        let doc = CheckDocument {
            kind: "VPC summary".into(),
            contract: None,
            schema: "mantra.vpc-summary/v1alpha1".into(),
            figures: Vec::new(),
            default: 0,
            value: json!({
                "excluded": excluded,
                "selection": {"selected": 12, "left_out": [1, 2, 3]},
                "notes": ["first", 2],
            }),
        };
        assert_eq!(fact(&doc, "selection: selected").as_deref(), Some("12"));
        assert_eq!(fact(&doc, "selection: left out").as_deref(), Some("3"));
        // A note that is not a string is still shown, as written.
        assert_eq!(doc.notes(), ["first", "2"]);
        assert!(doc.sections().is_empty(), "no contract, no tables");
        fact(&doc, "records left out")
    };
    assert_eq!(
        counted(json!([{"row": 1}, {"row": 2}])).as_deref(),
        Some("2")
    );
    assert_eq!(counted(json!(4)).as_deref(), Some("4"));
    assert_eq!(counted(json!("some")), None);
    assert_eq!(counted(json!({"by": "rule"})), None);
}

#[test]
fn a_summary_that_does_not_read_is_refused_by_its_kind_and_listed_invalid() {
    assert!(!check::reads("mantra.fit-result/v1alpha1"));
    assert_eq!(
        check::read("mantra.fit-result/v1alpha1", json!({})).unwrap_err(),
        "mantra.fit-result/v1alpha1 is not a predictive-check summary"
    );
    for (schema, word) in [
        ("mantra.vpc-summary/v1alpha1", "VPC summary: "),
        (
            "mantra.categorical-vpc-summary/v1alpha1",
            "categorical VPC summary: ",
        ),
        (
            "mantra.state-occupancy-vpc-summary/v1alpha1",
            "state-occupancy VPC summary: ",
        ),
        (
            "mantra.survival-vpc-summary/v1alpha1",
            "Kaplan-Meier VPC summary: ",
        ),
        (
            "mantra.event-process-vpc-summary/v1alpha1",
            "event-process VPC summary: ",
        ),
        (
            "mantra.derived-metric-vpc-summary/v1alpha1",
            "derived-metric VPC summary: ",
        ),
        ("mantra.nca-check-summary/v1alpha1", "NCA check summary: "),
    ] {
        assert!(check::reads(schema), "{schema}");
        let refusal = check::read(schema, json!({"schema_version": schema})).unwrap_err();
        assert!(refusal.starts_with(word), "{schema}: {refusal}");
    }

    // A derived-metric summary with no view has nothing to draw: said, and the file is
    // listed invalid with that reason, never opened on an empty figure.
    let dir = scratch("refused");
    let mut value = read(&summary("derived_selected.json"));
    value["views"] = json!([]);
    let empty = dir.join("no-views.json");
    std::fs::write(&empty, serde_json::to_vec(&value).unwrap()).unwrap();
    // A categorical summary cut short.
    let cut = dir.join("cut.json");
    std::fs::write(
        &cut,
        br#"{"schema_version": "mantra.categorical-vpc-summary/v1alpha1", "replicates": 3}"#,
    )
    .unwrap();
    let app = App::open(vec![empty, cut], plain());
    let reason = |index: usize| match &app.opened[index] {
        Opened::Invalid { reason, .. } => reason.clone(),
        other => panic!("{} opened as {}", other.name(), other.kind_word()),
    };
    assert_eq!(
        reason(0),
        "derived-metric VPC summary: it holds no view to draw"
    );
    assert!(
        reason(1).starts_with("categorical VPC summary: "),
        "{}",
        reason(1)
    );
    assert_eq!(app.opened[1].status_word(), "invalid");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_contracts_page_draws_each_table_with_what_it_leaves_out_and_each_figure_or_its_refusal() {
    let figure = mantra_api::plot::read_figure(
        &std::fs::read(root().join("validation/observation_profiles/figures/occasion.figure.json"))
            .unwrap(),
        mantra_api::plot_render::SUPPORTED_CAPABILITIES,
    )
    .unwrap();
    let panels = figure.panels().len();
    let title = figure.title.clone();
    let long = "0123456789012345678901234567890123456789";
    let many: Vec<Value> = (0..45)
        .map(|i| json!({"name": format!("row-{i}"), "n": i * 3, "inner": {"deep": 1}}))
        .collect();
    let doc = CheckDocument {
        kind: "test report".into(),
        contract: Some(("test-report".into(), "output".into())),
        schema: "mantra.test/v1".into(),
        figures: vec![
            ("forest".into(), Err("the report holds no draws".into())),
            ("spectrum".into(), Ok(figure)),
        ],
        default: 0,
        value: json!({
            "schema_version": "mantra.test/v1",
            "status": "partial",
            // Past what a signed integer holds: still the document's own digits.
            "evaluations": 18446744073709551615u64,
            "ratio": 0.25,
            "parameters": [
                {"name": "a", "n": 5, "text": "short"},
                {"name": "bbbb", "n": 120, "text": long},
            ],
            "ledger": {"rows": many},
            "bare": [{"inner": {"deep": 1}}, {"inner": {"deep": 2}}],
            "warnings": ["first warning"],
        }),
    };
    assert_eq!(
        fact(&doc, "evaluations").as_deref(),
        Some("18446744073709551615")
    );
    assert_eq!(fact(&doc, "ratio"), Some(mantra_tui::views::fmt_num(0.25)));
    let mut app = App::open(Vec::new(), plain());
    let mut lines = Vec::new();
    mantra_tui::views::stage::check_lines(&mut lines, &doc, &app);
    let text = text_of(&lines);
    let at = |needle: &str| {
        text.iter()
            .position(|line| line == needle)
            .unwrap_or_else(|| panic!("no line `{needle}` in:\n{}", text.join("\n")))
    };
    assert_eq!(text[0], "-- TEST REPORT ");
    assert_eq!(text[1], format!("{:<22} mantra.test/v1", "schema"));
    assert_eq!(text[2], format!("{:<22} test-report (output)", "contract"));
    assert_eq!(text[3], format!("{:<22} partial", "status"));

    // A table: the naming column first and to the left, numbers to the right under a
    // right-set header, and a cell longer than its column with its middle cut.
    let table = at("-- PARAMETERS (2) ");
    assert_eq!(text[table + 1], "name    n  text");
    assert_eq!(text[table + 2], "a       5  short");
    assert_eq!(text[table + 3], "bbbb  120  01234567890123~7890123456789");

    // Forty of the forty-five records, the rest counted, the nested field named.
    let ledger = at("-- LEDGER.ROWS (45) ");
    assert_eq!(text[ledger + 1], "name      n");
    assert_eq!(text[ledger + 2], "row-0     0");
    assert_eq!(text[ledger + 41], "row-39  117");
    assert_eq!(
        text[ledger + 42],
        "5 more not shown here; the file has them"
    );
    assert_eq!(
        text[ledger + 43],
        "not shown (nested or past six columns): inner"
    );

    // Records with no scalar field have no table, and say so with what they do hold.
    let bare = at("-- BARE (2) ");
    assert_eq!(text[bare + 1], "its records hold no scalar field");
    assert_eq!(
        text[bare + 2],
        "not shown (nested or past six columns): inner"
    );

    // The figures: the one shown is marked; one its command refused keeps the reason.
    let figures = at("-- FIGURES (`CHECK NAME`, `PLOT DOCUMENT`) ");
    assert_eq!(
        text[figures + 1],
        "> forest: not drawn: the report holds no draws"
    );
    assert_eq!(
        text[figures + 2],
        format!(
            "  spectrum: {title} ({panels} panel{})",
            if panels == 1 { "" } else { "s" }
        )
    );
    let notes = at("-- NOTES ");
    assert_eq!(text[notes + 1], "warnings: first warning");
    assert_eq!(text.len(), notes + 2, "the notes end the page");

    // With the second figure chosen the mark moves.
    app.check_view = Some(1);
    let mut lines = Vec::new();
    mantra_tui::views::stage::check_lines(&mut lines, &doc, &app);
    let text = text_of(&lines);
    assert!(text.contains(&"  forest: not drawn: the report holds no draws".to_string()));
    assert!(text.iter().any(|line| line.starts_with("> spectrum: ")));
}

#[test]
fn a_figure_file_says_its_analysis_layers_and_provenance_in_the_inspector() {
    let path = root().join("validation/contours/figures/boundary.contours.figure.json");
    let value = read(&path);
    let analysis = value["analysis"].as_str().expect("the figure names one");
    let app = App::open(vec![path], plain());
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.kind_word(), "figure");
    assert_eq!(entry.command(), "plot");
    assert_eq!(entry.status_word(), "opened");
    let figure = entry.figure().unwrap();
    let mut lines = Vec::new();
    mantra_tui::views::stage::figure_lines(&mut lines, figure, &app.theme);
    let text = text_of(&lines);
    assert_eq!(text[0], "-- FIGURE ");
    assert_eq!(text[1], format!("{:<15} {}", "title", figure.title));
    assert!(
        text.contains(&format!("{:<15} {analysis}", "analysis")),
        "{text:?}"
    );
    assert!(
        text.contains(&format!(
            "{:<15} {}",
            "layers",
            value["layers"].as_array().unwrap().len()
        )),
        "{text:?}"
    );
    // The same lines are the inspector's.
    let inspector = text_of(&mantra_tui::views::details::lines(&app));
    assert!(
        inspector.contains(&format!("{:<15} {analysis}", "analysis")),
        "{inspector:?}"
    );
}
