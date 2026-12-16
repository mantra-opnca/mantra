//! The workspace's endpoint filter (issue #423), on a fitted run of a model with two endpoints in
//! different units (`fixtures/two_units`: eight subjects of the indirect-response example, `CONC`
//! in ug/L and `RESPONSE` in 1). The observation overlay never puts two units on one axis, the
//! selected endpoint is workspace state shown in the header and set by key and palette, the axis
//! and the legend name the endpoint as the model declares it, and a legend too long for its rows
//! says how many series it left out.
//!
//! The bundle is written by the `mantra` executable of this build (`target/debug/mantra`, which
//! `just check` builds with the workspace).

use mantra_api::plot::v1alpha1::PlotSpec;
use mantra_api::plot::SeriesRole;
use mantra_tui::action::Action;
use mantra_tui::theme::Theme;
use mantra_tui::{screen_lines, App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/two_units/{name}"))
}

/// A two-iteration fit of the fixture, written as a bundle.
fn fitted_bundle(label: &str) -> PathBuf {
    fitted_variant(label, |_| {}, |_| {})
}

/// A two-iteration fit of the fixture after `model` and `events` edit its documents.
fn fitted_variant(label: &str, model: impl Fn(&mut Value), events: impl Fn(&mut Value)) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-endpoints-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mut documents = Vec::new();
    for (name, edit) in [
        ("model.json", &model as &dyn Fn(&mut Value)),
        ("events.json", &events),
    ] {
        let mut document: Value =
            serde_json::from_slice(&fs::read(fixture(name)).unwrap()).unwrap();
        edit(&mut document);
        let path = dir.join(name);
        fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
        documents.push(path);
    }
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(
        exe.is_file(),
        "{} is not built: `cargo build -p mantra-cli` (just check builds it with the workspace)",
        exe.display()
    );
    let bundle = dir.join("bundle");
    let output = Command::new(exe)
        .arg("fit")
        .arg(&documents[0])
        .arg(&documents[1])
        .args(["--max-iterations", "2", "--threads", "1", "--bundle"])
        .arg(&bundle)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    bundle
}

fn events() -> Value {
    serde_json::from_slice(&fs::read(fixture("events.json")).unwrap()).unwrap()
}

/// The subject's observation-class records of `endpoint`.
fn observations(subject: &str, endpoint: &str) -> usize {
    events()["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["subject"] == subject && r["endpoint"] == endpoint)
        .count()
}

fn points(spec: &PlotSpec, roles: &[SeriesRole]) -> usize {
    spec.series
        .iter()
        .filter(|s| roles.contains(&s.role))
        .map(|s| s.points.len())
        .sum()
}

const OBSERVED: [SeriesRole; 4] = [
    SeriesRole::Observed,
    SeriesRole::Censored,
    SeriesRole::Excluded,
    SeriesRole::Aggregate,
];

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn theme() -> Theme {
    Theme::full()
}

/// Fails under: an overlay that draws both endpoints on one axis, an axis labelled with the event
/// document's concentration unit, an endpoint named by its index, a filter the records table or
/// the residuals ignore, a header that does not say which endpoint is followed, or a key that does
/// not step through the endpoints and back to all of them.
#[test]
fn the_workspace_follows_one_endpoint_and_never_puts_two_units_on_one_axis() {
    let bundle = fitted_bundle("follow");
    let mut app = App::open(vec![bundle], theme());
    assert_eq!(
        app.endpoints(),
        [
            ("CONC".to_string(), Some("ug/L".to_string())),
            ("RESPONSE".to_string(), Some("1".to_string()))
        ]
    );
    assert!(app.dispatch("subject", "s01", "palette"));
    assert!(app.dispatch("plot", "observations", "palette"));
    assert_eq!(app.view, MainView::Observations);

    // Every endpoint selected, their units differ: the overlay draws the first, and says why.
    assert_eq!(app.endpoint, None);
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        (spec.y.label.as_str(), spec.y.unit.as_deref()),
        ("CONC", Some("ug/L"))
    );
    assert!(spec.title.ends_with("· CONC"), "{}", spec.title);
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("endpoint CONC only: the endpoints' units differ")),
        "{:?}",
        spec.notes
    );
    assert_eq!(points(&spec, &OBSERVED), observations("s01", "CONC"));
    // One endpoint drawn: its predictions carry no endpoint suffix, and none is named by index.
    for s in &spec.series {
        assert!(!s.name.contains("endpoint"), "{}", s.name);
        assert!(!s.name.contains("RESPONSE"), "{}", s.name);
    }
    assert!(
        points(&spec, &[SeriesRole::Predicted]) > 0,
        "{:?}",
        spec.series
    );
    assert!(
        points(&spec, &[SeriesRole::PopulationPredicted]) > 0,
        "{:?}",
        spec.series
    );

    // The records table keeps every endpoint until one is chosen.
    let subject_records = events()["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["subject"] == "s01")
        .count();
    assert_eq!(app.filtered_records().len(), subject_records);

    // RESPONSE chosen from the palette: its own axis, unit and records; the dose is kept.
    assert!(app.dispatch("endpoint", "RESPONSE", "palette"));
    assert_eq!(app.status, "endpoint RESPONSE (1)");
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        (spec.y.label.as_str(), spec.y.unit.as_deref()),
        ("RESPONSE", Some("1"))
    );
    assert!(!spec.notes.iter().any(|n| n.contains("units differ")));
    assert_eq!(points(&spec, &OBSERVED), observations("s01", "RESPONSE"));
    let records = app.filtered_records();
    assert_eq!(records.len(), observations("s01", "RESPONSE") + 1);
    assert!(records
        .iter()
        .all(|r| r.endpoint.as_ref().is_none_or(|e| e.0 == "RESPONSE")));

    // The residuals follow the selection; with every endpoint they hold both.
    assert!(app.dispatch("plot", "residuals", "palette"));
    let drawn = |app: &App| -> usize {
        app.plot_spec()
            .unwrap()
            .series
            .iter()
            .map(|s| s.points.len())
            .sum()
    };
    let response_residuals = drawn(&app);
    assert!(app.dispatch("endpoint", "all", "palette"));
    let every_residual = drawn(&app);
    assert!(
        0 < response_residuals && response_residuals < every_residual,
        "{response_residuals} of {every_residual}"
    );

    // The header names what is followed; E steps CONC, RESPONSE, then every endpoint.
    let mut terminal = Terminal::new(TestBackend::new(140, 45)).unwrap();
    let screen = draw(&mut app, &mut terminal);
    assert!(
        screen.lines().next().unwrap().contains("every endpoint"),
        "{screen}"
    );
    for expected in [Some("CONC"), Some("RESPONSE"), None] {
        app.handle(Action::Char('E'));
        assert_eq!(app.endpoint.as_deref(), expected);
    }
    app.handle(Action::Char('E'));
    let screen = draw(&mut app, &mut terminal);
    assert!(
        screen.lines().next().unwrap().contains("endpoint CONC"),
        "{screen}"
    );

    // An endpoint the model does not declare is refused with the ones it does.
    assert!(!app.dispatch("endpoint", "NEUTROPHILS", "palette"));
    assert!(app.status.contains("CONC, RESPONSE"), "{}", app.status);
    assert_eq!(app.endpoint.as_deref(), Some("CONC"));

    // The diagnostic record carries the selection.
    let record = mantra_tui::diagnostic::record(&app, false);
    assert_eq!(record["selection"]["endpoint"], "CONC");
}

/// A legend with more series than its rows hold ends with how many it left out (issue #423: a
/// population prediction went unlisted without a word). Fails under a legend that drops the series
/// past its rows silently.
#[test]
fn a_legend_too_long_for_its_rows_says_how_many_series_it_left_out() {
    let bundle = fitted_bundle("legend");
    let mut app = App::open(vec![bundle], theme());
    assert!(app.dispatch("subject", "s01", "palette"));
    assert!(app.dispatch("endpoint", "CONC", "palette"));
    assert!(app.dispatch("plot", "observations", "palette"));
    // A narrow, short terminal: the plot's legend has one row for its several series.
    let mut terminal = Terminal::new(TestBackend::new(40, 20)).unwrap();
    let screen = draw(&mut app, &mut terminal);
    let spec = app.plot_spec().unwrap();
    let mut entries: Vec<(String, SeriesRole)> = Vec::new();
    for s in &spec.series {
        if !entries.iter().any(|(n, r)| *n == s.name && *r == s.role) {
            entries.push((s.name.clone(), s.role));
        }
    }
    let shown = entries
        .iter()
        .filter(|(name, _)| screen.contains(&format!("{name} (")))
        .count();
    assert!(shown < entries.len(), "every entry fits: {screen}");
    assert!(
        screen.contains(&format!("+{} more", entries.len() - shown)),
        "{screen}"
    );
}

/// Endpoints that declare one unit may be drawn together (issue #423), and only they: two endpoints
/// that declare none are never assumed to share one, so the overlay draws the first. With a second
/// endpoint `CONC2` on the same output in the same unit, every endpoint selected puts both on one
/// axis named for the shared unit, each prediction named by its declared endpoint, and `endpoint
/// prev` steps back through them to every endpoint. Fails under an overlay that refuses every
/// endpoint whatever the units, one that treats two undeclared units as one, one that names the
/// shared axis after one endpoint or drops the other's points, or a `prev` that steps forward.
#[test]
fn endpoints_declaring_one_unit_are_drawn_on_one_axis_and_prev_steps_back() {
    let undeclared = fitted_variant(
        "undeclared",
        |model| {
            for endpoint in model["scientific_model"]["endpoints"]
                .as_array_mut()
                .unwrap()
            {
                endpoint.as_object_mut().unwrap().remove("unit");
            }
        },
        |_| {},
    );
    let mut app = App::open(vec![undeclared], theme());
    assert!(app.dispatch("subject", "s01", "palette"));
    assert!(app.dispatch("plot", "observations", "palette"));
    assert_eq!(app.overlay_endpoint(), Some(0));
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        (spec.y.label.as_str(), spec.y.unit.as_deref()),
        ("CONC", None)
    );

    let bundle = fitted_variant(
        "shared",
        |model| {
            // Its own residual parameter: endpoints never share one.
            let parameters = model["scientific_model"]["parameters"]
                .as_array_mut()
                .unwrap();
            let mut sigma = parameters
                .iter()
                .find(|p| p["id"] == "PROP_CP")
                .unwrap()
                .clone();
            sigma["id"] = "PROP_CP2".into();
            parameters.push(sigma);
            let endpoints = model["scientific_model"]["endpoints"]
                .as_array_mut()
                .unwrap();
            let mut second = endpoints[0].clone();
            second["id"] = "CONC2".into();
            second["likelihood"]["sigma_prop"] = "PROP_CP2".into();
            endpoints[1] = second;
        },
        |events| {
            let records = events["records"].as_array_mut().unwrap();
            records.retain(|r| r["endpoint"] != "RESPONSE");
            let copies: Vec<Value> = records
                .iter()
                .filter(|r| r["endpoint"] == "CONC")
                .map(|r| {
                    let mut copy = r.clone();
                    copy["endpoint"] = "CONC2".into();
                    copy
                })
                .collect();
            records.extend(copies);
        },
    );
    let mut app = App::open(vec![bundle], theme());
    assert!(app.dispatch("subject", "s01", "palette"));
    assert!(app.dispatch("plot", "observations", "palette"));
    assert_eq!(app.endpoint, None);
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        (spec.y.label.as_str(), spec.y.unit.as_deref()),
        ("Observation", Some("ug/L"))
    );
    assert!(
        !spec.notes.iter().any(|n| n.contains("units differ")),
        "{:?}",
        spec.notes
    );
    assert_eq!(points(&spec, &OBSERVED), 2 * observations("s01", "CONC"));
    let predicted: Vec<&str> = spec
        .series
        .iter()
        .filter(|s| s.role == SeriesRole::Predicted)
        .map(|s| s.name.as_str())
        .collect();
    assert!(
        predicted.iter().any(|n| n.contains("CONC2"))
            && predicted
                .iter()
                .any(|n| n.contains("CONC") && !n.contains("CONC2")),
        "{predicted:?}"
    );
    for expected in [Some("CONC2"), Some("CONC"), None] {
        assert!(app.dispatch("endpoint", "prev", "palette"));
        assert_eq!(app.endpoint.as_deref(), expected);
    }
}

/// An endpoint with no declared unit is said to have none, never given another's; a model with
/// one endpoint labels the axis with that endpoint's unit and refuses an endpoint choice; and a
/// command the selection cannot run says why. Fails under a status that reports a unit the model
/// does not declare, an axis that drops the one endpoint's unit, or a refusal that names the
/// wrong cause.
#[test]
fn an_undeclared_unit_one_endpoint_and_commands_the_selection_cannot_run_are_said_so() {
    let unitless = fitted_variant(
        "unitless",
        |model| {
            model["scientific_model"]["endpoints"][1]
                .as_object_mut()
                .unwrap()
                .remove("unit");
        },
        |_| {},
    );
    let mut app = App::open(vec![unitless], theme());
    assert!(app.dispatch("endpoint", "RESPONSE", "palette"));
    assert_eq!(app.status, "endpoint RESPONSE (no declared unit)");
    assert!(!app.dispatch("cancel", "", "palette"));
    assert!(
        app.status
            .contains("cancel: the selected artifact is not a job"),
        "{}",
        app.status
    );
    assert!(!app.dispatch("mark", "kept", "palette"));
    assert!(
        app.status
            .contains("mark: the selected artifact is not a project run"),
        "{}",
        app.status
    );

    let single = fitted_variant(
        "single",
        |model| {
            let endpoints = model["scientific_model"]["endpoints"]
                .as_array_mut()
                .unwrap();
            endpoints.retain(|e| e["id"] == "CONC");
        },
        |events| {
            let records = events["records"].as_array_mut().unwrap();
            records.retain(|r| r["endpoint"] != "RESPONSE");
        },
    );
    let mut app = App::open(vec![single], theme());
    assert_eq!(
        app.endpoints(),
        [("CONC".to_string(), Some("ug/L".to_string()))]
    );
    assert!(app.dispatch("subject", "s01", "palette"));
    assert!(app.dispatch("plot", "observations", "palette"));
    let spec = app.plot_spec().unwrap();
    assert_eq!(
        (spec.y.label.as_str(), spec.y.unit.as_deref()),
        ("Observation", Some("ug/L"))
    );
    assert_eq!(points(&spec, &OBSERVED), observations("s01", "CONC"));
    assert!(!app.dispatch("endpoint", "CONC", "palette"));
    assert!(
        app.status.contains("declares one endpoint"),
        "{}",
        app.status
    );

    let mut empty = App::open(Vec::new(), theme());
    assert!(!empty.dispatch("cancel", "", "palette"));
    assert!(
        empty.status.contains("cancel: nothing is opened"),
        "{}",
        empty.status
    );
}
