//! `mantra generate-events` through the binary (issue #470): the documented request, what reads
//! its result, the check that draws nothing, and the project's record of it.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn succeed(args: &[&str]) -> Vec<u8> {
    let output = run(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn refused(args: &[&str]) -> String {
    let output = run(args);
    assert!(!output.status.success(), "{args:?} succeeded");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// An empty folder of this test's own.
fn temporary(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantra-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

const REQUEST: &str = "crates/mantra-cli/tests/fixtures/virtual_population.request.json";
const REPORT: &str = "crates/mantra-cli/tests/fixtures/virtual_population.report.json";
const MODEL: &str = "fixtures/neural_covariate.model.json";

/// Regenerate the committed report with this test's own arguments when the contract changes.
#[test]
fn a_request_becomes_events_that_simulate_and_a_project_read() {
    let directory = temporary("generate-events");
    let at = |name: &str| directory.join(name);
    let text = |path: &Path| path.to_str().unwrap().to_owned();
    let (events, report) = (text(&at("events.json")), text(&at("report.json")));
    succeed(&[
        "generate-events",
        REQUEST,
        "--model",
        MODEL,
        "--output",
        &events,
        "--report-output",
        &report,
    ]);
    assert_eq!(read(&at("report.json")), read(&root().join(REPORT)));
    // Without `--output` the events are what stdout has.
    let printed: Value = serde_json::from_slice(&succeed(&["generate-events", REQUEST])).unwrap();
    assert_eq!(printed, read(&at("events.json")));

    let simulated = succeed(&["simulate", MODEL, &events]);
    let simulated: Value = serde_json::from_slice(&simulated).unwrap();
    assert!(simulated.to_string().contains("daily-40"));

    let project = text(&at("store"));
    succeed(&["project", "init", &project, "--name", "virtual"]);
    let add = |request: &str, report: &str| {
        run(&[
            "project",
            "add-data",
            "--project",
            &project,
            &events,
            "--request",
            request,
            "--report",
            report,
        ])
    };
    let mut other = read(&root().join(REQUEST));
    other["seed"] = 1.into();
    std::fs::write(at("other.json"), other.to_string()).unwrap();
    let output = add(&text(&at("other.json")), &report);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("the report is of another request"));
    let mut altered = read(&at("report.json"));
    altered["events_fingerprint"] = "0".into();
    std::fs::write(at("altered.json"), altered.to_string()).unwrap();
    let output = add(REQUEST, &text(&at("altered.json")));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("the report is of other events"));

    let output = add(REQUEST, &report);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let recorded: Value = serde_json::from_slice(&output.stdout).unwrap();
    let generated = &recorded["data"]["generated_from"];
    for (part, kind) in [
        ("request", "virtual_population_request"),
        ("report", "virtual_population_report"),
    ] {
        let id = generated[part].as_str().unwrap();
        let held = succeed(&["project", "ls", "--project", &project, "--kind", "data"]);
        let held: Value = serde_json::from_slice(&held).unwrap();
        let artifact = held["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|artifact| artifact["data_id"] == id)
            .unwrap_or_else(|| panic!("{id} is not in {held}"));
        assert_eq!(artifact["kind"], kind);
    }
    succeed(&["project", "verify", "--project", &project]);
    // The report can name source subjects, so an export that withholds data withholds it.
    let archive = at("archive");
    succeed(&[
        "project",
        "export",
        "--project",
        &project,
        "--archive",
        &text(&archive),
        "--withhold-data",
    ]);
    let mut archived = String::new();
    let mut folders = vec![archive];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                archived += &String::from_utf8_lossy(&std::fs::read(path).unwrap());
            }
        }
    }
    let held = |needle: &str| archived.contains(needle);
    assert!(held("mantra.virtual-population-request/v1alpha1"));
    assert!(!held("mantra.virtual-population-report/v1alpha1"));
    // A report beside neither its request nor a source would be dropped.
    let error = refused(&[
        "project",
        "add-data",
        "--project",
        &project,
        &events,
        "--report",
        &report,
    ]);
    assert!(error.contains("recorded nowhere"), "{error}");
    std::fs::remove_dir_all(&directory).unwrap();
}

/// `design-sampling` reads the same design from a generated document as from the hand-written one.
#[test]
fn a_generated_design_is_one_design_sampling_reads() {
    let directory = temporary("generate-design");
    let at = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    let fixtures = "validation/design_sampling/fixtures";
    let mut design = read(&root().join(fixtures).join("oral.design-request.json"));
    design["search"]["comparators"]["grid_points"] = 8.into();
    design["search"]["comparators"]["euclidean"] = false.into();
    design["search"]["starts"] = 4.into();
    design["simulation_estimation"]["replicates"] = 16.into();
    std::fs::write(at("design.json"), design.to_string()).unwrap();
    let request = json!({
        "schema_version": "mantra.virtual-population-request/v1alpha1",
        "seed": 0,
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "arms": [{"id": "subject", "subjects": 24,
                  "dosing": [{"administration": "extravascular", "amount": 100.0, "start": 0.0,
                              "doses": 1}],
                  "sampling": [{"times": {"kind": "listed", "times": [2.0, 6.0, 12.0]},
                                "placeholder_value": 1.0}]}],
        "covariates": [],
    });
    std::fs::write(at("request.json"), request.to_string()).unwrap();
    let model = format!("{fixtures}/oral.model.json");
    succeed(&[
        "generate-events",
        &at("request.json"),
        "--model",
        &model,
        "--output",
        &at("events.json"),
    ]);
    let optimum = |events: &str| {
        let report = succeed(&["design-sampling", &model, events, &at("design.json")]);
        let report: Value = serde_json::from_slice(&report).unwrap();
        report["search"].clone()
    };
    let generated = optimum(&at("events.json"));
    assert!(generated.is_object(), "{generated}");
    assert_eq!(generated, optimum(&format!("{fixtures}/oral.events.json")));
    std::fs::remove_dir_all(&directory).unwrap();
}

/// The check and the command refuse for the same reason, and a refusal writes no events.
#[test]
fn a_request_is_checked_against_a_model_without_a_draw() {
    let directory = temporary("generate-check");
    let path = directory.join("request.json");
    let check = |body: &Value| {
        std::fs::write(&path, body.to_string()).unwrap();
        let context = format!("model={MODEL}");
        let output = run(&[
            "document",
            "check",
            "--file",
            path.to_str().unwrap(),
            "--context",
            &context,
            "--format",
            "json",
        ]);
        (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
        )
    };
    let mut body = read(&root().join(REQUEST));
    let (ok, text) = check(&body);
    assert!(ok, "{text}");

    body["covariates"].as_array_mut().unwrap().pop();
    body.as_object_mut().unwrap().remove("correlation");
    let (ok, text) = check(&body);
    assert!(
        !ok && text.contains("virtual_population_not_for_model"),
        "{text}"
    );
    assert!(text.contains("AGE"), "{text}");
    let events = directory.join("events.json");
    let error = refused(&[
        "generate-events",
        path.to_str().unwrap(),
        "--model",
        MODEL,
        "--output",
        events.to_str().unwrap(),
    ]);
    assert!(error.contains("AGE") && !events.exists(), "{error}");

    body["arms"][0]["subjects"] = json!(0);
    let (ok, text) = check(&body);
    assert!(!ok && text.contains("virtual_population_invalid"), "{text}");
    std::fs::remove_dir_all(&directory).unwrap();
}

/// Issue #478: a scheduled sample without a value is simulated as a missing record, which has a
/// prediction and no observation. The plots draw nothing of it by default and say why, and draw
/// the predictions on request, labelled as such; the simulation itself is not changed.
#[test]
fn a_generated_population_is_plotted_by_its_predictions_on_request() {
    let directory = temporary("generate-events-envelope");
    let text = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    let (events, simulation) = (text("events.json"), text("simulation.json"));
    succeed(&[
        "generate-events",
        REQUEST,
        "--model",
        MODEL,
        "--output",
        &events,
    ]);
    succeed(&[
        "simulate",
        MODEL,
        &events,
        "--replicates",
        "12",
        "--seed",
        "1",
        "--output",
        &simulation,
    ]);
    let report = read(Path::new(&simulation));
    let records = report["records"].as_array().unwrap();
    assert!(records
        .iter()
        .all(|r| r["record_state"] == "missing" && r["simulated_observation"].is_null()));
    let plot = |kind: &str, extra: &[&str]| -> Value {
        let mut args = vec!["plot", kind, &simulation];
        args.extend_from_slice(extra);
        serde_json::from_slice(&succeed(&args)).unwrap()
    };
    let rows = |figure: &Value| -> usize {
        figure["tables"].as_array().map_or(0, |tables| {
            tables
                .iter()
                .map(|t| {
                    let first = &t["columns"][0];
                    ["data", "codes"]
                        .iter()
                        .find_map(|k| first.get(k).or(first["values"].get(k)))
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len)
                })
                .sum()
        })
    };
    for kind in ["envelope", "simulation"] {
        let plain = plot(kind, &[]);
        assert_eq!(plain["y"]["label"], "Simulated observation");
        assert_eq!(rows(&plain), 0, "{kind}");
        assert!(plain["notes"].to_string().contains("--values predictions"));
        let drawn = plot(kind, &["--values", "predictions"]);
        assert_eq!(drawn["y"]["label"], "Prediction (without residual noise)");
        assert!(rows(&drawn) > 0, "{kind}");
        assert!(!drawn["notes"].to_string().contains("no simulated value"));
        if kind == "simulation" {
            assert_eq!(rows(&drawn), records.len());
        }
    }
    let _ = std::fs::remove_dir_all(&directory);
}
