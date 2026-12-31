//! Issue #501: `mantra geometric-residuals` and a `geometric_distance` endpoint through the
//! commands that carry one, and the readers that refuse either by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const FIXTURES: &str = "validation/geometric_residuals/fixtures";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const ADDITIVE: &str = "validation/basic/fixtures/simple_initial.model.json";

fn mantra(args: &[&str]) -> Output {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap()
}

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(output.status.success(), "{args:?}: {}", stderr(&output));
    serde_json::from_slice(&output.stdout).unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn numbers<'a>(report: &'a Value, field: &'a str) -> Vec<f64> {
    let records = report["records"].as_array().unwrap();
    records.iter().map(|r| r[field].as_f64().unwrap()).collect()
}

/// A fit under the law, and its records measured at the fit's own estimates.
#[test]
fn a_model_with_the_law_is_fitted_and_measured_at_its_estimates() {
    let dir = std::env::temp_dir().join(format!("mantra-geometric-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let model = fixture("oral_distance.model.json");
    let fit_path = dir.join("fit.json");
    let fit_path = fit_path.to_str().unwrap();
    let start = json(&["evaluate-population", &model, EVENTS]);
    let output = mantra(&[
        "fit",
        &model,
        EVENTS,
        "--optimizer",
        "bfgs",
        "--max-iterations",
        "8",
        "--no-uncertainty",
        "--output",
        fit_path,
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let fit: Value = serde_json::from_slice(&fs::read(fit_path).unwrap()).unwrap();
    assert_eq!(start["objective_name"], "LaplaceContinuous");
    assert_eq!(
        fit["population_evaluation"]["objective_name"],
        "LaplaceContinuous"
    );
    assert!(fit["objective"].as_f64().unwrap() < start["objective"].as_f64().unwrap() - 1.0);

    let request = fixture("model_geometry.request.json");
    let at_start = json(&["geometric-residuals", &model, EVENTS, &request]);
    let fitted = json(&[
        "geometric-residuals",
        &model,
        EVENTS,
        &request,
        "--fit",
        fit_path,
    ]);
    // Knots are internal: the records are the file's own.
    assert_eq!(fitted["records"].as_array().unwrap().len(), 64);
    assert_eq!(fitted["counts"]["observed"], 64);
    assert_ne!(
        fitted["metric"]["dispersion"],
        at_start["metric"]["dispersion"]
    );
    for record in fitted["records"].as_array().unwrap() {
        let probability = record["law"]["probability"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&probability));
    }

    // Issue #512: the diagnostics carry the same measurements, record by record, and say which
    // residuals the law has none of.
    let diagnostics = json(&["diagnostics", &model, EVENTS]);
    let section = &diagnostics["geometric_distance"][0];
    assert_eq!(section["records"], at_start["records"]);
    assert_eq!(section["counts"], at_start["counts"]);
    assert_eq!(diagnostics["residuals"].as_array().unwrap().len(), 64);
    assert!(diagnostics["unavailable_sections"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["section"] == "residuals"
            && entry["supported_command"] == "mantra geometric-residuals MODEL EVENTS REQUEST"));
    // A command that cannot carry the law says so by name.
    let refused = mantra(&["information", &model, EVENTS]);
    assert!(!refused.status.success());
    let message = stderr(&refused);
    assert!(message.contains("a geometric_distance"), "{message}");
    fs::remove_dir_all(&dir).unwrap();
}

/// The minimum-distance curve lowers its own loss, is not the additive fit, and is no fit result.
#[test]
fn a_minimum_distance_fit_is_a_loss_and_never_read_as_a_likelihood() {
    let request = fixture("minimum_distance.request.json");
    let report = json(&["geometric-residuals", ADDITIVE, EVENTS, &request]);
    let fit = &report["fit"];
    assert_eq!(fit["objective"], "MinimumDistanceLoss");
    assert_eq!(fit["converged"], true, "{fit}");
    assert!(fit["loss"].as_f64().unwrap() < fit["start_loss"].as_f64().unwrap());
    assert!(fit["uncertainty"].is_string());
    let sum: f64 = numbers(&report, "distance").iter().map(|d| d * d).sum();
    assert!((sum - fit["loss"].as_f64().unwrap()).abs() < 1e-8 * sum);
    for name in ["aic", "bic", "standard_error", "covariance"] {
        assert!(
            !report.to_string().contains(&format!("\"{name}\"")),
            "{name}"
        );
    }
    let path = std::env::temp_dir().join(format!("mantra-md-{}.json", std::process::id()));
    fs::write(&path, report.to_string()).unwrap();
    let refused = mantra(&[
        "uncertainty",
        ADDITIVE,
        EVENTS,
        "--fit-result",
        path.to_str().unwrap(),
    ]);
    fs::remove_file(&path).unwrap();
    assert!(!refused.status.success());
}

/// A simulation draws from the law, and only at the records of the design.
#[test]
fn a_simulation_draws_responses_and_never_a_knot() {
    let model = fixture("oral_distance.model.json");
    let run = |seed: &str| {
        json(&[
            "simulate",
            &model,
            EVENTS,
            "--replicates",
            "2",
            "--seed",
            seed,
        ])
    };
    let report = run("5");
    assert_eq!(report["records"].as_array().unwrap().len() % 64, 0);
    assert_eq!(report, run("5"));
    assert_ne!(report, run("6"));
}

#[test]
fn a_request_that_does_not_match_its_model_is_refused() {
    let request = fixture("model_geometry.request.json");
    let refused = mantra(&["geometric-residuals", ADDITIVE, EVENTS, &request]);
    assert!(!refused.status.success());
    let message = stderr(&refused);
    assert!(
        message.contains("does not declare a geometric_distance likelihood"),
        "{message}"
    );
}
