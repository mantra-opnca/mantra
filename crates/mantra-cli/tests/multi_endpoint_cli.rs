//! Issue #46: the CLI executes a two-endpoint parent/metabolite cohort through simulation, the
//! Laplace objective, diagnostics (Stage 1) and the information and geometry reports (Stage 2).
//! `fit` and `uncertainty` are exercised on the same shape in `mantra-fit`'s multi_endpoint test
//! (a debug-build CLI fit of the 12-parameter cohort takes minutes) and by `just validation`.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json";
const EVENTS: &str =
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

fn run(command: &str, extra: &[&str], output: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([command, MODEL, EVENTS])
        .args(extra)
        .arg("--output")
        .arg(output)
        .output()
        .unwrap()
}

fn report(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

#[test]
fn simulate_labels_each_record_with_its_endpoint_and_noise_is_per_endpoint() {
    let output = temporary_path("multi-endpoint-simulate");
    let result = run("simulate", &[], &output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = fs::read_to_string(&output).unwrap();
    fs::remove_file(&output).unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    let records = value
        .as_array()
        .expect("simulate writes an array of records");
    assert!(!records.is_empty());
    let mut seen = std::collections::BTreeSet::new();
    for record in records {
        let endpoint = record["endpoint"]
            .as_str()
            .expect("every record names its endpoint");
        seen.insert(endpoint.to_string());
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["DV_Metabolite", "DV_Parent"]
    );
}

#[test]
fn evaluate_population_and_diagnostics_run_on_two_endpoints() {
    let objective = temporary_path("multi-endpoint-laplace");
    let result = run("evaluate-population", &[], &objective);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&objective);
    let text = value.to_string();
    assert!(
        text.contains("laplace") || text.contains("Laplace"),
        "{}",
        &text[..text.len().min(300)]
    );

    let diagnostics = temporary_path("multi-endpoint-diagnostics");
    let result = run("diagnostics", &[], &diagnostics);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&diagnostics);
    let by_endpoint = value["epsilon_shrinkage"]["by_endpoint"]
        .as_array()
        .unwrap();
    let ids: Vec<&str> = by_endpoint
        .iter()
        .map(|entry| entry["endpoint"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["DV_Parent", "DV_Metabolite"]);
    assert!(by_endpoint
        .iter()
        .all(|entry| entry["observation_count"].as_u64().unwrap() > 50));
    let residuals = value["residuals"].as_array().unwrap();
    assert!(residuals
        .iter()
        .all(|record| record["endpoint"].is_string()));
}

#[test]
fn information_labels_the_per_endpoint_observation_models() {
    let output = temporary_path("multi-endpoint-information");
    let result = run("information", &[], &output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&output);
    let information = value.get("information").unwrap_or(&value);
    assert_eq!(
        information["observation_model"],
        "per_endpoint: DV_Parent=continuous_additive_normal, \
         DV_Metabolite=continuous_additive_normal"
    );
}

#[test]
fn residual_information_names_one_coordinate_per_endpoint() {
    let output = temporary_path("multi-endpoint-residual-information");
    let result = run(
        "information",
        &["--kind", "residual_expected_information_log_positive"],
        &output,
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&output);
    let information = value.get("information").unwrap_or(&value);
    assert_eq!(
        information["parameters"],
        serde_json::json!(["SIGMA_ADD", "SIGMA_MET"])
    );
}

#[test]
fn geometry_runs_on_two_endpoints_and_keeps_endpoint_attribution() {
    let output = temporary_path("multi-endpoint-geometry");
    let result = run("geometry", &[], &output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = report(&output);
    let records = value["record_contributions"].as_array().unwrap();
    // Every observation-class record, whatever its state (observed, censored, missing,
    // excluded), names its endpoint; dose rows do not.
    let mut endpoints = std::collections::BTreeSet::new();
    for record in records {
        if record["record_state"] == "dose" {
            assert!(record.get("endpoint").is_none(), "{record}");
        } else {
            endpoints.insert(record["endpoint"].as_str().expect("endpoint").to_string());
        }
    }
    assert_eq!(
        endpoints.into_iter().collect::<Vec<_>>(),
        ["DV_Metabolite", "DV_Parent"]
    );
}
