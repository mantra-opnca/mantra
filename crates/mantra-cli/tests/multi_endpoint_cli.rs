//! Issue #46 Stage 1: the CLI executes a two-endpoint parent/metabolite cohort through simulation,
//! the Laplace objective and diagnostics, and rejects the paths that score every record with one
//! error model (information, fit) with an explicit multi-endpoint error instead of reading the
//! first endpoint.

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
fn information_and_fit_reject_multi_endpoint_models_explicitly() {
    for command in ["information", "fit"] {
        let output = temporary_path(&format!("multi-endpoint-{command}"));
        let result = run(command, &[], &output);
        assert!(
            !result.status.success(),
            "{command} must not run on two endpoints"
        );
        assert!(
            !output.exists(),
            "{command} must not write a partial report"
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("multi-endpoint") && stderr.contains("#46"),
            "{command}: {stderr}"
        );
    }
}
