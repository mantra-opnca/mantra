//! Issue #82, stage 7: the CLI runs the seizure hidden-Markov cohort end to end. The objective is
//! evaluated, the default optimizer fits it with the Monte Carlo metric (reported), the information
//! command names the kind that works and the Monte Carlo kind runs, and the per-record weighted
//! information and the diagnostics fail by name instead of returning a wrong number.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json";
const EVENTS: &str = "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str], label: &str) -> (Output, PathBuf) {
    let output = std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()));
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .arg(MODEL)
        .arg(EVENTS)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    (result, output)
}

fn report(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

fn stderr(result: &Output) -> String {
    String::from_utf8_lossy(&result.stderr).to_string()
}

#[test]
fn the_objective_evaluates_every_subject() {
    let (result, output) = run(&["evaluate-population"], "hmm-objective");
    assert!(result.status.success(), "{}", stderr(&result));
    let value = report(&output);
    assert_eq!(value["failed_subjects"], 0);
    assert_eq!(value["evaluated_subjects"], 20);
    assert!(value["objective"].as_f64().unwrap().is_finite());
}

#[test]
fn the_monte_carlo_information_kind_runs_and_the_weighted_kind_names_it() {
    let (result, output) = run(
        &[
            "information",
            "--kind",
            "monte_carlo_expected_fim",
            "--samples",
            "8",
        ],
        "hmm-mc-info",
    );
    assert!(result.status.success(), "{}", stderr(&result));
    let value = report(&output);
    assert_eq!(value["kind"], "monte_carlo_expected_fim");
    assert_eq!(value["observation_model"], "hidden_markov_likelihood");

    let (result, _) = run(&["information"], "hmm-weighted-info");
    assert!(!result.status.success());
    let message = stderr(&result);
    assert!(
        message.contains("monte_carlo_expected_fim") && message.contains("per-record"),
        "{message}"
    );
}

#[test]
fn diagnostics_are_rejected_by_name() {
    let (result, _) = run(&["diagnostics"], "hmm-diagnostics");
    assert!(!result.status.success());
    assert!(
        stderr(&result).contains("hidden_markov_likelihood"),
        "{}",
        stderr(&result)
    );
}

#[test]
fn the_default_fit_reports_its_metric_source() {
    let (result, output) = run(&["fit", "--max-iterations", "3"], "hmm-fit");
    assert!(result.status.success(), "{}", stderr(&result));
    let value = report(&output);
    assert!(
        value["metric"]
            .as_str()
            .unwrap()
            .contains("Monte Carlo score outer product"),
        "{}",
        value["metric"]
    );
    // How the fit's own metric was built is provenance, not a boundary finding (issue #390).
    let mentions = |key: &str| {
        value[key].as_array().is_some_and(|lines| {
            lines.iter().any(|line| {
                line.as_str()
                    .unwrap()
                    .contains("Monte Carlo score outer product")
            })
        })
    };
    assert!(mentions("fit_metric_provenance"), "{value}");
    assert!(!mentions("boundary_diagnostics"), "{value}");
}
