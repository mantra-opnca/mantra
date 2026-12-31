//! Issue #82, stage 7: the CLI runs the seizure hidden-Markov cohort end to end. The objective is
//! evaluated, the default optimizer fits it with the Monte Carlo metric (reported), the information
//! command names the kinds that work and the Monte Carlo kind runs, the per-record weighted
//! information fails by name instead of returning a wrong number, and the diagnostics report the
//! chain by its own decoding (issue #512).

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
    // Every kind the model has is listed, and none it has not (issue #512).
    let listed = message
        .split("each a different quantity, are ")
        .nth(1)
        .unwrap();
    for kind in ["population_observed_hessian", "subject_score_outer_product"] {
        assert!(listed.contains(kind), "{message}");
    }
    assert!(!listed.contains("conditional_gauss_newton"), "{message}");
}

/// Issue #512: one statistic the chain has none of does not take the report away. Its sections are
/// the ones `mantra decode` gives at the same parameters and seed.
#[test]
fn diagnostics_report_the_chain_and_name_what_it_has_no_residual_of() {
    let (result, output) = run(&["diagnostics"], "hmm-diagnostics");
    assert!(result.status.success(), "{}", stderr(&result));
    let value = report(&output);
    let chains = &value["hidden_chains"];
    let seed = chains["seed"].as_u64().unwrap().to_string();
    let (decoded, decoded_output) = run(&["decode", "--seed", &seed], "hmm-decode");
    assert!(decoded.status.success(), "{}", stderr(&decoded));
    let decoded = report(&decoded_output);
    assert_eq!(chains["endpoints"], decoded["endpoints"]);
    assert_eq!(chains["endpoints"][0]["summary"]["scored_records"], 500);
    assert_eq!(value["subjects"].as_array().unwrap().len(), 20);

    // A row a record, the 20 missing counts included; 500 are scored.
    let rows = value["residuals"].as_array().unwrap();
    assert_eq!(rows.len(), 520);
    let rows: Vec<Value> = rows
        .iter()
        .filter(|row| !row["observation"].is_null())
        .cloned()
        .collect();
    assert_eq!(rows.len(), 500);
    let recorded = |rows: &[Value]| -> Vec<(u64, f64)> {
        rows.iter()
            .map(|row| {
                (
                    row["source_row"].as_u64().unwrap(),
                    row["observation"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    let decoded_rows: Vec<Value> = chains["endpoints"][0]["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|subject| subject["records"].as_array().unwrap().clone())
        .collect();
    assert_eq!(recorded(&rows), recorded(&decoded_rows));
    assert!(rows.iter().all(|row| row["cwres"].is_null()));

    let unavailable: Vec<(&str, &str)> = value["unavailable_sections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                entry["section"].as_str().unwrap(),
                entry["supported_command"].as_str().unwrap_or(""),
            )
        })
        .collect();
    assert!(
        unavailable.contains(&("residuals", "mantra decode MODEL EVENTS")),
        "{unavailable:?}"
    );
    assert!(!value["eta_shrinkage"].as_array().unwrap().is_empty());

    // Asked for by name, a statistic the model has none of is an error and not an empty column.
    let (refused, _) = run(&["diagnostics", "--npde-replicates", "20"], "hmm-npde");
    assert!(!refused.status.success());
    assert!(
        stderr(&refused).contains("npde_replicates") && stderr(&refused).contains("hidden chain"),
        "{}",
        stderr(&refused)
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
