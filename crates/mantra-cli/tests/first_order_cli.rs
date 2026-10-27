//! The `FirstOrderGaussianContinuous` objective on the command line (issue #305).

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/design_information/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/design_information/fixtures/oral.events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn evaluate_population_reports_the_named_first_order_objective() {
    let report = stdout_json(&mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--population-objective",
        "first-order-gaussian-continuous",
    ]));
    assert_eq!(
        report["schema_version"],
        "mantra.first-order-evaluation/v1alpha1"
    );
    let evaluation = &report["evaluation"];
    assert_eq!(
        evaluation["declaration"]["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert_eq!(evaluation["declaration"]["model_fisher_variant"], "full");
    let parameters = evaluation["layout"]["parameters"].as_array().unwrap().len();
    assert_eq!(evaluation["score"].as_array().unwrap().len(), parameters);
    assert_eq!(
        evaluation["fisher"]["values"].as_array().unwrap().len(),
        parameters
    );
    assert!(evaluation["value"].as_f64().unwrap().is_finite());

    let block = stdout_json(&mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--population-objective",
        "first-order-gaussian-continuous",
        "--first-order-information",
        "block-diagonal",
    ]));
    assert_eq!(
        block["evaluation"]["declaration"]["model_fisher_variant"],
        "block_diagonal"
    );
    assert_eq!(block["evaluation"]["value"], evaluation["value"]);
}

#[test]
fn a_first_order_variant_without_the_first_order_objective_is_refused() {
    let output = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--first-order-information",
        "full",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--first-order-information applies only"),
        "{stderr}"
    );
}

#[test]
fn a_censored_record_leaves_an_incomplete_evaluation_with_every_subject_counted() {
    let report = stdout_json(&mantra(&[
        "evaluate-population",
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral.events.json",
        "--population-objective",
        "first-order-gaussian-continuous",
    ]));
    let evaluation = &report["evaluation"];
    assert!(evaluation.get("value").is_none());
    let failures = evaluation["failures"].as_array().unwrap();
    assert!(!failures.is_empty());
    assert_eq!(failures[0]["code"], "unsupported_record");
    assert_eq!(failures[0]["record_state"], "censored");
    let total = evaluation["total_subjects"].as_u64().unwrap() as usize;
    assert_eq!(
        evaluation["subjects"].as_array().unwrap().len() + failures.len(),
        total
    );
}
