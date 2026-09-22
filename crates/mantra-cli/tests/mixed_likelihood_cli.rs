//! Issue #82, stage 5: the CLI executes a zero-inflated Poisson and a CUB cohort through the
//! `mixed_likelihood` likelihood (objective, expected information and a default-optimizer fit).
//! Issue #82, stage 8e: a censored record on a pure inflation mixture (no `exclude`) is now scored
//! by the weight-average of its components' CDFs, rather than rejected outright.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const DIR: &str = "validation/mixed_likelihoods/fixtures";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(command: &str, model: &str, events: &str, label: &str) -> (Output, PathBuf) {
    let output = std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()));
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            command,
            &format!("{DIR}/{model}.model.json"),
            &format!("{DIR}/{events}.events.json"),
        ])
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

fn succeeded(result: &Output) {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn the_laplace_objective_scores_both_mixture_cohorts() {
    for (model, label) in [("zero_inflated_poisson", "zip"), ("cub", "cub")] {
        let (result, output) = run("evaluate-population", model, model, &format!("obj-{label}"));
        succeeded(&result);
        let value = report(&output);
        assert_eq!(value["evaluated_subjects"], 24, "{model}");
        assert_eq!(value["failed_subjects"], 0, "{model}");
        assert!(value["objective"].as_f64().unwrap().is_finite(), "{model}");
    }
}

#[test]
fn expected_information_is_reported_for_a_mixture() {
    // A mixture's Fisher weight is evaluated exactly at run time, so the expected-information
    // paths accept it rather than rejecting it as having no closed form.
    let (result, output) = run(
        "information",
        "zero_inflated_poisson",
        "zero_inflated_poisson",
        "info",
    );
    succeeded(&result);
    let value = report(&output);
    assert_eq!(value["observation_model"], "mixed_likelihood");
    assert_eq!(value["factorization_status"], "spd_cholesky");
}

#[test]
fn the_default_optimizer_fits_a_mixture_and_recovers_the_weight() {
    let (result, output) = run(
        "fit",
        "zero_inflated_poisson",
        "zero_inflated_poisson",
        "fit",
    );
    succeeded(&result);
    let value = report(&output);
    assert_eq!(value["converged"], true);
    assert_eq!(
        value["optimizer"],
        "riemannian_trust_region_product_manifold"
    );
    let estimate = value["model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "LOGIT_ZERO")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    // True -0.7; 24 subjects x 6 counts leave a wide interval, so this only rejects a fit that
    // never moved or moved to the wrong sign of inflation.
    assert!(
        (-1.6..0.2).contains(&estimate),
        "LOGIT_ZERO estimate {estimate}"
    );
}

#[test]
fn a_censored_record_on_a_pure_mixture_is_scored_not_rejected() {
    // A hurdle's truncated CDF stays a documented remaining gap (rejected explicitly, unit-tested
    // in `mantra-engine`'s `mixed_likelihood_library.rs`); this fixture's zero-inflated Poisson has
    // no `exclude`, so its censored record is now scored.
    let (result, output) = run(
        "evaluate-population",
        "zero_inflated_poisson",
        "zero_inflated_poisson_censored",
        "censored",
    );
    succeeded(&result);
    let value = report(&output);
    assert_eq!(value["failed_subjects"], 0);
    assert!(value["objective"].as_f64().unwrap().is_finite());
}
