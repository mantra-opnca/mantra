//! Issue #82, stage 6: the CLI executes a binary Markov cohort through the `observed_lag_likelihood`
//! (objective, conditional expected information and a default-optimizer fit), the objective sees the
//! lag (a model with no persistence scores the same data worse), and a censored record fails by name
//! instead of being skipped.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const DIR: &str = "validation/observed_lag_likelihoods/fixtures";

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

fn objective(model: &str, label: &str) -> f64 {
    let (result, output) = run("evaluate-population", model, "binary_markov", label);
    succeeded(&result);
    let value = report(&output);
    assert_eq!(value["evaluated_subjects"], 24, "{model}");
    assert_eq!(value["failed_subjects"], 0, "{model}");
    value["objective"].as_f64().unwrap()
}

#[test]
fn the_objective_sees_the_lag() {
    // The cohort is drawn with a persistence coefficient of 1.2. Scoring it under the model with
    // that coefficient must beat the same model with none; a lag-blind implementation scores both
    // identically.
    let persistent = objective("binary_markov", "obj-persistent");
    let flat = objective("binary_markov_no_persistence", "obj-flat");
    assert!(persistent.is_finite() && flat.is_finite());
    assert!(
        persistent < flat - 5.0,
        "persistence 1.2: {persistent}, none: {flat}"
    );
}

#[test]
fn expected_information_is_reported_and_labelled_conditional_on_the_lag() {
    let (result, output) = run("information", "binary_markov", "binary_markov", "info");
    succeeded(&result);
    let value = report(&output);
    let label = value["observation_model"].as_str().unwrap();
    assert!(
        label.starts_with("observed_lag_likelihood")
            && label.contains("conditional on the realised previous observation"),
        "{label}"
    );
    assert_eq!(value["factorization_status"], "spd_cholesky");
}

#[test]
fn the_default_optimizer_fits_a_chain_and_recovers_the_persistence() {
    let (result, output) = run(
        "fit",
        "binary_markov_no_persistence",
        "binary_markov",
        "fit",
    );
    succeeded(&result);
    let value = report(&output);
    assert_eq!(
        value["optimizer"],
        "riemannian_trust_region_product_manifold"
    );
    let estimate = value["model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "BETA")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    // True 1.2, start 0; 24 subjects of 11 scored records leave a wide interval, so this only
    // rejects a fit that never moved or moved to the wrong sign of persistence.
    assert!(
        (0.4..2.2).contains(&estimate),
        "BETA estimate {estimate} (started at 0)"
    );
}

#[test]
fn a_censored_record_on_a_lagged_likelihood_fails_on_a_non_integer_threshold() {
    // Issue #82, stage 8e: every branch here is `bernoulli`, which now has its own elementary CDF
    // (stage 8b), so `observed_lag_likelihood` no longer rejects censoring by kind. This fixture's
    // `lloq = 0.5` is not an integer, though, and `bernoulli`'s CDF is exact only at one (the
    // grammar has no `floor`); that domain check is what still fails this record, not a blanket
    // "no censoring support" rejection.
    let (result, output) = run(
        "evaluate-population",
        "binary_markov",
        "binary_markov_censored",
        "censored",
    );
    assert!(!result.status.success(), "the censored record must fail");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("log expression received a non-positive value"),
        "{stderr}"
    );
    let _ = fs::remove_file(&output);
}

#[test]
fn a_worked_example_without_pk_recovers_seizure_clustering() {
    // Weekly seizure counts: a `generic_ode` baseline rate relaxes from R0 to a plateau RINF (a
    // treatment-onset curve, no drug concentration anywhere), and each week's count raises the next
    // week's expected count by RHO (clustering). Two weeks are missing for half the subjects, so the
    // chain restarts there. Fitting from RHO = 0 must find the clustering the data were drawn with
    // (0.35) and beat the model that has none.
    let (result, output) = run(
        "fit",
        "seizure_clustering_no_clustering",
        "seizure_clustering",
        "seizure-fit",
    );
    succeeded(&result);
    let value = report(&output);
    assert_eq!(value["converged"], true);
    let estimate = |id: &str| {
        value["model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let rho = estimate("RHO");
    assert!(
        (0.2..0.55).contains(&rho),
        "RHO estimate {rho} (truth 0.35, start 0)"
    );
    assert!(
        (estimate("RINF") - 2.5).abs() < 0.8,
        "RINF {}",
        estimate("RINF")
    );

    let objective = |model: &str, label: &str| {
        let (result, output) = run("evaluate-population", model, "seizure_clustering", label);
        succeeded(&result);
        report(&output)["objective"].as_f64().unwrap()
    };
    assert!(
        objective("seizure_clustering", "sz-cluster")
            < objective("seizure_clustering_no_clustering", "sz-flat") - 5.0
    );
}
