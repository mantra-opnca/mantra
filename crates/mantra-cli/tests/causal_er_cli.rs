//! Issue #281: `mantra causal-er` reads a popPK package, its fit, the events and a request, and
//! writes the report the library computes; a fit of another package and an invalid request are
//! refused by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const FIXTURES: &str = "validation/causal_er/fixtures";

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn causal_er(model: &str, request: &str, extra: &[&str]) -> Output {
    causal_er_with_fit(model, request, &fixture("dose.fit.json"), extra)
}

fn causal_er_with_fit(model: &str, request: &str, fit: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["causal-er", model, &fixture("dose.events.json"), request])
        .args(["--fit", fit])
        .args(extra)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_command_writes_the_committed_fixture_report() {
    let output = causal_er(
        &fixture("dose.model.json"),
        &fixture("dose.request.json"),
        &[],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let committed: Value =
        serde_json::from_slice(&fs::read(root().join(fixture("dose.report.json"))).unwrap())
            .unwrap();
    assert_eq!(report["schema_version"], "mantra.causal-er-report/v1alpha1");
    // The estimate is a function of the inputs alone: the CLI adds nothing to what the library
    // computed when the fixture report was written.
    assert_eq!(report["grids"], committed["grids"]);
    assert_eq!(
        report["identifying_functional"],
        committed["identifying_functional"]
    );
    assert_eq!(
        report["monte_carlo_approximation"],
        committed["monte_carlo_approximation"]
    );

    let path = std::env::temp_dir().join(format!("mantra-causal-er-{}.json", std::process::id()));
    let written = causal_er(
        &fixture("dose.model.json"),
        &fixture("dose.request.json"),
        &["--output", path.to_str().unwrap()],
    );
    assert!(written.status.success(), "{}", stderr(&written));
    let from_file: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(from_file["grids"], report["grids"]);
}

#[test]
fn a_fit_of_another_package_is_refused_by_name() {
    // The dose scenario's fit read against the PK scenario's package (clearance reads the
    // biomarker): its estimates are of another model.
    let output = causal_er(&fixture("pk.model.json"), &fixture("pk.request.json"), &[]);
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("fit result does not match the supplied model package structure"),
        "{message}"
    );
}

#[test]
fn a_fit_bundle_of_another_package_is_refused_by_its_hash() {
    // A verified run bundle records the package it was fitted from; its estimates are of that
    // model, not of the one given.
    let output = causal_er_with_fit(
        &fixture("dose.model.json"),
        &fixture("dose.request.json"),
        "validation/run-bundle/golden_bundle",
        &[],
    );
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("was fitted from a package with semantic hash")
            && message.contains("its estimates are of another model"),
        "{message}"
    );
}

#[test]
fn an_occasion_level_fit_is_refused_by_name() {
    // Exposure is imputed at each subject's single-level conditional mode; an occasion-level fit
    // has no such mode.
    let output = causal_er_with_fit(
        &fixture("dose.model.json"),
        &fixture("dose.request.json"),
        "validation/random_effect_transforms/kappa/reports/fit_occasion_identity.json",
        &[],
    );
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("reads exposure from a single-level popPK fit")
            && message.contains("Occasion"),
        "{message}"
    );
}

#[test]
fn an_invalid_request_is_refused_before_any_work() {
    let mut request: Value =
        serde_json::from_slice(&fs::read(root().join(fixture("dose.request.json"))).unwrap())
            .unwrap();
    request["factorization"]["markov_order"] = Value::from(2);
    let path = std::env::temp_dir().join(format!(
        "mantra-causal-er-request-{}.json",
        std::process::id()
    ));
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = causal_er(&fixture("dose.model.json"), path.to_str().unwrap(), &[]);
    fs::remove_file(&path).unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("markov_order"),
        "{}",
        stderr(&output)
    );
}
