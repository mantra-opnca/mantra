//! Issue #61: the `identifiability` command reports the library's content, validates against the
//! generated schemas' contract constants, is invariant to the thread count, and refuses a request
//! whose mode disagrees with the supplied artifacts.

use serde_json::Value;
use std::process::{Command, Output};

const FIXTURES: &str = "../../validation/identifiability_design/fixtures";
const ORAL: &str = "../../validation/design_sampling/fixtures";

fn run(model: &str, events: &str, request: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["identifiability", model, events, "--request", request])
        .args(extra)
        .output()
        .unwrap()
}

fn report(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn exact_null_design_is_reported_with_its_combination() {
    let report = report(run(
        &format!("{FIXTURES}/amount_one_compartment.model.json"),
        &format!("{FIXTURES}/amount_one_compartment.events.json"),
        &format!("{FIXTURES}/amount_one_compartment.eta_zero.request.json"),
        &[],
    ));
    assert_eq!(
        report["schema_version"],
        "mantra.identifiability-report/v1alpha1"
    );
    assert_eq!(report["state"], "locally_unidentifiable_under_design");
    let point = &report["points"][0];
    assert_eq!(point["spectrum"]["null_dimension"], 1);
    assert_eq!(
        point["null_combinations"][0]["terms"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    // the hashes and the complete operator declaration are present
    for key in [
        "model_hash",
        "event_fingerprint",
        "request_hash",
        "engine_version",
    ] {
        assert!(report["lineage"][key].as_str().unwrap().len() > 3, "{key}");
    }
    for key in [
        "chart",
        "expectation",
        "random_effect_treatment",
        "observation_model",
        "censoring_treatment",
    ] {
        assert!(
            !report["operator"][key].as_str().unwrap().is_empty(),
            "{key}"
        );
    }
    assert!(report["limitations"].as_array().unwrap().len() >= 4);
}

#[test]
fn thread_count_does_not_change_the_report() {
    let request = format!("{FIXTURES}/oral.monte_carlo.request.json");
    let model = format!("{ORAL}/oral.model.json");
    let events = format!("{ORAL}/oral.events.json");
    let one = run(&model, &events, &request, &["--threads", "1"]);
    let four = run(&model, &events, &request, &["--threads", "4"]);
    assert_eq!(one.stdout, four.stdout);
}

#[test]
fn mode_and_fit_report_must_agree() {
    let model = format!("{ORAL}/oral.model.json");
    let events = format!("{ORAL}/oral.events.json");
    let request = format!("{FIXTURES}/oral.eta_zero.request.json");
    let output = run(
        &model,
        &events,
        &request,
        &["--fit-report", "nonexistent.json"],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("pre_fit_design"));
}
