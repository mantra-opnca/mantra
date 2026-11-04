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

/// Issue #216: `--held-request` holds what a fit holds, so the operator's coordinates are the
/// fit's. A reference weight read as `CL (W / WREF)^BWCL` trades exactly with `CL`: free, it is a
/// null of every design; held, as a fit holds it, the null is gone and so is its coordinate.
#[test]
fn a_held_request_holds_the_fit_s_held_parameters_in_the_assessed_plan() {
    let dir = std::env::temp_dir().join(format!(
        "mantra-identifiability-held-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let request = dir.join("request.json");
    std::fs::write(
        &request,
        r#"{"schema_version": "mantra.identifiability-request/v1alpha1", "mode": "pre_fit_design",
            "operator": {"kind": "eta_zero_expected_fim"}}"#,
    )
    .unwrap();
    let held = dir.join("held.json");
    std::fs::write(
        &held,
        r#"{"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": "WREF"}]}"#,
    )
    .unwrap();
    let model = "../../validation/covariate_trajectories/fixtures/exponential_curve_pk.model.json";
    let events =
        "../../validation/covariate_trajectories/fixtures/exponential_curve_pk.events.json";
    let names = |report: &Value| -> Vec<String> {
        report["operator"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_string())
            .collect()
    };
    let free = report(run(model, events, request.to_str().unwrap(), &[]));
    assert!(names(&free).iter().any(|n| n.contains("WREF")));
    let null = &free["points"][0]["null_combinations"][0]["terms"];
    assert!(
        null.as_array()
            .unwrap()
            .iter()
            .any(|t| t["parameter"].as_str().unwrap().contains("WREF")),
        "{null}"
    );
    let held_report = report(run(
        model,
        events,
        request.to_str().unwrap(),
        &["--held-request", held.to_str().unwrap()],
    ));
    assert!(!names(&held_report).iter().any(|n| n.contains("WREF")));
    assert!(
        held_report["points"][0]["spectrum"]["null_dimension"]
            .as_u64()
            .unwrap()
            < free["points"][0]["spectrum"]["null_dimension"]
                .as_u64()
                .unwrap()
    );
}
