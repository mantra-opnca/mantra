//! Issue #57: the event-time operator in a pre-fit assessment. A hazard `H0 exp(B1 X)` informs both
//! coordinates only where the design holds both arms, and a subject still event-free at the end of
//! follow-up is part of the expectation, never a censored record the operator approximates.

mod support;

use mantra_identifiability::*;
use serde_json::{json, Value};
use support::*;

fn model() -> String {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "arm-hazard",
            "parameters": [
                {"id": "H0", "value": 0.05, "unit": {"symbol": "1/h"}, "domain": "positive",
                    "role": "structural"},
                {"id": "B1", "value": 0.6, "unit": {"symbol": "1"}, "domain": "real",
                    "role": "structural"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.2]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"}, "expression":
                {"op": "multiply", "args": [{"op": "fixed", "id": "H0"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "multiply", "args": [{"op": "fixed", "id": "B1"},
                            {"op": "covariate", "id": "X"}]},
                        {"op": "random_effect", "id": "ETA"}]}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": {"op": "individual", "id": "H_i"}}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}},
                "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}}]
        }
    })
    .to_string()
}

/// One subject an entry of `arms`, each followed to 24 h without an event.
fn events(arms: &[f64]) -> String {
    let mut records: Vec<Value> = Vec::new();
    for (index, arm) in arms.iter().enumerate() {
        let subject = format!("S{index}");
        for (covariate, value) in [("X", *arm), ("FU", 24.0)] {
            records.push(
                json!({"subject": subject, "source_row": records.len(), "time": 0.0,
                "order": null, "kind": "covariate_value", "covariate": covariate, "value": value}),
            );
        }
        records.push(
            json!({"subject": subject, "source_row": records.len(), "time": 24.0,
            "order": null, "kind": "censored_observation", "direction": "right", "uloq": 24.0,
            "endpoint": "EVENT"}),
        );
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "X", "value": {"type": "numeric", "unit": "1"},
                "missingness": {"policy": "forbidden"}},
            {"id": "FU", "value": {"type": "numeric", "unit": "h"},
                "missingness": {"policy": "forbidden"}}],
        "records": records
    })
    .to_string()
}

fn classes(arms: &[f64]) -> (IdentifiabilityState, Vec<DirectionClass>) {
    let (package, population) = load(&model(), &events(arms));
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EventTimeExpectedInformation),
    );
    let point = &report.points[0];
    let directions = &point.spectrum.as_ref().unwrap().directions;
    (report.state, directions.iter().map(|d| d.class).collect())
}

#[test]
fn an_arm_effect_on_a_hazard_is_seen_only_where_both_arms_are() {
    let (state, both) = classes(&[0.0, 1.0]);
    assert_eq!(state, IdentifiabilityState::LocallyIdentifiedAtTestedPoints);
    assert!(both.iter().all(|c| *c == DirectionClass::Informed));
    let (state, one) = classes(&[1.0, 1.0]);
    assert_ne!(state, IdentifiabilityState::LocallyIdentifiedAtTestedPoints);
    assert_eq!(one.len(), 2);
    assert!(one.contains(&DirectionClass::Null) && one.contains(&DirectionClass::Informed));
}
