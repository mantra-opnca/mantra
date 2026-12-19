//! Issue #422: a decision criterion on a composite item score, read from the ordinal relief item
//! of `examples/models/ordinal-proportional-odds` (a nonlinear category table, so the expected
//! score is not the score of the expected category).
//!
//! The mean realised score under `observed_outcome` (an `E[L(T)]` with `L` the identity) agrees
//! with the mean expected score under `sampled_prediction` within Monte Carlo error; the smooth
//! responder probability (`probability_of_condition`, the score law's exact tail) is not the rate
//! of subjects whose expected score clears the threshold (`L(E[T])`), which is another number.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn run(request: Value) -> mantra_types::Result<DecisionReport> {
    let dir = format!(
        "{}/../../examples/models/ordinal-proportional-odds",
        env!("CARGO_MANIFEST_DIR")
    );
    let package = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{dir}/events.json")).unwrap())
            .unwrap()
            .document;
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
}

/// Relief categories 1..4 scored 0, 1, 3, 6.
fn target() -> Value {
    json!({"composite": {
        "schema_version": "mantra.score-definition/v1alpha1",
        "id": "RELIEF_SCORE", "unit": "{points}", "orientation": "higher_is_better",
        "items": [{"id": "relief", "endpoint": "RELIEF", "map": {"kind": "table", "scores": [
            {"value": 1, "score": 0}, {"value": 2, "score": 1},
            {"value": 3, "score": 3}, {"value": 4, "score": 6}]}}],
        "output": "relief",
        "support": {"kind": "lattice", "lower": 0, "upper": 6, "step": 1}}})
}

fn sampled() -> Value {
    json!({"kind": "sampled_prediction", "times": [1.0, 2.0, 4.0],
           "interpolation": "linear_trapezoid"})
}

fn observed(draws: usize) -> Value {
    json!({"kind": "observed_outcome", "times": [1.0, 2.0, 4.0],
           "interpolation": "linear_trapezoid", "noise_draws": draws, "seed": 4223})
}

fn metric(trajectory: Value, kind: Value) -> Value {
    json!({"target": target(), "trajectory": trajectory, "metric": kind})
}

fn request(criteria: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": [5.0, 50.0]}, "unit": "mg"}],
        "criteria": criteria,
        "strategy": {"kind": "enumerate"}
    })
}

fn value_of(report: &DecisionReport, candidate: usize, id: &str) -> f64 {
    report.candidates[candidate]
        .criteria
        .iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("{id}"))
        .value
        .unwrap_or_else(|| panic!("{id} has no value"))
}

#[test]
fn a_composite_criterion_reduces_realised_scores_and_its_exact_tail_is_not_a_plug_in_rate() {
    let at_four = json!({"kind": "value_at_time", "time": 4.0});
    let condition = json!({"comparison": "greater_than_or_equal", "threshold": 3.0});
    let report = run(request(vec![
        json!({"id": "expected", "role": "objective", "direction": "maximize",
               "statistic": {"kind": "metric_summary",
               "metric": metric(sampled(), at_four.clone()), "summary": "mean"}}),
        json!({"id": "realised", "role": "report", "statistic": {"kind": "metric_summary",
               "metric": metric(observed(400), at_four.clone()), "summary": "mean"}}),
        json!({"id": "responder", "role": "report", "statistic": {"kind": "metric_summary",
               "metric": metric(sampled(), json!({"kind": "probability_of_condition",
                    "time": 4.0, "condition": condition})), "summary": "mean"}}),
        json!({"id": "plug_in", "role": "report", "statistic": {"kind": "indicator_rate",
               "metric": metric(sampled(), json!({"kind": "condition_at_time",
                    "time": 4.0, "condition": condition}))}}),
        json!({"id": "realised_rate", "role": "report", "statistic": {"kind": "indicator_rate",
               "metric": metric(observed(400), json!({"kind": "condition_at_time",
                    "time": 4.0, "condition": condition}))}}),
    ]))
    .unwrap();
    for candidate in 0..2 {
        let expected = value_of(&report, candidate, "expected");
        let realised = value_of(&report, candidate, "realised");
        // Twenty subjects by 400 draws; a realised score's SD is at most 3 on 0..6.
        assert!(
            (realised - expected).abs() < 4.0 * 3.0 / (8000f64).sqrt(),
            "candidate {candidate}: {realised} against {expected}"
        );
        let responder = value_of(&report, candidate, "responder");
        let realised_rate = value_of(&report, candidate, "realised_rate");
        assert!(
            (responder - realised_rate).abs() < 4.0 * 0.5 / (8000f64).sqrt(),
            "candidate {candidate}: {responder} against {realised_rate}"
        );
        // The rate of expected scores clearing 3 is another quantity.
        let plug_in = value_of(&report, candidate, "plug_in");
        assert!(
            (responder - plug_in).abs() > 0.05,
            "candidate {candidate}: {responder} against {plug_in}"
        );
    }
    // More drug, more relief.
    assert!(value_of(&report, 1, "expected") > value_of(&report, 0, "expected"));
}
