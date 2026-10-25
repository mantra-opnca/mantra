//! Issue #66 stage 4: the continuous optimizer on a soft constraint that binds at the optimum and
//! on a weighted combination with a maximized objective, each against its closed-form stationary
//! point. Every child's AUC(0-24) is `D A_i` for the shared dose `D` given at 0 and 12 h.

use mantra_design::{run_decision, DecisionReport};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];
const TARGET: f64 = 40.0;

fn cum_auc(t: f64, wt: f64) -> f64 {
    let (cl, v, ka) = (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2);
    let k = cl / v;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

/// `(mean A_i, mean A_i^2)` of the unit-dose AUCs.
fn moments() -> (f64, f64) {
    let a: Vec<f64> = WTS
        .iter()
        .map(|w| cum_auc(24.0, *w) + cum_auc(12.0, *w))
        .collect();
    let n = a.len() as f64;
    (
        a.iter().sum::<f64>() / n,
        a.iter().map(|x| x * x).sum::<f64>() / n,
    )
}

fn run(criteria: Value, combination: Value) -> DecisionReport {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                       "domain": {"kind": "continuous", "lower": 5.0, "upper": 500.0, "initial": 20.0},
                       "unit": "mg"}],
        "criteria": criteria,
        "combination": combination,
        "strategy": {"kind": "optimize"}}))
    .unwrap();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

fn metric() -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
           "metric": {"kind": "integral"}})
}

/// `mean(((D A_i - T) / T)^2)`.
fn relative_mse() -> Value {
    json!({"kind": "target_loss", "metric": metric(), "error": "relative", "target": TARGET,
           "reduction": "mean_squared_error"})
}

fn mean_auc() -> Value {
    json!({"kind": "metric_summary", "metric": metric(), "summary": "mean"})
}

fn optimum(report: &DecisionReport) -> f64 {
    let start = &report.optimization.as_ref().unwrap().starts[0];
    assert!(start.converged, "{:?}", start.reason);
    start.final_point["dose"][0]
}

/// The relative MSE `f(D)` plus a soft penalty `c (D m1 - B)` on a mean AUC above `B` that the
/// optimum violates: stationary where `2 (D m2 / T^2 - m1 / T) + c m1 = 0`.
#[test]
fn a_violated_soft_constraint_pulls_the_optimum_by_its_weighted_slope() {
    let (m1, m2) = moments();
    let (weight, scale, bound) = (0.5, 100.0, 20.0);
    let c = weight / scale;
    let want = TARGET * TARGET * m1 * (1.0 / TARGET - 0.5 * c) / m2;
    assert!(want * m1 > bound, "the soft constraint must bind");
    let report = run(
        json!([{"id": "fit", "role": "objective", "statistic": relative_mse()},
               {"id": "cap", "role": "soft_constraint", "statistic": mean_auc(),
                "relation": "<=", "bound": bound, "weight": weight, "scale": scale}]),
        json!({"kind": "constrained_objective"}),
    );
    let dose = optimum(&report);
    assert!(
        (dose - want).abs() < 1e-4 * want,
        "{dose} vs closed form {want}"
    );
    // Without the penalty the optimum is T m1 / m2: the constraint moved it.
    assert!((dose - TARGET * m1 / m2).abs() > 1e-2 * want);
}

/// A weighted combination of a minimized relative MSE (weight 1) and a maximized mean AUC (weight
/// `r`): stationary where `2 (D m2 / T^2 - m1 / T) = r m1`.
#[test]
fn a_weighted_combination_honours_a_maximized_objective() {
    let (m1, m2) = moments();
    let (weight, scale) = (0.2, 50.0);
    let r = weight / scale;
    let want = TARGET * TARGET * m1 * (1.0 / TARGET + 0.5 * r) / m2;
    let report = run(
        json!([{"id": "fit", "role": "objective", "statistic": relative_mse(), "weight": 1.0, "scale": 1.0},
               {"id": "exposure", "role": "objective", "statistic": mean_auc(),
                "direction": "maximize", "weight": weight, "scale": scale}]),
        json!({"kind": "weighted"}),
    );
    let dose = optimum(&report);
    assert!(
        (dose - want).abs() < 1e-4 * want,
        "{dose} vs closed form {want}"
    );
    assert!(
        dose > TARGET * m1 / m2,
        "maximizing exposure raises the dose"
    );
}
