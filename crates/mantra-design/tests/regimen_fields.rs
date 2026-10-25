//! Issue #66: an infusion rate, an infusion duration and a lag decided on a periodic regimen's dose
//! action, against the steady-state closed form (the AUC over one cycle of a linear model at steady
//! state is the dose over the clearance, whatever the input's shape and delay), and the regimen
//! bindings' refusals.

use mantra_design::{
    decision_sensitivities, run_decision, Assignment, DecisionReport, DecisionRequest,
};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WEIGHTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];
const TARGET: f64 = 40.0;

fn fixtures() -> (
    mantra_model::ExecutableModelPlan,
    mantra_data::CanonicalEventDocument,
    String,
) {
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
    let mut events: Value = serde_json::from_slice(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap();
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|record| record["kind"] != "dose");
    let document = mantra_data::load_event_document(events.to_string().as_bytes())
        .unwrap()
        .document;
    (model, document, hash)
}

/// The two-compartment IV `generic_ode` fixture, which accepts infusions, and one
/// subject with no doses (the regimen supplies them).
fn infusion_fixtures() -> (
    mantra_model::ExecutableModelPlan,
    mantra_data::CanonicalEventDocument,
    String,
) {
    let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let package = load_model_package(
        &std::fs::read(format!("{root}/two_compartment_iv_bolus.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        json!({"schema_version": "mantra.events/v1alpha5",
               "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
               "records": [{"subject": "s1", "time": 1.0, "order": null, "source_row": 0,
                            "kind": "observation", "value": 1.0}]})
        .to_string()
        .as_bytes(),
    )
    .unwrap()
    .document;
    (model, document, hash)
}

/// `|ln(AUC / target)|`, the one subject's RMSE. The endpoint reads the central amount, whose
/// steady-state AUC over a cycle is `dose / k10 = dose V1 / CL` (V1 20 L, CL 4 L/h).
fn infusion_loss(dose: f64) -> f64 {
    math::ln(dose * 20.0 / 4.0 / TARGET).abs()
}

fn run_infusion(request: &DecisionRequest) -> DecisionReport {
    let (model, document, hash) = infusion_fixtures();
    run_decision(&model, &document, request, &RuntimePolicy::default(), &hash).unwrap()
}

fn assert_infusion(report: &DecisionReport, dose_of: impl Fn(f64) -> f64) {
    for candidate in &report.candidates {
        let decided = candidate.assignment["d"][0];
        let want = infusion_loss(dose_of(decided));
        let got = candidate.criteria.first().and_then(|c| c.value);
        let got = got.unwrap_or_else(|| panic!("decided {decided}: {candidate:?}"));
        assert!(
            (got - want).abs() <= 1e-5 * (1.0 + want),
            "decided {decided}: {got} vs closed form {want}"
        );
    }
}

fn clearance(weight: f64) -> f64 {
    4.0 * math::powf(weight / 70.0, 0.75)
}

/// `rmse(ln(dose / CL_i / target))` over the twelve children.
fn closed_loss(dose: f64) -> f64 {
    let n = WEIGHTS.len() as f64;
    (WEIGHTS
        .iter()
        .map(|w| math::ln(dose / clearance(*w) / TARGET).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
}

fn regimen(cycle: Value) -> Value {
    json!({
        "cycle": cycle,
        "period": 12.0,
        "burn_in": {"kind": "periodic_convergence", "absolute_tolerance": 1e-12,
                    "relative_tolerance": 1e-12, "consecutive_cycles": 2, "maximum_cycles": 400}
    })
}

fn auc_loss(regimen: Value) -> Value {
    json!([{"id": "auc_loss", "role": "objective",
            "statistic": {"kind": "target_loss",
                          "metric": {"target": {"endpoint": "DV"},
                                     "trajectory": {"kind": "continuous_prediction",
                                                    "window": {"start": 0.0, "end": 12.0},
                                                    "event_side": "after", "end_event_side": "before"},
                                     "metric": {"kind": "integral"},
                                     "regimen": regimen},
                          "error": "log_ratio", "target": TARGET, "reduction": "rmse"}}])
}

fn request(kind: &str, unit: &str, values: &[f64], cycle: Value) -> DecisionRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "d", "kind": kind, "selector": {"kind": "regimen_action", "index": 0},
                       "domain": {"kind": "discrete", "values": values}, "unit": unit}],
        "criteria": auc_loss(regimen(cycle)),
        "strategy": {"kind": "enumerate"}
    }))
    .unwrap()
}

fn run(request: &DecisionRequest) -> Result<DecisionReport, String> {
    let (model, document, hash) = fixtures();
    run_decision(&model, &document, request, &RuntimePolicy::default(), &hash)
        .map_err(|e| e.to_string())
}

fn assert_candidates(report: &DecisionReport, dose_of: impl Fn(f64) -> f64) {
    for candidate in &report.candidates {
        let decided = candidate.assignment["d"][0];
        let want = closed_loss(dose_of(decided));
        let got = candidate.criteria[0].value.unwrap();
        assert!(
            (got - want).abs() <= 1e-6 * (1.0 + want),
            "decided {decided}: {got} vs closed form {want}"
        );
    }
}

/// A decided rate drops the amount its declared duration already fixes: the dose is
/// `rate * duration`, so the steady-state AUC scales with the rate.
#[test]
fn a_decided_infusion_rate_sets_the_dose_with_the_declared_duration() {
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "iv",
                        "amount": 100.0, "duration": 2.0}]);
    let report = run_infusion(&request(
        "infusion_rate",
        "mg/h",
        &[20.0, 40.0, 160.0],
        cycle,
    ));
    assert_eq!(report.candidates.len(), 3);
    assert_infusion(&report, |rate| 2.0 * rate);
    // Distinct doses, distinct values: the rate is not ignored.
    let values: Vec<f64> = report
        .candidates
        .iter()
        .map(|c| c.criteria[0].value.unwrap())
        .collect();
    assert!((values[0] - values[1]).abs() > 0.1, "{values:?}");
}

/// A decided duration drops the rate its declared amount already fixes: the dose stays the amount,
/// so the steady-state AUC does not move with the duration.
#[test]
fn a_decided_infusion_duration_keeps_the_declared_amount() {
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "iv",
                        "amount": 100.0, "rate": 50.0}]);
    let report = run_infusion(&request("infusion_duration", "h", &[0.5, 1.0, 4.0], cycle));
    assert_eq!(report.candidates.len(), 3);
    assert_infusion(&report, |_| 100.0);
}

/// A lag delays the dose inside the cycle without changing how much enters: the steady-state AUC
/// over a whole cycle is unchanged.
#[test]
fn a_decided_lag_leaves_the_steady_state_cycle_auc_unchanged() {
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "extravascular",
                        "amount": 100.0}]);
    let report = run(&request("event_lag", "h", &[0.0, 1.5, 3.0], cycle)).unwrap();
    assert_eq!(report.candidates.len(), 3);
    assert_candidates(&report, |_| 100.0);
}

/// A reset has an offset only; any other field decided on it is refused by the action's index.
#[test]
fn a_reset_action_takes_only_its_offset() {
    let cycle = json!([{"kind": "reset", "offset": 0.0},
                       {"kind": "dose", "offset": 0.5, "administration": "extravascular",
                        "amount": 100.0}]);
    let error = run(&request("event_amount", "mg", &[50.0, 100.0], cycle)).unwrap_err();
    assert!(
        error.contains("a decision binds regimen action 0, which is a reset"),
        "{error}"
    );
}

/// A sensitivity point must assign every regimen decision exactly one value.
#[test]
fn a_regimen_sensitivity_point_must_assign_one_value_per_decision() {
    let (model, document, hash) = fixtures();
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "extravascular",
                        "amount": 100.0}]);
    let mut request = request("event_amount", "mg", &[50.0, 100.0], cycle);
    request.decisions[0].domain =
        serde_json::from_value(json!({"kind": "continuous", "lower": 10.0, "upper": 500.0}))
            .unwrap();
    request.strategy = serde_json::from_value(json!({"kind": "optimize"})).unwrap();
    let at = |point: Assignment| {
        decision_sensitivities(
            &model,
            &document,
            &request,
            Some(&point),
            &RuntimePolicy::default(),
            &hash,
        )
        .map(|_| ())
        .unwrap_err()
        .to_string()
    };
    let error = at(Assignment::from([("other".to_string(), vec![80.0])]));
    assert!(error.contains("misses decision `d`"), "{error}");
    let error = at(Assignment::from([("d".to_string(), vec![80.0, 90.0])]));
    assert!(error.contains("decision `d` needs 1 value"), "{error}");
}

fn sensitivity(
    fixtures: (
        mantra_model::ExecutableModelPlan,
        mantra_data::CanonicalEventDocument,
        String,
    ),
    request: &DecisionRequest,
    value: f64,
) -> mantra_design::DecisionSensitivityReport {
    let (model, document, hash) = fixtures;
    let mut request = request.clone();
    request.decisions[0].domain =
        serde_json::from_value(json!({"kind": "continuous", "lower": 0.0, "upper": 500.0}))
            .unwrap();
    request.strategy = serde_json::from_value(json!({"kind": "optimize"})).unwrap();
    decision_sensitivities(
        &model,
        &document,
        &request,
        Some(&Assignment::from([("d".to_string(), vec![value])])),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

/// The gradient in a regimen's infusion rate (amount and duration declared, so the dose is
/// `2 rate`) is `d |ln(10 rate / target)| / d rate = 1 / rate`; in its duration (amount and rate
/// declared, so the dose stays the amount) it is zero.
#[test]
fn regimen_infusion_gradients_match_the_steady_state_closed_form() {
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "iv",
                        "amount": 100.0, "duration": 2.0}]);
    let report = sensitivity(
        infusion_fixtures(),
        &request("infusion_rate", "mg/h", &[40.0], cycle),
        40.0,
    );
    let c = &report.criteria[0];
    assert!((c.value.unwrap() - infusion_loss(80.0)).abs() < 1e-5);
    assert!(
        (c.gradient[0] - 1.0 / 40.0).abs() < 1e-5,
        "{} vs closed form 0.025",
        c.gradient[0]
    );
    let cycle = json!([{"kind": "dose", "offset": 0.0, "administration": "iv",
                        "amount": 100.0, "rate": 50.0}]);
    let report = sensitivity(
        infusion_fixtures(),
        &request("infusion_duration", "h", &[1.0], cycle),
        1.0,
    );
    let c = &report.criteria[0];
    assert!((c.value.unwrap() - infusion_loss(100.0)).abs() < 1e-5);
    assert!(c.gradient[0].abs() < 1e-6, "{}", c.gradient[0]);
}

/// The oral one-compartment cumulative AUC of a unit dose after `t` hours.
fn cum_auc(t: f64, weight: f64) -> f64 {
    let (cl, v, ka) = (clearance(weight), 20.0 * weight / 70.0, 1.2);
    let k = cl / v;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

/// A reset at the start of each cycle empties every compartment, so the cycle's AUC is a single
/// dose's from its offset `d` to the cycle's end, `100 A(12 - d)`; the gradient in `d` agrees with
/// a difference of that closed form.
#[test]
fn a_reset_cycle_moves_the_auc_with_the_dose_offset() {
    let cycle = json!([{"kind": "reset", "offset": 0.0, "order": 0},
                       {"kind": "dose", "offset": 1.0, "order": 1, "administration": "extravascular",
                        "amount": 100.0}]);
    let mut request = request("event_time", "h", &[1.0], cycle);
    request.decisions[0].selector =
        serde_json::from_value(json!({"kind": "regimen_action", "index": 1})).unwrap();
    let closed = |d: f64| {
        let n = WEIGHTS.len() as f64;
        (WEIGHTS
            .iter()
            .map(|w| math::ln(100.0 * cum_auc(12.0 - d, *w) / TARGET).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };
    let report = sensitivity(fixtures(), &request, 1.0);
    let c = &report.criteria[0];
    let want = closed(1.0);
    assert!(
        (c.value.unwrap() - want).abs() < 1e-6 * (1.0 + want),
        "{:?} vs {want}",
        c.value
    );
    let h = 1e-5;
    let fd = (closed(1.0 + h) - closed(1.0 - h)) / (2.0 * h);
    assert!(
        (c.gradient[0] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
        "{} vs closed form {fd}",
        c.gradient[0]
    );
}

/// A sensitivity point for a dose-record decision must assign it, with its arity.
#[test]
fn a_dose_record_sensitivity_point_must_assign_every_decision() {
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
    let request: DecisionRequest = serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                       "domain": {"kind": "continuous", "lower": 5.0, "upper": 500.0}, "unit": "mg"}],
        "criteria": [{"id": "auc", "role": "objective",
                      "statistic": {"kind": "target_loss",
                                    "metric": {"target": {"endpoint": "DV"},
                                               "trajectory": {"kind": "continuous_prediction",
                                                              "window": {"start": 0.0, "end": 24.0},
                                                              "event_side": "after"},
                                               "metric": {"kind": "integral"}},
                                    "error": "log_ratio", "target": TARGET, "reduction": "rmse"}}],
        "strategy": {"kind": "optimize"}
    }))
    .unwrap();
    let at = |point: Assignment| {
        decision_sensitivities(
            &model,
            &document,
            &request,
            Some(&point),
            &RuntimePolicy::default(),
            &hash,
        )
        .map(|_| ())
        .unwrap_err()
        .to_string()
    };
    let error = at(Assignment::from([("other".to_string(), vec![80.0])]));
    assert!(
        error.contains("assignment misses decision `dose`"),
        "{error}"
    );
    let error = at(Assignment::from([("dose".to_string(), vec![80.0, 90.0])]));
    assert!(
        error.contains("decision `dose` needs 1 value(s), assignment has 2"),
        "{error}"
    );
}
