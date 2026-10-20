//! Issue #66: decisions bound into a periodic regimen (`regimen_action`, `regimen_period`), against
//! closed forms of the steady state written here (a one-compartment first-order absorption whose
//! cycle sums are geometric series), never against MANTRA's own gradient of another path.

use mantra_design::{
    decision_sensitivities, run_decision, Assignment, DecisionRequest, DecisionSensitivityReport,
};
use mantra_engine::derived_metrics::SensitivityStatus;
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
    // A regimen replaces the scenario's dosing: the same subjects and covariates, no dose records.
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

fn params(weight: f64) -> (f64, f64, f64) {
    (
        4.0 * math::powf(weight / 70.0, 0.75),
        20.0 * weight / 70.0,
        1.2,
    )
}

/// Steady-state AUC over `[0, window]` of a unit dose repeated every `tau` (a sum of two geometric
/// series in the absorption and elimination exponentials) and its derivative in `tau`.
fn steady_auc(weight: f64, tau: f64, window: f64) -> (f64, f64) {
    let (cl, v, ka) = params(weight);
    let k = cl / v;
    let scale = ka / (v * (ka - k));
    let part = |rate: f64| {
        let decay = math::exp(-rate * tau);
        let numerator = 1.0 - math::exp(-rate * window);
        (
            numerator / (rate * (1.0 - decay)),
            -numerator * decay / ((1.0 - decay) * (1.0 - decay)),
        )
    };
    let (elimination, d_elimination) = part(k);
    let (absorption, d_absorption) = part(ka);
    (
        scale * (elimination - absorption),
        scale * (d_elimination - d_absorption),
    )
}

fn regimen(amount: f64, period: f64) -> Value {
    json!({
        "cycle": [{"kind": "dose", "offset": 0.0, "administration": "extravascular",
                   "amount": amount}],
        "period": period,
        "burn_in": {"kind": "periodic_convergence", "absolute_tolerance": 1e-12,
                    "relative_tolerance": 1e-12, "consecutive_cycles": 2, "maximum_cycles": 400}
    })
}

fn metric(kind: Value, window: f64, regimen: Value) -> Value {
    json!({
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction",
                       "window": {"start": 0.0, "end": window}, "event_side": "after",
                       "end_event_side": "before"},
        "metric": kind,
        "regimen": regimen
    })
}

fn auc_loss(window: f64, regimen: Value) -> Value {
    json!({"id": "auc_loss", "role": "objective",
           "statistic": {"kind": "target_loss",
                         "metric": metric(json!({"kind": "integral"}), window, regimen),
                         "error": "log_ratio", "target": TARGET, "reduction": "rmse"}})
}

fn request(decision: Value, criteria: Value, strategy: Value) -> DecisionRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [decision],
        "criteria": criteria,
        "strategy": strategy
    }))
    .unwrap()
}

fn decision(kind: &str, selector: Value, domain: Value) -> Value {
    json!({"id": "d", "kind": kind, "selector": selector, "domain": domain, "unit": unit_of(kind)})
}

/// The event document's unit for the field a decision of `kind` writes (h / mg in these fixtures).
fn unit_of(kind: &str) -> &'static str {
    match kind {
        "event_amount" => "mg",
        "infusion_rate" => "mg/h",
        _ => "h",
    }
}

fn continuous(lower: f64, upper: f64) -> Value {
    json!({"kind": "continuous", "lower": lower, "upper": upper})
}

fn sensitivities(request: &DecisionRequest, value: f64) -> DecisionSensitivityReport {
    let (model, document, hash) = fixtures();
    decision_sensitivities(
        &model,
        &document,
        request,
        Some(&Assignment::from([("d".to_string(), vec![value])])),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

/// `rmse(log(auc_i / target))` and its derivative in the coordinate, from per-child AUCs and
/// their derivatives.
fn rmse_loss(aucs: &[(f64, f64)]) -> (f64, f64) {
    let n = aucs.len() as f64;
    let errors: Vec<f64> = aucs.iter().map(|(a, _)| math::ln(a / TARGET)).collect();
    let loss = (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
    let gradient = errors
        .iter()
        .zip(aucs)
        .map(|(e, (a, da))| e * da / a)
        .sum::<f64>()
        / (n * loss);
    (loss, gradient)
}

#[test]
fn regimen_amount_gradient_matches_the_steady_state_closed_form() {
    // Steady-state AUC over one cycle is `dose / CL`; the RMSE of its log ratio has the same
    // closed form as the event-dose amount decision.
    let dose = 80.0;
    let report = sensitivities(
        &request(
            decision(
                "event_amount",
                json!({"kind": "regimen_action", "index": 0}),
                continuous(10.0, 500.0),
            ),
            json!([auc_loss(12.0, regimen(100.0, 12.0))]),
            json!({"kind": "optimize"}),
        ),
        dose,
    );
    let aucs: Vec<(f64, f64)> = WEIGHTS
        .iter()
        .map(|w| (dose / params(*w).0, 1.0 / params(*w).0))
        .collect();
    let (loss, gradient) = rmse_loss(&aucs);
    let criterion = &report.criteria[0];
    assert_eq!(
        criterion.status,
        SensitivityStatus::Differentiable,
        "{criterion:?}"
    );
    assert!((criterion.value.unwrap() - loss).abs() <= 1e-6 * (1.0 + loss.abs()));
    assert!(
        (criterion.gradient[0] - gradient).abs() <= 1e-5 * (1.0 + gradient.abs()),
        "MANTRA {} vs closed form {gradient}",
        criterion.gradient[0]
    );
}

#[test]
fn regimen_period_gradient_matches_the_steady_state_closed_form() {
    // The window is a fixed 12 h into the steady-state cycle while the period is decided: the
    // earlier cycles' doses move, the analysed window does not.
    let (dose, tau, window) = (100.0, 10.0, 12.0);
    let report = sensitivities(
        &request(
            decision(
                "dose_interval",
                json!({"kind": "regimen_period"}),
                continuous(6.0, 24.0),
            ),
            json!([auc_loss(window, regimen(dose, 12.0))]),
            json!({"kind": "optimize"}),
        ),
        tau,
    );
    let aucs: Vec<(f64, f64)> = WEIGHTS
        .iter()
        .map(|w| {
            let (auc, d_auc) = steady_auc(*w, tau, window);
            (dose * auc, dose * d_auc)
        })
        .collect();
    let (loss, gradient) = rmse_loss(&aucs);
    let criterion = &report.criteria[0];
    assert_eq!(
        criterion.status,
        SensitivityStatus::Differentiable,
        "{criterion:?}"
    );
    assert!(
        (criterion.value.unwrap() - loss).abs() <= 1e-6 * (1.0 + loss.abs()),
        "value {:?} vs closed form {loss}",
        criterion.value
    );
    assert!(
        (criterion.gradient[0] - gradient).abs() <= 1e-5 * (1.0 + gradient.abs()),
        "MANTRA {} vs closed form {gradient}",
        criterion.gradient[0]
    );
    // A wrong sign or a missing earlier-cycle term (only the analysed cycle moving) would give a
    // gradient of the wrong size: the period gradient is not merely the direct term.
    assert!(
        gradient.abs() > 1e-4,
        "the reference gradient is non-trivial"
    );
}

#[test]
fn enumeration_over_regimen_doses_selects_the_closed_form_optimum() {
    let (model, document, hash) = fixtures();
    let grid = [25.0, 50.0, 75.0, 100.0, 125.0, 150.0];
    let report = run_decision(
        &model,
        &document,
        &request(
            decision(
                "event_amount",
                json!({"kind": "regimen_action", "index": 0}),
                json!({"kind": "discrete", "values": grid}),
            ),
            json!([auc_loss(12.0, regimen(100.0, 12.0))]),
            json!({"kind": "enumerate"}),
        ),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let closed = |dose: f64| {
        let n = WEIGHTS.len() as f64;
        (WEIGHTS
            .iter()
            .map(|w| math::ln(dose / params(*w).0 / TARGET).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };
    let best = grid
        .iter()
        .copied()
        .min_by(|a, b| closed(*a).total_cmp(&closed(*b)))
        .unwrap();
    let selected = &report.candidates[report.selection.selected.unwrap()];
    assert_eq!(selected.assignment["d"], vec![best]);
    for candidate in &report.candidates {
        let dose = candidate.assignment["d"][0];
        let value = candidate.criteria[0].value.unwrap();
        assert!(
            (value - closed(dose)).abs() <= 1e-6 * (1.0 + closed(dose)),
            "dose {dose}: {value} vs {}",
            closed(dose)
        );
    }
    // Candidates that differ only in a regimen field are distinct scenarios.
    let mut fingerprints: Vec<_> = report
        .candidates
        .iter()
        .map(|c| c.fingerprint.clone().unwrap())
        .collect();
    fingerprints.sort();
    fingerprints.dedup();
    assert_eq!(fingerprints.len(), grid.len());
}

fn build_error(request: DecisionRequest) -> String {
    let (model, document, hash) = fixtures();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .expect_err("must be refused")
    .to_string()
}

#[test]
fn ill_posed_regimen_decisions_are_refused_with_a_reason() {
    let optimize = json!({"kind": "optimize"});
    let loss = || json!([auc_loss(12.0, regimen(100.0, 12.0))]);
    // The period is decided by `dose_interval` only, an action's field by the other kinds.
    let message = build_error(request(
        decision(
            "event_amount",
            json!({"kind": "regimen_period"}),
            continuous(1.0, 9.0),
        ),
        loss(),
        optimize.clone(),
    ));
    assert!(message.contains("dose_interval"), "{message}");
    let message = build_error(request(
        decision(
            "dose_interval",
            json!({"kind": "regimen_action", "index": 0}),
            continuous(1.0, 9.0),
        ),
        loss(),
        optimize.clone(),
    ));
    assert!(message.contains("regimen_period"), "{message}");
    // A regimen is shared by every subject: no bands, no policy.
    let mut banded = decision(
        "event_amount",
        json!({"kind": "regimen_action", "index": 0}),
        json!({"kind": "discrete", "values": [50.0, 100.0]}),
    );
    banded["bands"] = json!({"covariate": "WT", "cutpoints": [20.0]});
    let message = build_error(request(banded, loss(), json!({"kind": "enumerate"})));
    assert!(message.contains("shared by every subject"), "{message}");
    // An action index the regimen does not have.
    let message = build_error(request(
        decision(
            "event_amount",
            json!({"kind": "regimen_action", "index": 3}),
            json!({"kind": "discrete", "values": [50.0, 100.0]}),
        ),
        loss(),
        json!({"kind": "enumerate"}),
    ));
    assert!(message.contains("regimen action 3"), "{message}");
    // Every metric must declare the regimen the decision writes into.
    let no_regimen = json!([{"id": "auc_loss", "role": "objective",
        "statistic": {"kind": "target_loss",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction",
                    "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
                "metric": {"kind": "integral"}},
            "error": "log_ratio", "target": TARGET, "reduction": "rmse"}}]);
    let message = build_error(request(
        decision(
            "event_amount",
            json!({"kind": "regimen_action", "index": 0}),
            json!({"kind": "discrete", "values": [50.0, 100.0]}),
        ),
        no_regimen,
        json!({"kind": "enumerate"}),
    ));
    assert!(message.contains("declare one"), "{message}");
}

#[test]
fn a_regimen_near_collision_disables_the_gradient() {
    // Two doses in a cycle at offsets 0 and `d`: at d = 1e-9 h the actions nearly coincide while
    // the decision moves one of them, so the event order is not locally fixed.
    let regimen = json!({
        "cycle": [
            {"kind": "dose", "offset": 0.0, "order": 0, "administration": "extravascular",
             "amount": 50.0},
            {"kind": "dose", "offset": 1.0, "order": 1, "administration": "extravascular",
             "amount": 50.0}
        ],
        "period": 12.0,
        "burn_in": {"kind": "fixed_cycles", "count": 3}
    });
    let report = sensitivities(
        &request(
            decision(
                "event_time",
                json!({"kind": "regimen_action", "index": 1}),
                continuous(0.0, 5.0),
            ),
            json!([auc_loss(12.0, regimen)]),
            json!({"kind": "optimize"}),
        ),
        1e-9,
    );
    assert!(!report.topology.is_empty(), "{:?}", report.topology);
    assert_eq!(report.topology[0].subject.0, "regimen");
    assert_eq!(
        report.criteria[0].status,
        SensitivityStatus::NonDifferentiable
    );
}
