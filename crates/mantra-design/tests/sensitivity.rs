//! Issue #66 stage 3: decision sensitivities of criteria, against closed forms and central
//! differences of the criterion value itself (never of the gradient under test).

use mantra_design::{
    decision_sensitivities, Assignment, DecisionRequest, DecisionSensitivityReport,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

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
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    (model, document, hash)
}

fn request(decision: Value, criteria: Value) -> DecisionRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [decision],
        "criteria": criteria,
        "strategy": {"kind": "optimize"}
    }))
    .unwrap()
}

fn metric(kind: Value) -> Value {
    json!({
        "target": {"endpoint": "DV"},
        "trajectory": {
            "kind": "continuous_prediction",
            "window": {"start": 0.0, "end": 24.0},
            "event_side": "after"
        },
        "metric": kind
    })
}

fn loss(id: &str, kind: Value, error: &str, target: f64, reduction: &str) -> Value {
    json!({
        "id": id, "role": "objective",
        "statistic": {"kind": "target_loss", "metric": metric(kind), "error": error,
                       "target": target, "reduction": reduction}
    })
}

fn at(request: &DecisionRequest, point: &Assignment) -> DecisionSensitivityReport {
    let (model, document, hash) = fixtures();
    decision_sensitivities(
        &model,
        &document,
        request,
        Some(point),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

/// The event document's unit for the field a decision of `kind` writes (h / mg in these fixtures).
fn unit_of(kind: &str) -> &'static str {
    match kind {
        "event_amount" => "mg",
        "infusion_rate" => "mg/h",
        _ => "h",
    }
}

fn point(id: &str, values: &[f64]) -> Assignment {
    Assignment::from([(id.to_string(), values.to_vec())])
}

fn continuous(kind: &str, lower: f64, upper: f64) -> Value {
    json!({"id": "d", "kind": kind, "selector": {"kind": "all_doses"},
            "domain": {"kind": "continuous", "lower": lower, "upper": upper}, "unit": unit_of(kind)})
}

/// Central difference of criterion `index`'s value along coordinate `k` (step `h`).
fn finite_difference(
    request: &DecisionRequest,
    base: &[f64],
    k: usize,
    h: f64,
    index: usize,
) -> f64 {
    let bumped = |delta: f64| {
        let mut values = base.to_vec();
        values[k] += delta;
        at(request, &point("d", &values)).criteria[index]
            .value
            .unwrap()
    };
    (bumped(h) - bumped(-h)) / (2.0 * h)
}

#[test]
fn amount_gradient_matches_the_closed_form_and_the_model_hash_is_unchanged() {
    // Every child receives the same typical oral trajectory, so Cmax = D * c and the relative
    // RMSE against 8 is |D c / 8 - 1|; above the target its derivative is exactly (L + 1) / D.
    let request = request(
        continuous("event_amount", 10.0, 400.0),
        json!([{
            "id": "l", "role": "objective",
            "scope": {"kind": "subjects", "subjects": ["child-01"]},
            "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "maximum"})),
                           "error": "relative", "target": 8.0, "reduction": "rmse"}
        }]),
    );
    let (_, _, hash) = fixtures();
    let report = at(&request, &point("d", &[300.0]));
    assert_eq!(report.model_hash, hash);
    let c = &report.criteria[0];
    assert_eq!(
        c.status,
        mantra_engine::derived_metrics::SensitivityStatus::Differentiable,
        "{c:?}"
    );
    let value = c.value.unwrap();
    let expected = (value + 1.0) / 300.0;
    assert!(value > 0.0);
    assert!(
        (c.gradient[0] - expected).abs() < 1e-7 * expected.abs(),
        "{} vs {expected}",
        c.gradient[0]
    );
    // A wrong sign or scale fails the finite difference too.
    let fd = finite_difference(&request, &[300.0], 0, 0.5, 0);
    assert!(
        (c.gradient[0] - fd).abs() < 1e-5 * fd.abs(),
        "{} vs {fd}",
        c.gradient[0]
    );
}

#[test]
fn interval_gradient_matches_a_finite_difference_of_the_criterion() {
    let request = request(
        continuous("dose_interval", 4.0, 20.0),
        json!([loss(
            "auc",
            json!({"kind": "integral"}),
            "relative",
            300.0,
            "mean_squared_error"
        )]),
    );
    let report = at(&request, &point("d", &[10.0]));
    let c = &report.criteria[0];
    assert_eq!(
        c.status,
        mantra_engine::derived_metrics::SensitivityStatus::Differentiable,
        "{c:?}"
    );
    let fd = finite_difference(&request, &[10.0], 0, 1e-3, 0);
    assert!(
        (c.gradient[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
        "{} vs {fd}",
        c.gradient[0]
    );
}

#[test]
fn a_linear_weight_policy_uses_its_explicit_chain_rule() {
    let mut decision = continuous("event_amount", 1.0, 400.0);
    decision["policy"] = json!({"kind": "linear", "covariate": "WT", "reference": 10.0});
    let request = request(
        decision,
        json!([loss(
            "auc",
            json!({"kind": "integral"}),
            "log_ratio",
            250.0,
            "rmse"
        )]),
    );
    let base = [100.0, 4.0];
    let report = at(&request, &point("d", &base));
    let c = &report.criteria[0];
    assert_eq!(
        c.status,
        mantra_engine::derived_metrics::SensitivityStatus::Differentiable,
        "{c:?}"
    );
    assert_eq!(report.coordinates.len(), 2);
    assert_eq!(report.coordinates[1].component, "slope");
    for k in 0..2 {
        let fd = finite_difference(&request, &base, k, 1e-3, 0);
        assert!(
            (c.gradient[k] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "coordinate {k}: {} vs {fd}",
            c.gradient[k]
        );
    }
}

#[test]
fn a_near_collision_disables_the_gradient_instead_of_reporting_a_derivative() {
    // An interval of 1e-9 h places the second dose within 1e-9 of the first (fixed at t=0): the
    // event order would flip inside the neighbourhood of the point, a topology change.
    let request = request(
        continuous("dose_interval", 1e-12, 12.0),
        json!([loss(
            "auc",
            json!({"kind": "integral"}),
            "relative",
            300.0,
            "rmse"
        )]),
    );
    let (model, document, hash) = fixtures();
    let report = decision_sensitivities(
        &model,
        &document,
        &request,
        Some(&point("d", &[1e-9])),
        &RuntimePolicy::default(),
        &hash,
    );
    match report {
        Ok(report) => {
            assert!(!report.topology.is_empty());
            assert_eq!(
                report.criteria[0].status,
                mantra_engine::derived_metrics::SensitivityStatus::NonDifferentiable
            );
        }
        // Landing two doses on one instant without explicit order is itself refused.
        Err(error) => panic!("unexpected error: {error}"),
    }
}

#[test]
fn an_attainment_rate_is_reported_non_differentiable() {
    let request = request(
        continuous("event_amount", 10.0, 400.0),
        json!([
        loss("l", json!({"kind": "maximum"}), "relative", 8.0, "rmse"),
        {
            "id": "attain", "role": "report",
            "statistic": {"kind": "attainment", "conditions": [
                {"metric": metric(json!({"kind": "maximum"})), "relation": ">=", "value": 5.0}
            ]}
        }]),
    );
    let report = at(&request, &point("d", &[100.0]));
    let c = &report.criteria[1];
    assert_eq!(
        c.status,
        mantra_engine::derived_metrics::SensitivityStatus::NonDifferentiable
    );
    assert!(c.reason.as_ref().unwrap().contains("piecewise constant"));
}

fn ode_fixtures(
    dose: Value,
) -> (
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
    let mut record = json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
                             "kind": "dose", "administration": "iv"});
    for (key, value) in dose.as_object().unwrap() {
        record[key] = value.clone();
    }
    let document = mantra_data::load_event_document(
        json!({"schema_version": "mantra.events/v1alpha5",
               "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
               "records": [record]})
        .to_string()
        .as_bytes(),
    )
    .unwrap()
    .document;
    (model, document, hash)
}

#[test]
fn infusion_rate_duration_and_amount_decisions_follow_the_consistency_rule_on_generic_ode() {
    for (kind, dose, base, lower) in [
        // amount + duration recorded: a rate decision drops the amount (rate x duration).
        (
            "infusion_rate",
            json!({"amount": 100.0, "duration": 2.0}),
            50.0,
            5.0,
        ),
        // amount kept, rate derived as amount / duration.
        (
            "infusion_duration",
            json!({"amount": 100.0, "duration": 2.0}),
            2.0,
            0.5,
        ),
        // rate + duration recorded: an amount decision keeps the duration and derives the rate.
        (
            "event_amount",
            json!({"rate": 50.0, "duration": 2.0}),
            100.0,
            10.0,
        ),
    ] {
        let (model, document, hash) = ode_fixtures(dose);
        let request = request(
            json!({"id": "d", "kind": kind, "selector": {"kind": "all_doses"},
                    "domain": {"kind": "continuous", "lower": lower, "upper": 500.0}, "unit": unit_of(kind)}),
            json!([loss(
                "auc",
                json!({"kind": "integral"}),
                "relative",
                40.0,
                "mean_squared_error"
            )]),
        );
        let run = |v: f64| {
            decision_sensitivities(
                &model,
                &document,
                &request,
                Some(&point("d", &[v])),
                &RuntimePolicy::default(),
                &hash,
            )
            .unwrap()
        };
        let report = run(base);
        let c = &report.criteria[0];
        assert_eq!(
            c.status,
            mantra_engine::derived_metrics::SensitivityStatus::Differentiable,
            "{kind}: {c:?}"
        );
        let h = 1e-3 * base;
        let fd = (run(base + h).criteria[0].value.unwrap()
            - run(base - h).criteria[0].value.unwrap())
            / (2.0 * h);
        assert!(
            (c.gradient[0] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
            "{kind}: {} vs finite difference {fd}",
            c.gradient[0]
        );
    }
}
