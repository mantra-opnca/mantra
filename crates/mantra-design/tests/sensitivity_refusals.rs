//! Issue #66 stage 3 and #255: the criteria a decision sensitivity does not differentiate, each
//! named with its reason, and a point that does not match the decisions. The differentiable
//! cases are checked against central differences in `sensitivity.rs`.

use mantra_design::{
    decision_sensitivities, Assignment, DecisionRequest, DecisionSensitivityReport,
};
use mantra_engine::derived_metrics::SensitivityStatus;
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn sensitivities(
    request: Value,
    point: Option<&Assignment>,
) -> mantra_types::Result<DecisionSensitivityReport> {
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
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    decision_sensitivities(
        &model,
        &document,
        &request,
        point,
        &RuntimePolicy::default(),
        &hash,
    )
}

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": kind})
}

fn request(criteria: Vec<Value>) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                          "domain": {"kind": "continuous", "lower": 1.0, "upper": 500.0,
                                     "initial": 100.0},
                          "unit": "mg"}],
           "criteria": criteria,
           "strategy": {"kind": "optimize"}})
}

fn report(id: &str, statistic: Value) -> Value {
    json!({"id": id, "role": "report", "statistic": statistic})
}

fn reason_of(report: &DecisionSensitivityReport, id: &str) -> String {
    let c = report.criteria.iter().find(|c| c.id == id).unwrap();
    assert_eq!(c.status, SensitivityStatus::NonDifferentiable, "{id}");
    assert!(c.gradient.is_empty(), "{id}: no gradient is fabricated");
    c.reason.clone().unwrap()
}

#[test]
fn rates_counts_and_event_time_reductions_are_named_as_piecewise_constant() {
    let ttc = json!({"kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
                     "horizon": 12.0, "horizon_event_side": "before",
                     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}});
    let crossings = json!({"kind": "crossing_count", "threshold": 3.0, "direction": "either"});
    let report = sensitivities(
        request(vec![
            json!({"id": "auc", "role": "objective",
                   "statistic": {"kind": "target_loss",
                                 "metric": metric(json!({"kind": "integral"})),
                                 "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}),
            report(
                "rate",
                json!({"kind": "indicator_rate", "metric": metric(json!(
                    {"kind": "condition_at_time", "time": 6.0,
                     "condition": {"comparison": "greater_than", "threshold": 3.0}}))}),
            ),
            report(
                "count",
                json!({"kind": "expected_count", "metric": metric(crossings)}),
            ),
            report(
                "by_2",
                json!({"kind": "event_probability", "time": 2.0, "metric": metric(ttc.clone())}),
            ),
            report(
                "rmst",
                json!({"kind": "restricted_mean_event_time", "metric": metric(ttc)}),
            ),
        ]),
        None,
    )
    .unwrap();
    // The smooth objective is differentiable at the same point.
    let auc = report.criteria.iter().find(|c| c.id == "auc").unwrap();
    assert_eq!(auc.status, SensitivityStatus::Differentiable);
    assert_eq!(auc.gradient.len(), 1);
    assert!(reason_of(&report, "rate").starts_with("a responder rate is piecewise constant"));
    assert_eq!(
        reason_of(&report, "count"),
        "a count reduction is piecewise constant in the decision"
    );
    assert_eq!(
        reason_of(&report, "by_2"),
        "an event probability by a time is piecewise constant in the decision"
    );
    assert!(reason_of(&report, "rmst")
        .starts_with("a restricted mean of event-time observations is not differentiated here"));
}

#[test]
fn a_zero_error_is_a_kink_for_a_mean_absolute_error_and_has_no_rmse_derivative() {
    // The oral concentration right after the dose at time zero is exactly zero for every subject
    // and every dose: a zero target makes every error exactly zero.
    let at_zero = metric(json!({"kind": "value_at_time", "time": 0.0, "event_side": "after"}));
    let loss = |id: &str, reduction: &str| {
        json!({"id": id, "role": "objective",
               "statistic": {"kind": "target_loss", "metric": at_zero.clone(),
                             "error": "absolute", "target": 0.0, "reduction": reduction}})
    };
    let mut rmse = loss("rmse", "rmse");
    rmse["role"] = json!("report");
    let report = sensitivities(
        request(vec![loss("mae", "mean_absolute_error"), rmse]),
        None,
    )
    .unwrap();
    for c in &report.criteria {
        assert_eq!(c.value, Some(0.0), "{}", c.id);
    }
    assert_eq!(
        reason_of(&report, "mae"),
        "an absolute error of exactly zero is a kink"
    );
    assert_eq!(
        reason_of(&report, "rmse"),
        "an RMSE of exactly zero has no derivative"
    );
}

#[test]
fn a_point_must_name_every_decision_with_its_arity_and_a_natural_value() {
    let criteria = vec![json!({"id": "auc", "role": "objective",
        "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"})),
                      "error": "log_ratio", "target": 12.0, "reduction": "rmse"}})];
    let missing = Assignment::from([("other".to_string(), vec![10.0])]);
    let error = sensitivities(request(criteria.clone()), Some(&missing))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("assignment misses decision `dose`"),
        "{error}"
    );
    let wide = Assignment::from([("dose".to_string(), vec![10.0, 20.0])]);
    let error = sensitivities(request(criteria.clone()), Some(&wide))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("decision `dose` needs 1 value(s), assignment has 2"),
        "{error}"
    );
    let negative = Assignment::from([("dose".to_string(), vec![-10.0])]);
    let error = sensitivities(request(criteria.clone()), Some(&negative))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("value -10 is outside the natural domain"),
        "{error}"
    );
    let right = Assignment::from([("dose".to_string(), vec![10.0])]);
    sensitivities(request(criteria), Some(&right)).expect("a matching point is evaluated");
}
