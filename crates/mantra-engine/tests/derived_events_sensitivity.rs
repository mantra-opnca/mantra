//! Issue #255: decision gradients of the new derived metrics, checked against central differences
//! of the event document (the decision perturbed in the data and every metric recomputed through
//! the ordinary unseeded path), and the metrics that have no derivative refused by name.

use mantra_data::compile_event_document;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, MetricResult, SensitivityStatus,
};
use mantra_model::{load_model_package, DecisionSeedLayout, DoseSeedField, RuntimePolicy};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn events(second_amount: f64, second_time: f64) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "extravascular", "amount": 100.0},
            {"subject": "s1", "time": second_time, "order": 0, "source_row": 1, "kind": "dose",
             "administration": "extravascular", "amount": second_amount}
        ]
    }))
    .unwrap()
}

fn request(trajectory: Value, series: Value, metrics: Value) -> DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "DV"},
        "trajectory": trajectory,
        "series": series,
        "metrics": metrics
    }))
    .unwrap()
}

fn run(
    request: &DerivedMetricRequest,
    document: &[u8],
    seed: Option<DoseSeedField>,
) -> Vec<MetricResult> {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let mut plan = package.compile().unwrap();
    if let Some(field) = seed {
        plan = plan.with_decision_seeds(DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((1, field), vec![1.0])]),
            regimen: None,
        });
    }
    let document = mantra_data::load_event_document(document).unwrap().document;
    compute_derived_metrics(
        &plan,
        &compile_event_document(&document).unwrap(),
        request,
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap()
    .results
    .remove(0)
    .metrics
}

/// The real number a metric reports (its time or its value, or an exact event time).
fn number(metric: &MetricResult) -> f64 {
    if let Some(mantra_engine::derived_metrics::MetricOutput::EventTime {
        observation: mantra_engine::derived_metrics::EventTimeObservation::ExactEvent { time },
        ..
    }) = &metric.output
    {
        return *time;
    }
    metric.time.or(metric.value).unwrap()
}

/// Every metric in `differentiable` agrees with a central difference in `field` (the second
/// dose's amount or time); every metric in `refused` is non-differentiable with a reason.
fn check(
    request: &DerivedMetricRequest,
    field: DoseSeedField,
    step: f64,
    differentiable: &[&str],
    refused: &[&str],
) {
    let (amount, time) = (80.0, 8.0);
    let analytic = run(request, &events(amount, time), Some(field));
    let bumped = |delta: f64| match field {
        DoseSeedField::Amount => run(request, &events(amount + delta, time), None),
        DoseSeedField::Time => run(request, &events(amount, time + delta), None),
        _ => unreachable!(),
    };
    let (up, down) = (bumped(step), bumped(-step));
    // A check of zeros against zeros proves nothing: all but the declared-constant ones move.
    let moving = analytic
        .iter()
        .filter(|m| differentiable.contains(&m.id.as_str()))
        .filter(|m| {
            m.sensitivity
                .as_ref()
                .unwrap()
                .gradient
                .first()
                .is_some_and(|g| g.abs() > 1e-6)
        })
        .count();
    let still: Vec<(&str, f64, f64)> = analytic
        .iter()
        .enumerate()
        .filter(|(_, m)| differentiable.contains(&m.id.as_str()))
        .filter(|(_, m)| {
            m.sensitivity
                .as_ref()
                .unwrap()
                .gradient
                .first()
                .is_none_or(|g| g.abs() <= 1e-6)
        })
        .map(|(i, m)| (m.id.as_str(), number(&up[i]), number(&down[i])))
        .collect();
    assert!(
        moving + 1 >= differentiable.len(),
        "only {moving} gradients move: {still:?}"
    );
    for (index, metric) in analytic.iter().enumerate() {
        let sensitivity = metric.sensitivity.as_ref().unwrap();
        if differentiable.contains(&metric.id.as_str()) {
            assert_eq!(
                sensitivity.status,
                SensitivityStatus::Differentiable,
                "{} d/d{field:?}: {:?}",
                metric.id,
                sensitivity.reason
            );
            let expected = (number(&up[index]) - number(&down[index])) / (2.0 * step);
            let got = sensitivity.gradient[0];
            assert!(
                (got - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
                "{} d/d{field:?}: forward-mode {got} vs central difference {expected}",
                metric.id
            );
        } else if refused.contains(&metric.id.as_str()) {
            assert_eq!(
                sensitivity.status,
                SensitivityStatus::NonDifferentiable,
                "{}",
                metric.id
            );
            assert!(sensitivity.reason.is_some());
            assert!(sensitivity.gradient.is_empty());
        }
    }
}

fn continuous() -> Value {
    json!({"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
           "event_side": "after"})
}

fn continuous_metrics() -> Value {
    json!([
        {"id": "excess", "kind": "excess_integral", "threshold": 2.0},
        {"id": "deficit", "kind": "deficit_integral", "threshold": 2.0},
        {"id": "fraction", "kind": "condition_duration_fraction",
         "condition": {"comparison": "greater_than", "threshold": 2.0}},
        {"id": "ttc", "kind": "time_to_condition", "origin": 10.0, "horizon": 24.0,
         "condition": {"comparison": "less_than", "threshold": 2.0}},
        {"id": "restricted", "kind": "restricted_event_free_time", "origin": 10.0, "horizon": 24.0,
         "condition": {"comparison": "less_than", "threshold": 2.0}},
        {"id": "restricted_never", "kind": "restricted_event_free_time", "origin": 10.0,
         "horizon": 24.0, "condition": {"comparison": "greater_than", "threshold": 50.0}},
        {"id": "third", "kind": "time_of_nth_crossing", "threshold": 2.0, "direction": "either",
         "n": 3},
        {"id": "last", "kind": "last_crossing", "threshold": 2.0, "direction": "either"},
        {"id": "change", "kind": "change_from_reference_at_time", "time": 12.0,
         "direction": "decrease",
         "reference": {"kind": "trajectory_value", "time": 2.0}},
        {"id": "percent", "kind": "percent_change_from_reference_at_time", "time": 12.0,
         "direction": "decrease",
         "reference": {"kind": "trajectory_value", "time": 2.0}},
        {"id": "moving", "kind": "value_at_time", "series": "avg4", "time": 14.0},
        {"id": "cumulative", "kind": "value_at_time", "series": "cum", "time": 20.0},
        {"id": "probability", "kind": "probability_of_condition", "time": 12.0,
         "condition": {"comparison": "greater_than_or_equal", "threshold": 2.0}},
        {"id": "indicator", "kind": "condition_at_time", "time": 12.0,
         "condition": {"comparison": "greater_than", "threshold": 2.0}},
        {"id": "count", "kind": "crossing_count", "threshold": 2.0, "direction": "either"},
        {"id": "episodes", "kind": "episodes",
         "condition": {"comparison": "greater_than", "threshold": 2.0}}
    ])
}

fn averages() -> Value {
    json!([
        {"id": "avg4", "transform": {"kind": "moving_time_average", "width": 4.0,
         "alignment": "trailing", "incomplete_window": "non_evaluable"}},
        {"id": "cum", "transform": {"kind": "cumulative_time_average", "origin": 0.0}}
    ])
}

const DIFFERENTIABLE: &[&str] = &[
    "excess",
    "deficit",
    "fraction",
    "ttc",
    "restricted",
    "restricted_never",
    "third",
    "last",
    "change",
    "percent",
    "moving",
    "cumulative",
    "probability",
];
const REFUSED: &[&str] = &["indicator", "count", "episodes"];

#[test]
fn continuous_gradients_in_a_dose_amount_match_central_differences() {
    let request = request(continuous(), averages(), continuous_metrics());
    check(
        &request,
        DoseSeedField::Amount,
        1e-3,
        DIFFERENTIABLE,
        REFUSED,
    );
}

#[test]
fn continuous_gradients_in_a_dose_time_match_central_differences() {
    // Moving the second dose moves a jump of the absorption input inside the window (the oral
    // trajectory itself is continuous there, so the averages carry no Dirac mass).
    let request = request(continuous(), averages(), continuous_metrics());
    check(&request, DoseSeedField::Time, 1e-4, DIFFERENTIABLE, REFUSED);
}

#[test]
fn sampled_gradients_match_central_differences_and_visit_events_are_refused() {
    let request = request(
        json!({"kind": "sampled_prediction", "times": [0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 24.0],
               "interpolation": "linear_trapezoid"}),
        json!([]),
        json!([
            {"id": "excess", "kind": "excess_integral", "threshold": 2.0},
            {"id": "change", "kind": "percent_change_from_reference_at_time", "time": 12.0,
             "direction": "decrease", "reference": {"kind": "trajectory_value", "time": 2.0}},
            {"id": "probability", "kind": "probability_of_condition", "time": 12.0,
             "condition": {"comparison": "less_than", "threshold": 2.0}},
            {"id": "visit", "kind": "time_to_condition", "origin": 9.0, "horizon": 24.0,
             "detection": "visit_time",
             "condition": {"comparison": "less_than", "threshold": 2.0}}
        ]),
    );
    check(
        &request,
        DoseSeedField::Amount,
        1e-3,
        &["excess", "change", "probability"],
        &["visit"],
    );
}

/// The probability metric's value and its gradient in the second dose's amount under the oral
/// fixture with its likelihood replaced.
fn probability_under(
    likelihood: &Value,
    residuals: &Value,
    amount: f64,
    seeded: bool,
) -> MetricResult {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = likelihood.clone();
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend(residuals.as_array().unwrap().iter().cloned());
    let mut plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    if seeded {
        plan = plan.with_decision_seeds(DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((1, DoseSeedField::Amount), vec![1.0])]),
            regimen: None,
        });
    }
    let events = mantra_data::load_event_document(&events(amount, 8.0))
        .unwrap()
        .document;
    // At 12 h the prediction is near 2.66, so the tail moves with the dose.
    let request = request(
        continuous(),
        json!([]),
        json!([{"id": "p", "kind": "probability_of_condition", "time": 12.0,
                "condition": {"comparison": "greater_than", "threshold": 2.5}}]),
    );
    compute_derived_metrics(
        &plan,
        &compile_event_document(&events).unwrap(),
        &request,
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap()
    .results
    .remove(0)
    .metrics
    .remove(0)
}

#[test]
fn every_closed_form_tail_has_its_prediction_derivative_and_a_library_tail_has_none() {
    let residual = |id: &str, value: f64, domain: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain,
               "role": "residual"})
    };
    let kinds = [
        (
            json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
            json!([residual("SIGMA_PROP", 0.2, "nonnegative")]),
        ),
        (
            json!({"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"}),
            json!([
                residual("SIGMA_PROP", 0.2, "nonnegative"),
                residual("POWER", 0.8, "real")
            ]),
        ),
        (
            json!({"kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD",
                   "sigma_prop": "SIGMA_PROP"}),
            json!([
                residual("SIGMA_ADD", 0.1, "nonnegative"),
                residual("SIGMA_PROP", 0.15, "nonnegative")
            ]),
        ),
        (
            json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"}),
            json!([residual("SIGMA_LOG", 0.2, "nonnegative")]),
        ),
    ];
    let step = 1e-3;
    for (likelihood, residuals) in &kinds {
        let analytic = probability_under(likelihood, residuals, 80.0, true);
        let sensitivity = analytic.sensitivity.as_ref().unwrap();
        assert_eq!(
            sensitivity.status,
            SensitivityStatus::Differentiable,
            "{likelihood}: {:?}",
            sensitivity.reason
        );
        let up = probability_under(likelihood, residuals, 80.0 + step, false)
            .value
            .unwrap();
        let down = probability_under(likelihood, residuals, 80.0 - step, false)
            .value
            .unwrap();
        let expected = (up - down) / (2.0 * step);
        let got = sensitivity.gradient[0];
        assert!(
            expected.abs() > 1e-4,
            "{likelihood}: a flat tail checks nothing"
        );
        assert!(
            (got - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
            "{likelihood}: forward-mode {got} vs central difference {expected}"
        );
    }
    // A library law's tail is integrated through its own CDF expression: no derivative here.
    let normal = probability_under(
        &json!({"kind": "distribution", "family": "normal",
                "parameters": {"mu": {"prediction": {"link": "identity"}},
                               "sigma": {"residual": {"id": "SIGMA"}}}}),
        &json!([residual("SIGMA", 0.5, "nonnegative")]),
        80.0,
        true,
    );
    let sensitivity = normal.sensitivity.unwrap();
    assert_eq!(sensitivity.status, SensitivityStatus::NonDifferentiable);
    assert_eq!(
        sensitivity.reason.as_deref(),
        Some(
            "this observation law's tail has no closed-form derivative in its prediction (a \
             discrete or numerically integrated law)"
        )
    );
}
