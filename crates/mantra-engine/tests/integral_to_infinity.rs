//! Issue #237: the certified `integral_to_infinity` metric.
//!
//! Every linear kernel's integral of its endpoint over `[0, inf)` after a set of doses has a
//! closed form that no kernel code computes: the total amount eliminated from central is the total
//! dose, so `integral C = sum(F D) / CL` and `integral A_central = sum(F D) / k10`. The metric must
//! give it whatever window end the scenario is cut at (the window's quadrature plus the tail from
//! the kernel's generator), report the tail's certificate, and refuse what it cannot certify.

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::derived_metrics::report::MetricStatus;
use mantra_engine::derived_metrics::request::DerivedMetricRequest;
use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/");
    serde_json::from_slice(&std::fs::read(format!("{path}{name}.model.json")).unwrap()).unwrap()
}

/// One subject's doses `(time, administration, amount)` and one observation (stripped).
fn events(doses: &[(f64, &str, f64)]) -> Value {
    let mut records: Vec<Value> = doses
        .iter()
        .enumerate()
        .map(|(row, (time, administration, amount))| {
            json!({"subject": "s", "time": time, "order": 0, "source_row": row,
                "kind": "dose", "administration": administration, "amount": amount})
        })
        .collect();
    records.push(
        json!({"subject": "s", "time": 1.0, "order": 1, "source_row": doses.len(),
        "kind": "observation", "value": 1.0}),
    );
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    })
}

fn bound(model: &Value, events: &Value) -> (ExecutableModelPlan, SubjectEvents) {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population.subjects[0].clone())
}

fn request(endpoint: &str, end: f64) -> DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": endpoint},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
            "event_side": "before", "end_event_side": "after"},
        "metrics": [{"id": "auc_inf", "kind": "integral_to_infinity"},
            {"id": "auc", "kind": "integral"}],
        "population": {"kind": "typical"},
        "numerics": {"absolute_tolerance": 1e-12, "relative_tolerance": 1e-11,
            "maximum_refinements": 40}
    }))
    .unwrap()
}

fn at_zero(plan: &ExecutableModelPlan) -> SubjectLatent {
    SubjectLatent {
        eta: vec![0.0; plan.eta_dimension()],
        occasion: Vec::new(),
        period: Vec::new(),
        group: Vec::new(),
    }
}

/// `(integral_to_infinity, integral over the window, tail fraction)`.
fn evaluate(model: &Value, events: &Value, endpoint: &str, end: f64) -> (f64, f64, f64) {
    let (plan, subject) = bound(model, events);
    let results = evaluate_subject_metrics(
        &plan,
        &subject,
        &at_zero(&plan),
        &request(endpoint, end),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(results[0].status, MetricStatus::Ok, "{:?}", results[0]);
    let tail = results[0]
        .certificate
        .tail
        .as_ref()
        .expect("a tail certificate");
    assert_eq!(tail.method, "analytic_linear_generator");
    assert!(tail.slowest_rate > 0.0);
    (
        results[0].value.unwrap(),
        results[1].value.unwrap(),
        tail.tail_fraction,
    )
}

fn assert_close(value: f64, exact: f64, tolerance: f64, label: &str) {
    assert!(
        (value - exact).abs() <= tolerance * exact.abs(),
        "{label}: {value} vs {exact} (relative {:e})",
        (value - exact).abs() / exact.abs()
    );
}

fn endpoint_of(model: &Value) -> String {
    model["scientific_model"]["endpoints"][0]["id"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn one_compartment_oral_integral_to_infinity_is_dose_over_clearance() {
    let model = fixture("one_compartment_oral");
    let parameters = &model["scientific_model"]["parameters"];
    let cl = parameters
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    let doses = events(&[(0.0, "extravascular", 100.0), (12.0, "extravascular", 50.0)]);
    let endpoint = endpoint_of(&model);
    for end in [12.0, 24.0, 400.0] {
        let (auc_inf, auc, fraction) = evaluate(&model, &doses, &endpoint, end);
        assert_close(auc_inf, 150.0 / cl, 1e-9, &format!("end {end}"));
        // The window integral alone is short of it by exactly the tail.
        assert!(auc <= auc_inf * (1.0 + 1e-12));
        assert!(
            (fraction - (1.0 - auc / auc_inf)).abs() < 1e-9,
            "tail fraction {fraction}"
        );
    }
}

#[test]
fn mammillary_integrals_to_infinity_are_dose_over_clearance() {
    for (name, administration, cl) in [
        ("mammillary_two_compartment", "iv", 1.0),
        (
            "mammillary_four_compartment_extravascular",
            "extravascular",
            1.5,
        ),
    ] {
        let model = fixture(name);
        let doses = events(&[(0.0, administration, 100.0), (6.0, administration, 80.0)]);
        let endpoint = endpoint_of(&model);
        for end in [6.0, 30.0] {
            let (auc_inf, _, _) = evaluate(&model, &doses, &endpoint, end);
            assert_close(auc_inf, 180.0 / cl, 1e-8, &format!("{name} end {end}"));
        }
    }
}

#[test]
fn matrix_exponential_amount_integral_to_infinity_is_dose_over_elimination() {
    let model = fixture("two_compartment_matrix_exponential");
    // k10 = CL / V1 = 4 / 20; the endpoint reads the central amount.
    let doses = events(&[(0.0, "iv", 100.0)]);
    let endpoint = endpoint_of(&model);
    for end in [2.0, 50.0] {
        let (auc_inf, _, _) = evaluate(&model, &doses, &endpoint, end);
        assert_close(auc_inf, 100.0 / 0.2, 1e-8, &format!("end {end}"));
    }
}

/// A one-compartment elimination written as a `generic_ode`, which compilation proves affine.
fn affine_ode() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "affine-ode-tail",
            "parameters": [
                {"id": "K", "value": 0.25, "unit": {"symbol": "1/h"}, "domain": "positive",
                    "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "positive",
                    "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.04]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [],
        "capability_requirements": []
    })
}

#[test]
fn an_affine_generic_ode_integral_to_infinity_is_dose_over_elimination() {
    let doses = events(&[(0.0, "iv", 100.0)]);
    for end in [1.0, 40.0] {
        let (auc_inf, _, _) = evaluate(&affine_ode(), &doses, "DV", end);
        assert_close(auc_inf, 100.0 / 0.25, 1e-8, &format!("end {end}"));
    }
    // Forcing the integrator takes the system off the generator, and the metric is refused by
    // name rather than given from a finite horizon.
    let (plan, subject) = bound(&affine_ode(), &doses);
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    let error = evaluate_subject_metrics(
        &plan,
        &subject,
        &at_zero(&plan),
        &request("DV", 10.0),
        &policy,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("proved affine"), "{error}");
}

#[test]
fn a_nonlinear_kernel_is_refused_by_name() {
    let model = fixture("one_compartment_iv_bolus_michaelis_menten");
    let doses = events(&[(0.0, "iv", 100.0)]);
    let (plan, subject) = bound(&model, &doses);
    let error = evaluate_subject_metrics(
        &plan,
        &subject,
        &at_zero(&plan),
        &request(&endpoint_of(&model), 10.0),
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("integral to infinity"), "{error}");
}

#[test]
fn a_dose_after_the_window_end_leaves_the_tail_uncertified() {
    let model = fixture("one_compartment_oral");
    let doses = events(&[(0.0, "extravascular", 100.0), (24.0, "extravascular", 50.0)]);
    let (plan, subject) = bound(&model, &doses);
    let results = evaluate_subject_metrics(
        &plan,
        &subject,
        &at_zero(&plan),
        &request(&endpoint_of(&model), 12.0),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(results[0].status, MetricStatus::TailNotCertified);
    assert!(results[0].value.is_none(), "never the finite integral");
    assert!(
        results[0]
            .certificate
            .termination_reason
            .contains("follows the window end"),
        "{}",
        results[0].certificate.termination_reason
    );
    // The finite integral beside it is unaffected.
    assert_eq!(results[1].status, MetricStatus::Ok);
}

#[test]
fn a_sampled_trajectory_is_refused_by_name() {
    let model = fixture("one_compartment_oral");
    let doses = events(&[(0.0, "extravascular", 100.0)]);
    let (plan, subject) = bound(&model, &doses);
    let sampled: DerivedMetricRequest = serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": endpoint_of(&model)},
        "trajectory": {"kind": "sampled_prediction", "times": [0.5, 1.0, 2.0, 8.0],
            "interpolation": "linear_trapezoid"},
        "metrics": [{"id": "auc_inf", "kind": "integral_to_infinity"}],
        "population": {"kind": "typical"}
    }))
    .unwrap();
    let error = evaluate_subject_metrics(
        &plan,
        &subject,
        &at_zero(&plan),
        &sampled,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("extrapolation"), "{error}");
}
