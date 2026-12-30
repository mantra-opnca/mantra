//! Issue #105: initial compartment amounts and reset events.
//!
//! Expected values are closed-form solutions of the linear one-compartment system, derived by
//! hand here rather than through any MANTRA kernel, so a kernel that silently starts at zero, drops
//! the baseline after the first dose, ignores a reset, or omits `d(baseline)/d(theta)` fails.

use mantra_data::{compile_events, EventKind, EventRecord};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_joint_third_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;
const A0: f64 = 60.0;
const DEPOT0: f64 = 50.0;

fn base_document() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
}

/// The oral fixture plus a fixed `A0` and an individual `A0_i = A0 * exp(ETA_V)` baseline.
fn model(initial_state: Value, extravascular: bool) -> Result<ExecutableModelPlan, String> {
    let mut document = base_document();
    let scientific = &mut document["scientific_model"];
    scientific["parameters"].as_array_mut().unwrap().insert(
        3,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "A0_i", "unit": {"symbol": "mg"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "A0"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}
        }));
    if !extravascular {
        let component = &mut scientific["components"][0];
        component["administration"] = json!("iv_bolus");
        component.as_object_mut().unwrap().remove("absorption_rate");
        scientific["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "Ka");
        scientific["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "Ka_i");
        let group = &mut scientific["random_effects"][0];
        group["effects"].as_array_mut().unwrap().pop();
        group["covariance"].as_array_mut().unwrap().pop();
        for row in group["covariance"].as_array_mut().unwrap() {
            row.as_array_mut().unwrap().pop();
        }
    }
    scientific["components"][0]["initial_state"] = initial_state;
    let package = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map_err(|error| error.to_string())?
        .package;
    package.compile().map_err(|error| error.to_string())
}

fn record(row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order,
        source_row: row,
        event,
    }
}

fn observe(row: usize, time: f64) -> EventRecord {
    record(row, time, None, EventKind::Observation { value: 0.0 })
}

fn iv_dose(row: usize, time: f64, order: Option<i32>, amount: f64) -> EventRecord {
    record(
        row,
        time,
        order,
        EventKind::Dose {
            administration: mantra_data::DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn reset(row: usize, time: f64, order: Option<i32>, compartments: &[&str]) -> EventRecord {
    record(
        row,
        time,
        order,
        EventKind::Reset {
            compartments: compartments.iter().map(|name| name.to_string()).collect(),
            assignment: None,
            steady_state: None,
        },
    )
}

fn central_baseline() -> Value {
    json!({"central": {"source": "individual", "id": "A0_i"}})
}

fn predictions(model: &ExecutableModelPlan, records: &[EventRecord], eta: &[f64]) -> Vec<f64> {
    let population = compile_events(records).unwrap();
    simulate_subject(
        model,
        &population.subjects[0],
        eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|prediction| prediction.prediction)
    .collect()
}

#[test]
fn iv_baseline_decays_from_the_declared_amount_with_no_dose() {
    let plan = model(
        json!({"central": {"source": "literal", "value": 80.0}}),
        false,
    )
    .unwrap();
    let k = CL / V;
    let actual = predictions(&plan, &[observe(0, 0.0), observe(1, 3.0)], &[0.0, 0.0]);
    assert!(
        (actual[0] - 80.0 / V).abs() < 1e-12,
        "t=0 must read the baseline"
    );
    assert!((actual[1] - 80.0 / V * math::exp(-k * 3.0)).abs() < 1e-12);
}

#[test]
fn baseline_superposes_with_a_later_dose_instead_of_being_overwritten() {
    let plan = model(
        json!({"central": {"source": "literal", "value": 80.0}}),
        false,
    )
    .unwrap();
    let k = CL / V;
    let actual = predictions(
        &plan,
        &[iv_dose(0, 1.0, None, 100.0), observe(1, 2.0)],
        &[0.0, 0.0],
    );
    let expected = (80.0 * math::exp(-k * 2.0) + 100.0 * math::exp(-k * 1.0)) / V;
    assert!((actual[0] - expected).abs() < 1e-12);
}

#[test]
fn oral_depot_and_central_baselines_follow_the_bateman_solution() {
    let plan = model(
        json!({"central": {"source": "literal", "value": 30.0},
               "depot": {"source": "literal", "value": DEPOT0}}),
        true,
    )
    .unwrap();
    let k = CL / V;
    let t = 2.0;
    let central = 30.0 * math::exp(-k * t)
        + KA * DEPOT0 / (KA - k) * (math::exp(-k * t) - math::exp(-KA * t));
    let actual = predictions(&plan, &[observe(0, t)], &[0.0, 0.0, 0.0]);
    assert!((actual[0] - central / V).abs() < 1e-12);
}

#[test]
fn reset_returns_a_literal_baseline_and_discards_the_dosed_state() {
    let plan = model(
        json!({"central": {"source": "literal", "value": 80.0}}),
        false,
    )
    .unwrap();
    let k = CL / V;
    // Dose at 0, reset at 2 (order 0), observe at 2.5: the dose is gone, only the baseline remains.
    let actual = predictions(
        &plan,
        &[
            iv_dose(0, 0.0, Some(0), 100.0),
            reset(1, 2.0, None, &[]),
            observe(2, 2.5),
        ],
        &[0.0, 0.0],
    );
    assert!((actual[0] - 80.0 / V * math::exp(-k * 0.5)).abs() < 1e-12);
}

#[test]
fn reset_without_a_declared_baseline_zeroes_the_compartment() {
    let plan = model(json!({}), false).unwrap();
    let actual = predictions(
        &plan,
        &[
            iv_dose(0, 0.0, None, 100.0),
            reset(1, 1.0, None, &["central"]),
            observe(2, 1.5),
        ],
        &[0.0, 0.0],
    );
    assert_eq!(actual[0], 0.0);
}

#[test]
fn reset_and_dose_at_one_time_require_explicit_order_and_honor_it() {
    let plan = model(json!({}), false).unwrap();
    let k = CL / V;
    let ambiguous = compile_events(&[
        reset(0, 1.0, None, &[]),
        iv_dose(1, 1.0, None, 40.0),
        observe(2, 2.0),
    ]);
    assert!(
        ambiguous.is_err(),
        "reset sharing a time with a dose needs order"
    );
    // reset then dose keeps the dose; dose then reset erases it.
    let reset_first = predictions(
        &plan,
        &[
            reset(0, 1.0, Some(0), &[]),
            iv_dose(1, 1.0, Some(1), 40.0),
            observe(2, 2.0),
        ],
        &[0.0, 0.0],
    );
    assert!((reset_first[0] - 40.0 / V * math::exp(-k)).abs() < 1e-12);
    let dose_first = predictions(
        &plan,
        &[
            iv_dose(0, 1.0, Some(0), 40.0),
            reset(1, 1.0, Some(1), &[]),
            observe(2, 2.0),
        ],
        &[0.0, 0.0],
    );
    assert_eq!(dose_first[0], 0.0);
}

#[test]
fn partial_reset_only_touches_the_named_compartment() {
    let plan = model(
        json!({"central": {"source": "literal", "value": 30.0},
               "depot": {"source": "literal", "value": DEPOT0}}),
        true,
    )
    .unwrap();
    let k = CL / V;
    let t = 1.0;
    // Resetting `depot` at t restores DEPOT0 while central keeps its evolved amount.
    let central_at_t = 30.0 * math::exp(-k * t)
        + KA * DEPOT0 / (KA - k) * (math::exp(-k * t) - math::exp(-KA * t));
    let dt = 0.5;
    let expected = central_at_t * math::exp(-k * dt)
        + KA * DEPOT0 / (KA - k) * (math::exp(-k * dt) - math::exp(-KA * dt));
    let actual = predictions(
        &plan,
        &[reset(0, t, None, &["depot"]), observe(1, t + dt)],
        &[0.0, 0.0, 0.0],
    );
    assert!((actual[0] - expected / V).abs() < 1e-12);
}

#[test]
fn parameter_valued_baseline_carries_exact_first_order_sensitivities() {
    let plan = model(central_baseline(), false).unwrap();
    // fixed effects: CL, V, A0 (in declaration order, log chart); etas: ETA_CL, ETA_V.
    assert_eq!(
        plan.fixed_parameter_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["CL", "V", "A0"]
    );
    let (eta_cl, eta_v, t) = (0.15_f64, -0.2_f64, 1.5_f64);
    let cl = CL * math::exp(eta_cl);
    let v = V * math::exp(eta_v);
    let k = cl / v;
    let population = compile_events(&[observe(0, t)]).unwrap();
    let sensitivity = simulate_subject_with_sensitivities(
        &plan,
        &population.subjects[0],
        &[eta_cl, eta_v],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .remove(0);
    // prediction = A0 exp(eta_V) / (V exp(eta_V)) * exp(-k t) = (A0 / V) exp(-k t)
    let prediction = A0 / V * math::exp(-k * t);
    assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
    let kt = k * t;
    // d/dlogCL, d/dlogV, d/dlogA0 (fixed effects are on the log chart, so d/dlog x = x d/dx).
    let fixed = [-kt * prediction, (-1.0 + kt) * prediction, prediction];
    for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(fixed) {
        assert!((actual - expected).abs() < 1e-11, "{actual} vs {expected}");
    }
    // d/dETA_CL = -k t p; d/dETA_V = 0 in the ratio (baseline scales with V_i), plus k t p from k.
    let eta_expected = [-kt * prediction, kt * prediction];
    for (actual, expected) in sensitivity.eta_derivatives.iter().zip(eta_expected) {
        assert!((actual - expected).abs() < 1e-11, "{actual} vs {expected}");
    }
}

#[test]
fn second_order_styles_agree_with_the_first_order_gradient_for_a_parameter_baseline() {
    let plan = model(central_baseline(), false).unwrap();
    let eta = [0.15, -0.2];
    let population = compile_events(&[observe(0, 1.5)]).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let first = simulate_subject_with_sensitivities(&plan, &population.subjects[0], &eta, solver)
        .unwrap()
        .remove(0);
    let eta_only = simulate_subject_with_second_order_sensitivities(
        &plan,
        &population.subjects[0],
        &eta,
        solver,
    )
    .unwrap()
    .remove(0);
    let joint = simulate_subject_with_joint_second_order_sensitivities(
        &plan,
        &population.subjects[0],
        &eta,
        solver,
    )
    .unwrap()
    .remove(0);
    let p = plan.fixed_parameter_ids.len();
    for i in 0..eta.len() {
        assert!((eta_only.eta_gradient[i] - first.eta_derivatives[i]).abs() < 1e-12);
        assert!((joint.gradient[p + i] - first.eta_derivatives[i]).abs() < 1e-12);
    }
    for i in 0..p {
        assert!((joint.gradient[i] - first.fixed_log_derivatives[i]).abs() < 1e-12);
    }
    // Second derivative w.r.t. log A0 is exactly the prediction itself (linear in A0, log chart
    // adds A0 * d/dA0 twice): d²p/dlogA0² = p.
    let a0 = p - 1;
    assert!((joint.hessian[a0][a0] - first.prediction.prediction).abs() < 1e-11);
}

#[test]
fn compile_rejects_unaddressable_or_invalid_baselines() {
    let unknown = model(
        json!({"peripheral_1": {"source": "literal", "value": 1.0}}),
        false,
    );
    assert!(unknown
        .unwrap_err()
        .contains("not an addressable compartment"));
    let negative = model(
        json!({"central": {"source": "literal", "value": -1.0}}),
        false,
    );
    assert!(negative.unwrap_err().contains("non-negative"));
    let unresolved = model(
        json!({"central": {"source": "individual", "id": "nope"}}),
        false,
    );
    assert!(unresolved
        .unwrap_err()
        .contains("unresolved individual parameter"));
    // An IV component has no depot, so naming one is an explicit error, not a silent zero start.
    let no_depot = model(json!({"depot": {"source": "literal", "value": 1.0}}), false);
    assert!(no_depot
        .unwrap_err()
        .contains("not an addressable compartment"));
}

#[test]
fn reset_naming_an_unknown_compartment_is_an_error_not_a_noop() {
    let plan = model(json!({}), false).unwrap();
    let population = compile_events(&[reset(0, 1.0, None, &["depot"]), observe(1, 2.0)]).unwrap();
    let error = simulate_subject(
        &plan,
        &population.subjects[0],
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("does not declare"));
}

// ---------------------------------------------------------------------------------------------
// generic_ode and matrix_exponential
// ---------------------------------------------------------------------------------------------

use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    simulate_subject_with_joint_higher_order_sensitivities,
};

/// The integrator, also for a `generic_ode` compilation proves affine in its state: the tests that
/// call it exercise the integrator's own primitives (the checkpointed adjoint, the directional
/// solves, its batching and tolerances), which the matrix-exponential backend refuses by name
/// (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

/// One-compartment IV as a `generic_ode` component predicting the Central *amount*: the oral
/// fixture's IV reduction plus `A0`/`A0_i`, `dCentral/dt = -(CL_i / V_i) Central`.
fn ode_model(initial_state: Value) -> Result<ExecutableModelPlan, String> {
    let mut document = base_document();
    let scientific = &mut document["scientific_model"];
    scientific["parameters"].as_array_mut().unwrap().insert(
        3,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka");
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    individual.retain(|p| p["id"] != "Ka_i");
    individual.push(json!({
        "id": "A0_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "A0"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}
    }));
    individual.push(json!({
        "id": "K_i", "unit": {"symbol": "1/h"},
        "expression": {"op": "divide",
                       "numerator": {"op": "individual", "id": "CL_i"},
                       "denominator": {"op": "individual", "id": "V_i"}}
    }));
    let group = &mut scientific["random_effects"][0];
    group["effects"].as_array_mut().unwrap().pop();
    group["covariance"].as_array_mut().unwrap().pop();
    for row in group["covariance"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    scientific["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}, "initial_state": initial_state
    }]);
    scientific["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    let package = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map_err(|error| error.to_string())?
        .package;
    package.compile().map_err(|error| error.to_string())
}

fn ode_baseline() -> Value {
    json!({"Central": {"source": "individual", "id": "A0_i"}})
}

fn amount_prediction(a0: f64, eta_cl: f64, eta_v: f64, t: f64) -> f64 {
    let (cl, v) = (CL * math::exp(eta_cl), V * math::exp(eta_v));
    a0 * math::exp(eta_v) * math::exp(-cl / v * t)
}

#[test]
fn generic_ode_baseline_decays_and_carries_exact_sensitivities_at_every_order() {
    let plan = ode_model(ode_baseline()).unwrap();
    assert_eq!(
        plan.fixed_parameter_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["CL", "V", "A0"]
    );
    let (eta_cl, eta_v, t) = (0.15_f64, -0.2_f64, 1.5_f64);
    let eta = [eta_cl, eta_v];
    let population = compile_events(&[observe(0, t)]).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let k = CL / V * math::exp(eta_cl - eta_v);
    let prediction = amount_prediction(A0, eta_cl, eta_v, t);
    let kt = k * t;
    // Order: [dlogCL, dlogV, dlogA0] then [dETA_CL, dETA_V].
    let expected = [
        -kt * prediction,
        kt * prediction,
        prediction,
        -kt * prediction,
        prediction + kt * prediction,
    ];

    let value = predictions(&plan, &[observe(0, t)], &eta);
    assert!(
        (value[0] - prediction).abs() < 1e-6 * prediction,
        "{} vs {prediction}",
        value[0]
    );

    let first = simulate_subject_with_sensitivities(&plan, &population.subjects[0], &eta, solver)
        .unwrap()
        .remove(0);
    let flat: Vec<f64> = first
        .fixed_log_derivatives
        .iter()
        .chain(&first.eta_derivatives)
        .copied()
        .collect();
    for (actual, want) in flat.iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-6,
            "first order {actual} vs {want}"
        );
    }
    let joint = simulate_subject_with_joint_second_order_sensitivities(
        &plan,
        &population.subjects[0],
        &eta,
        solver,
    )
    .unwrap()
    .remove(0);
    for (actual, want) in joint.gradient.iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-6,
            "joint second order {actual} vs {want}"
        );
    }
    // d²p/dlogA0² = p (linear in A0 on the log chart).
    assert!((joint.hessian[2][2] - prediction).abs() < 1e-6);
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &population.subjects[0],
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap()
    .remove(0);
    for (actual, want) in higher.dual.d1.iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-6,
            "joint higher order {actual} vs {want}"
        );
    }
    assert!((higher.dual.d2[2][2] - prediction).abs() < 1e-6);
    assert!((higher.dual.d3[[2, 2, 2]] - prediction).abs() < 1e-6);
}

#[test]
fn generic_ode_reset_restores_the_baseline_and_drops_the_dose() {
    let plan = ode_model(ode_baseline()).unwrap();
    let eta = [0.0, 0.1];
    let k = CL / V * math::exp(0.0_f64 - 0.1);
    let a0_i = A0 * math::exp(0.1_f64);
    let actual = predictions(
        &plan,
        &[
            iv_dose(0, 0.0, Some(0), 100.0),
            reset(1, 2.0, None, &[]),
            observe(2, 3.0),
        ],
        &eta,
    );
    assert!((actual[0] - a0_i * math::exp(-k * 1.0)).abs() < 1e-7);
}

/// The checkpointed adjoint's own accuracy is ~2e-5 relative on a plain dose trajectory (its
/// forward pass and quadrature run at diffsol's tolerance), so agreement with the forward-mode
/// gradient is asserted at 1e-4; a reset that mishandled the state jump or the baseline
/// sensitivity is off by >= 1e-3 (measured) and fails.
fn adjoint_matches_forward(plan: &ExecutableModelPlan, records: &[EventRecord], eta: &[f64]) {
    let population = compile_events(records).unwrap();
    let solver = integrator();
    let adjoint =
        conditional_nll_adjoint_gradient(plan, &population.subjects[0], eta, solver).unwrap();
    let dimension = adjoint.len();
    let directions: Vec<Vec<f64>> = (0..dimension)
        .map(|i| (0..dimension).map(|j| f64::from(i == j)).collect())
        .collect();
    let forward = conditional_nll_directional_derivative(
        plan,
        &population.subjects[0],
        eta,
        &directions,
        solver,
    )
    .unwrap();
    for (i, (a, f)) in adjoint.iter().zip(&forward).enumerate() {
        assert!(
            (a - f).abs() <= 1e-4 * (1.0 + f.abs()),
            "coordinate {i}: adjoint {a} vs forward {f}"
        );
    }
}

fn observed(row: usize, time: f64, value: f64) -> EventRecord {
    record(row, time, None, EventKind::Observation { value })
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_for_a_parameter_valued_baseline() {
    let plan = ode_model(ode_baseline()).unwrap();
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 2.5),
            observed(1, 2.0, 2.0),
            observed(2, 5.0, 1.2),
        ],
        &[0.15, -0.2],
    );
}

/// A subject observed only at time zero is not solved, and neither is a chunk whose only record is
/// at the boundary that opened it: the records read the starting state.
#[test]
fn checkpointed_adjoint_matches_forward_gradient_where_a_chunk_ends_at_its_start() {
    let plan = ode_model(ode_baseline()).unwrap();
    adjoint_matches_forward(&plan, &[observed(0, 0.0, 2.5)], &[0.15, -0.2]);
    adjoint_matches_forward(
        &plan,
        &[
            iv_dose(0, 0.0, Some(0), 40.0),
            observed(1, 1.0, 3.0),
            reset(2, 2.0, Some(0), &[]),
            record(3, 2.0, Some(1), EventKind::Observation { value: 2.1 }),
        ],
        &[0.15, -0.2],
    );
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_reset_and_a_dose() {
    let plan = ode_model(ode_baseline()).unwrap();
    adjoint_matches_forward(
        &plan,
        &[
            iv_dose(0, 1.0, None, 40.0),
            observed(1, 0.5, 2.5),
            observed(2, 1.5, 3.0),
            reset(3, 3.0, None, &[]),
            observed(4, 4.0, 2.0),
            observed(5, 6.0, 1.1),
        ],
        &[0.15, -0.2],
    );
}

/// The matrix-exponential kernel and the equivalent diffsol `generic_ode`, both with baselines in
/// two compartments (Central parameter-valued, Peripheral literal). They share no propagation algorithm.
fn matrix_and_ode_pair() -> (ExecutableModelPlan, ExecutableModelPlan) {
    // Two-compartment: Central <-> Peripheral with first-order elimination from Central, baselines
    // in both compartments, then a reset. The matrix-exponential kernel and the diffsol-based
    // generic_ode kernel share no propagation algorithm.
    let mut document = base_document();
    let scientific = &mut document["scientific_model"];
    let params = scientific["parameters"].as_array_mut().unwrap();
    params.retain(|p| p["id"] != "Ka");
    params.insert(
        3,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    individual.retain(|p| p["id"] != "Ka_i");
    for (id, rate) in [("K12_i", 0.3), ("K21_i", 0.2)] {
        individual.push(json!({"id": id, "unit": {"symbol": "1/h"},
                               "expression": {"op": "constant", "value": rate}}));
    }
    individual.push(json!({
        "id": "K10_i", "unit": {"symbol": "1/h"},
        "expression": {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                       "denominator": {"op": "individual", "id": "V_i"}}
    }));
    individual.push(json!({
        "id": "A0_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "A0"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}
    }));
    let group = &mut scientific["random_effects"][0];
    group["effects"].as_array_mut().unwrap().pop();
    group["covariance"].as_array_mut().unwrap().pop();
    for row in group["covariance"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    scientific["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Peripheral"}});
    let initial = json!({"Central": {"source": "individual", "id": "A0_i"},
                         "Peripheral": {"source": "literal", "value": 25.0}});
    let mut matrix_document = document.clone();
    matrix_document["scientific_model"]["components"] = json!([{
        "kind": "matrix_exponential", "id": "PK", "compartments": ["Central", "Peripheral"],
        "transfers": [{"from": "Central", "to": "Peripheral", "rate": "K12_i"},
                      {"from": "Peripheral", "to": "Central", "rate": "K21_i"}],
        "eliminations": [{"compartment": "Central", "rate": "K10_i"}],
        "dose_compartment": "Central", "initial_state": initial
    }]);
    let mut ode_document = document;
    let state = |id: &str| json!({"op": "state", "id": id});
    let rate = |id: &str| json!({"op": "individual", "id": id});
    let times = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    ode_document["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Peripheral"],
        "derivatives": [
            {"op": "add", "args": [
                {"op": "negate", "arg": {"op": "add", "args": [
                    times(rate("K12_i"), state("Central")),
                    times(rate("K10_i"), state("Central"))]}},
                times(rate("K21_i"), state("Peripheral"))]},
            {"op": "subtract", "left": times(rate("K12_i"), state("Central")),
             "right": times(rate("K21_i"), state("Peripheral"))}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}, "initial_state": initial
    }]);
    let build = |document: &Value| {
        load_model_package(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    (build(&matrix_document), build(&ode_document))
}

#[test]
fn matrix_exponential_baseline_matches_the_equivalent_generic_ode() {
    let (matrix, ode) = matrix_and_ode_pair();
    let records = [
        observe(0, 1.0),
        iv_dose(1, 2.0, None, 50.0),
        observe(2, 3.0),
        reset(3, 4.0, None, &["Peripheral"]),
        observe(4, 4.5),
        observe(5, 7.0),
    ];
    let eta = [0.1, -0.15];
    let (m, o) = (
        predictions(&matrix, &records, &eta),
        predictions(&ode, &records, &eta),
    );
    for (a, b) in m.iter().zip(&o) {
        assert!((a - b).abs() < 1e-6, "value {a} vs {b}");
    }
    assert!(m[0] > 0.0, "the peripheral baseline must be visible");
    let population = compile_events(&records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let dm = simulate_subject_with_sensitivities(&matrix, &population.subjects[0], &eta, solver)
        .unwrap();
    let dof =
        simulate_subject_with_sensitivities(&ode, &population.subjects[0], &eta, solver).unwrap();
    for (a, b) in dm.iter().zip(&dof) {
        let flat = |s: &mantra_engine::PredictionSensitivity| {
            s.fixed_log_derivatives
                .iter()
                .chain(&s.eta_derivatives)
                .copied()
                .collect::<Vec<_>>()
        };
        for (x, y) in flat(a).iter().zip(flat(b)) {
            assert!((x - y).abs() < 1e-6, "derivative {x} vs {y}");
        }
    }
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_reset_alone() {
    let plan = ode_model(ode_baseline()).unwrap();
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 2.5),
            observed(1, 1.5, 3.0),
            reset(2, 3.0, None, &[]),
            observed(3, 4.0, 2.0),
            observed(4, 6.0, 1.1),
        ],
        &[0.15, -0.2],
    );
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_mid_course_dose() {
    let plan = ode_model(ode_baseline()).unwrap();
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 2.5),
            iv_dose(1, 1.0, None, 40.0),
            observed(2, 1.5, 3.0),
            observed(3, 6.0, 1.1),
        ],
        &[0.15, -0.2],
    );
}

/// Two-compartment `generic_ode` (Central <-> Peripheral, elimination from Central) with a
/// parameter-valued baseline in *both* compartments, so a partial reset leaves a survivor whose
/// amount, and whose baseline sensitivity, must both carry through the checkpointed adjoint.
fn two_compartment_ode(prediction: &str) -> ExecutableModelPlan {
    compile_document(&two_compartment_document(prediction))
}

fn compile_document(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn two_compartment_document(prediction: &str) -> Value {
    let mut document = base_document();
    let scientific = &mut document["scientific_model"];
    let params = scientific["parameters"].as_array_mut().unwrap();
    params.retain(|p| p["id"] != "Ka");
    params.insert(
        3,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    individual.retain(|p| p["id"] != "Ka_i");
    for (id, rate) in [("K12_i", 0.3), ("K21_i", 0.2)] {
        individual.push(json!({"id": id, "unit": {"symbol": "1/h"},
                               "expression": {"op": "constant", "value": rate}}));
    }
    individual.push(json!({
        "id": "K10_i", "unit": {"symbol": "1/h"},
        "expression": {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                       "denominator": {"op": "individual", "id": "V_i"}}
    }));
    for (id, eta, scale) in [("A0C_i", "ETA_V", 1.0), ("A0P_i", "ETA_CL", 0.5)] {
        individual.push(json!({
            "id": id, "unit": {"symbol": "mg"},
            "expression": {"op": "multiply", "args": [
                {"op": "constant", "value": scale},
                {"op": "fixed", "id": "A0"},
                {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}
        }));
    }
    let group = &mut scientific["random_effects"][0];
    group["effects"].as_array_mut().unwrap().pop();
    group["covariance"].as_array_mut().unwrap().pop();
    for row in group["covariance"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    scientific["endpoints"][0]["prediction"] = json!({"compartment": {"id": prediction}});
    let state = |id: &str| json!({"op": "state", "id": id});
    let rate = |id: &str| json!({"op": "individual", "id": id});
    let times = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    scientific["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Peripheral"],
        "derivatives": [
            {"op": "add", "args": [
                {"op": "negate", "arg": {"op": "add", "args": [
                    times(rate("K12_i"), state("Central")),
                    times(rate("K10_i"), state("Central"))]}},
                times(rate("K21_i"), state("Peripheral"))]},
            {"op": "subtract", "left": times(rate("K12_i"), state("Central")),
             "right": times(rate("K21_i"), state("Peripheral"))}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"},
        "initial_state": {"Central": {"source": "individual", "id": "A0C_i"},
                          "Peripheral": {"source": "individual", "id": "A0P_i"}}
    }]);
    document
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_partial_reset() {
    // Reset Peripheral only, observe Central: Central's amount at the reset survives, so the
    // gradient reaches the first chunk's parameters through the second chunk's initial condition.
    let plan = two_compartment_ode("Central");
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 2.5),
            observed(1, 2.0, 2.2),
            reset(2, 3.0, None, &["Peripheral"]),
            observed(3, 4.0, 2.0),
            observed(4, 6.0, 1.4),
        ],
        &[0.15, -0.2],
    );
    // And the mirror image: reset Central, observe the surviving Peripheral.
    let plan = two_compartment_ode("Peripheral");
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 8.0),
            observed(1, 2.0, 9.0),
            reset(2, 3.0, None, &["Central"]),
            observed(3, 4.0, 8.5),
            observed(4, 6.0, 7.0),
        ],
        &[0.15, -0.2],
    );
}

#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_partial_reset_and_a_dose() {
    for prediction in ["Central", "Peripheral"] {
        let plan = two_compartment_ode(prediction);
        adjoint_matches_forward(
            &plan,
            &[
                observed(0, 0.5, 4.0),
                iv_dose(1, 1.0, None, 40.0),
                observed(2, 1.5, 6.0),
                reset(3, 3.0, None, &["Peripheral"]),
                observed(4, 3.5, 5.0),
                iv_dose(5, 4.0, None, 25.0),
                observed(6, 5.0, 6.5),
                observed(7, 8.0, 3.0),
            ],
            &[0.15, -0.2],
        );
    }
}

#[test]
fn checkpointed_adjoint_chains_consecutive_partial_and_full_resets() {
    let plan = two_compartment_ode("Central");
    let eta = [0.1, -0.15];
    // Two partial resets naming different compartments, then a full reset.
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 4.0),
            reset(1, 2.0, None, &["Peripheral"]),
            observed(2, 2.5, 3.5),
            iv_dose(3, 3.0, None, 30.0),
            reset(4, 4.0, None, &["Central"]),
            observed(5, 4.5, 2.0),
            observed(6, 5.5, 2.5),
            reset(7, 6.0, None, &[]),
            observed(8, 7.0, 3.0),
        ],
        &eta,
    );
    // The same partial reset repeated, with no observation in the middle chunk at all.
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 4.0),
            reset(1, 2.0, None, &["Peripheral"]),
            reset(2, 3.0, None, &["Peripheral"]),
            observed(3, 4.0, 3.0),
        ],
        &eta,
    );
}

#[test]
fn checkpointed_adjoint_handles_an_observation_at_the_partial_reset_time() {
    // The observation sits on the reset's own timestamp, so it shares the chunk's terminal column.
    let plan = two_compartment_ode("Central");
    adjoint_matches_forward(
        &plan,
        &[
            observed(0, 0.5, 4.0),
            record(1, 3.0, Some(0), EventKind::Observation { value: 3.0 }),
            reset(2, 3.0, Some(1), &["Peripheral"]),
            record(3, 3.0, Some(2), EventKind::Observation { value: 2.8 }),
            observed(4, 5.0, 2.0),
        ],
        &[0.15, -0.2],
    );
}

#[test]
fn checkpointed_adjoint_carries_an_infusion_across_a_partial_reset() {
    let plan = two_compartment_ode("Central");
    adjoint_matches_forward(
        &plan,
        &[
            record(
                0,
                0.0,
                None,
                EventKind::InfusionStart {
                    rate: 5.0,
                    administration: mantra_data::DoseAdministration::Iv,
                },
            ),
            observed(1, 1.0, 5.0),
            reset(2, 2.0, None, &["Peripheral"]),
            observed(3, 3.0, 6.0),
            record(
                4,
                4.0,
                None,
                EventKind::InfusionStop {
                    rate: 5.0,
                    administration: mantra_data::DoseAdministration::Iv,
                },
            ),
            observed(5, 6.0, 4.0),
        ],
        &[0.15, -0.2],
    );
}

#[test]
fn generic_ode_sensitivities_after_a_reset_match_the_closed_form() {
    let plan = ode_model(ode_baseline()).unwrap();
    let (eta_cl, eta_v, reset_at, t) = (0.15_f64, -0.2_f64, 3.0_f64, 4.0_f64);
    let population = compile_events(&[
        iv_dose(0, 0.0, None, 100.0),
        reset(1, reset_at, None, &[]),
        observe(2, t),
    ])
    .unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let sensitivity = simulate_subject_with_sensitivities(
        &plan,
        &population.subjects[0],
        &[eta_cl, eta_v],
        solver,
    )
    .unwrap()
    .remove(0);
    // After the reset the state is A0 exp(eta_V) again, so p = A0_i exp(-k (t - reset_at)).
    let k = CL / V * math::exp(eta_cl - eta_v);
    let kt = k * (t - reset_at);
    let prediction = A0 * math::exp(eta_v) * math::exp(-kt);
    assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-6 * prediction);
    let expected = [
        -kt * prediction,
        kt * prediction,
        prediction,
        -kt * prediction,
        prediction + kt * prediction,
    ];
    let actual: Vec<f64> = sensitivity
        .fixed_log_derivatives
        .iter()
        .chain(&sensitivity.eta_derivatives)
        .copied()
        .collect();
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-6, "{a} vs {e}");
    }
}

// ---------------------------------------------------------------------------------------------
// mammillary_linear against the independent matrix_exponential kernel
// ---------------------------------------------------------------------------------------------

fn mammillary_base() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../fixtures/mammillary_two_compartment.model.json"
    ))
    .unwrap()
}

fn expr_individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn ratio(numerator: &str, denominator: &str) -> Value {
    json!({"op": "divide", "numerator": expr_individual(numerator),
           "denominator": expr_individual(denominator)})
}

/// Two-compartment (Central <-> Peripheral) with `A0_i = A0 * exp(ETA_CL)` as a parameter-valued
/// baseline, expressed as (a) `mammillary_linear` and (b) `matrix_exponential`. `depot` selects a
/// first-order absorption depot (`Ka`), `absorption` a closed-form first-order absorption submodel.
fn two_compartment_pair(
    mammillary_initial: Value,
    matrix_initial: Value,
    absorption: Absorption,
) -> (ExecutableModelPlan, ExecutableModelPlan) {
    let mut document = mammillary_base();
    let scientific = &mut document["scientific_model"];
    let parameters = scientific["parameters"].as_array_mut().unwrap();
    parameters.insert(
        4,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    parameters.insert(
        5,
        json!({"id": "KA", "value": KA, "unit": {"symbol": "1/h"}, "domain": "positive",
               "role": "structural"}),
    );
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    individual.push(json!({"id": "A0_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "A0"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}));
    individual.push(json!({"id": "KA_i", "unit": {"symbol": "1/h"},
                           "expression": {"op": "fixed", "id": "KA"}}));
    individual.push(json!({"id": "ONE_i", "unit": {"symbol": "1"},
                           "expression": {"op": "constant", "value": 1.0}}));
    individual.push(json!({"id": "K10_i", "unit": {"symbol": "1/h"},
                           "expression": ratio("CL_i", "V_i")}));
    individual.push(json!({"id": "K12_i", "unit": {"symbol": "1/h"},
                           "expression": ratio("Q1_i", "V_i")}));
    individual.push(json!({"id": "K21_i", "unit": {"symbol": "1/h"},
                           "expression": ratio("Q1_i", "V2_i")}));

    let mut mammillary = document.clone();
    let component = &mut mammillary["scientific_model"]["components"][0];
    component["dosing"] = match absorption {
        Absorption::None => json!({"mode": "direct", "route": "iv_bolus"}),
        Absorption::Depot => json!({"mode": "depot", "depots": [
            {"rate_constant": "KA_i", "dosing": "bolus"}]}),
        Absorption::Closed => json!({"mode": "absorption", "model": {
            "model": "first_order", "amount": {"source": "event"},
            "rate": {"source": "individual", "id": "KA_i"},
            "lag": {"source": "literal", "value": 0.0},
            "bioavailability": {"source": "literal", "value": 1.0}}}),
    };
    component["initial_state"] = mammillary_initial;

    let mut matrix = document;
    let compartments = if absorption == Absorption::None {
        json!(["Central", "Peripheral"])
    } else {
        json!(["Depot", "Central", "Peripheral"])
    };
    let mut transfers = vec![
        json!({"from": "Central", "to": "Peripheral", "rate": "K12_i"}),
        json!({"from": "Peripheral", "to": "Central", "rate": "K21_i"}),
    ];
    if absorption != Absorption::None {
        transfers.push(json!({"from": "Depot", "to": "Central", "rate": "KA_i"}));
    }
    matrix["scientific_model"]["components"] = json!([{
        "kind": "matrix_exponential", "id": "PK", "compartments": compartments,
        "transfers": transfers,
        "eliminations": [{"compartment": "Central", "rate": "K10_i"}],
        "dose_compartment": if absorption == Absorption::None { "Central" } else { "Depot" },
        "initial_state": matrix_initial
    }]);
    matrix["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let build = |document: &Value| {
        load_model_package(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    (build(&mammillary), build(&matrix))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Absorption {
    None,
    Depot,
    Closed,
}

fn extravascular_dose(row: usize, time: f64, order: Option<i32>, amount: f64) -> EventRecord {
    record(
        row,
        time,
        order,
        EventKind::Dose {
            administration: mantra_data::DoseAdministration::Extravascular,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

/// Central concentration * V (mammillary) versus Central amount (matrix): values and every
/// derivative except the one w.r.t. `V` itself, which the concentration divides by.
fn assert_mammillary_matches_matrix(
    mammillary: &ExecutableModelPlan,
    matrix: &ExecutableModelPlan,
    records: &[EventRecord],
    eta: &[f64],
) {
    const CENTRAL_VOLUME: f64 = 10.0;
    let population = compile_events(records).unwrap();
    // `matrix_exponential` doses a designated compartment with an IV bolus; the same amount given
    // to its `Depot` is what an extravascular dose to the mammillary depot means.
    let matrix_records: Vec<EventRecord> = records
        .iter()
        .map(|record| match &record.event {
            EventKind::Dose { amount, .. } => iv_dose(
                record.source_row,
                record.time,
                record.order,
                amount.unwrap(),
            ),
            _ => record.clone(),
        })
        .collect();
    let matrix_population = compile_events(&matrix_records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let m = simulate_subject_with_sensitivities(mammillary, &population.subjects[0], eta, solver)
        .unwrap();
    let x =
        simulate_subject_with_sensitivities(matrix, &matrix_population.subjects[0], eta, solver)
            .unwrap();
    assert_eq!(m.len(), x.len());
    let mut nonzero = false;
    for (a, b) in m.iter().zip(&x) {
        let scaled = a.prediction.prediction * CENTRAL_VOLUME;
        assert!(
            (scaled - b.prediction.prediction).abs() < 1e-9 * (1.0 + scaled.abs()),
            "value {scaled} vs {}",
            b.prediction.prediction
        );
        nonzero |= scaled.abs() > 1e-6;
        for (k, (u, v)) in a
            .fixed_log_derivatives
            .iter()
            .zip(&b.fixed_log_derivatives)
            .enumerate()
        {
            if k == 1 {
                continue; // d/dlogV: concentration divides by V
            }
            assert!(
                (u * CENTRAL_VOLUME - v).abs() < 1e-8 * (1.0 + v.abs()),
                "fixed[{k}] {} vs {v}",
                u * CENTRAL_VOLUME
            );
        }
        for (u, v) in a.eta_derivatives.iter().zip(&b.eta_derivatives) {
            assert!(
                (u * CENTRAL_VOLUME - v).abs() < 1e-8 * (1.0 + v.abs()),
                "eta {} vs {v}",
                u * CENTRAL_VOLUME
            );
        }
    }
    assert!(nonzero, "the scenario must produce a visible signal");
}

#[test]
fn mammillary_direct_baselines_and_resets_match_matrix_exponential() {
    let (mammillary, matrix) = two_compartment_pair(
        json!({"central": {"source": "individual", "id": "A0_i"},
               "peripheral_1": {"source": "literal", "value": 15.0}}),
        json!({"Central": {"source": "individual", "id": "A0_i"},
               "Peripheral": {"source": "literal", "value": 15.0}}),
        Absorption::None,
    );
    let records = vec![
        observe(0, 1.0),
        iv_dose(1, 2.0, None, 50.0),
        observe(2, 3.0),
        reset(3, 4.0, None, &["peripheral_1"]),
        observe(4, 4.5),
        reset(5, 6.0, None, &[]),
        observe(6, 7.0),
    ];
    // The two kernels name compartments differently, so the matrix run uses its own reset names.
    let mut matrix_records = records.clone();
    matrix_records[3] = reset(3, 4.0, None, &["Peripheral"]);
    let eta = [0.1];
    let population = compile_events(&records).unwrap();
    let matrix_population = compile_events(&matrix_records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let m = simulate_subject_with_sensitivities(&mammillary, &population.subjects[0], &eta, solver)
        .unwrap();
    let x =
        simulate_subject_with_sensitivities(&matrix, &matrix_population.subjects[0], &eta, solver)
            .unwrap();
    assert!(m.iter().any(|p| p.prediction.prediction > 0.0));
    for (a, b) in m.iter().zip(&x) {
        let scaled = a.prediction.prediction * 10.0;
        assert!(
            (scaled - b.prediction.prediction).abs() < 1e-9 * (1.0 + scaled.abs()),
            "value {scaled} vs {}",
            b.prediction.prediction
        );
        for (k, (u, v)) in a
            .fixed_log_derivatives
            .iter()
            .zip(&b.fixed_log_derivatives)
            .enumerate()
        {
            if k != 1 {
                assert!((u * 10.0 - v).abs() < 1e-8 * (1.0 + v.abs()), "fixed[{k}]");
            }
        }
        for (u, v) in a.eta_derivatives.iter().zip(&b.eta_derivatives) {
            assert!((u * 10.0 - v).abs() < 1e-8 * (1.0 + v.abs()), "eta");
        }
    }
}

#[test]
fn mammillary_depot_baseline_matches_matrix_exponential() {
    let (mammillary, matrix) = two_compartment_pair(
        json!({"depot_1": {"source": "literal", "value": 40.0},
               "central": {"source": "individual", "id": "A0_i"}}),
        json!({"Depot": {"source": "literal", "value": 40.0},
               "Central": {"source": "individual", "id": "A0_i"}}),
        Absorption::Depot,
    );
    let records = vec![
        observe(0, 1.0),
        extravascular_dose(1, 2.0, None, 60.0),
        observe(3, 3.0),
        observe(4, 6.0),
    ];
    assert_mammillary_matches_matrix(&mammillary, &matrix, &records, &[0.1]);
}

#[test]
fn mammillary_absorption_model_baseline_and_reset_match_matrix_exponential() {
    // Closed-form first-order absorption owns depot routing; only central/peripheral are
    // addressable. The persistent baseline must coexist with the dose-history convolution, and a
    // reset of every compartment must drop the history of doses before it.
    let (mammillary, matrix) = two_compartment_pair(
        json!({"central": {"source": "individual", "id": "A0_i"},
               "peripheral_1": {"source": "literal", "value": 15.0}}),
        json!({"Central": {"source": "individual", "id": "A0_i"},
               "Peripheral": {"source": "literal", "value": 15.0}}),
        Absorption::Closed,
    );
    let records = vec![
        observe(0, 1.0),
        extravascular_dose(1, 2.0, None, 60.0),
        observe(2, 3.0),
        observe(3, 5.0),
        reset(4, 5.5, None, &[]),
        observe(5, 6.0),
        observe(6, 9.0),
    ];
    assert_mammillary_matches_matrix(&mammillary, &matrix, &records, &[0.1]);
}

// ---------------------------------------------------------------------------------------------
// Michaelis-Menten (Lambert-W closed form) against the diffsol generic_ode, and zero-order
// elimination against its hand-derived solution
// ---------------------------------------------------------------------------------------------

fn nonlinear_document(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("../../fixtures/{path}")).unwrap()).unwrap()
}

fn with_a0(document: &mut Value, eta: &str) {
    let scientific = &mut document["scientific_model"];
    scientific["parameters"].as_array_mut().unwrap().insert(
        0,
        json!({"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive",
               "role": "structural"}),
    );
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
        "id": "A0_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "A0"},
            {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}}));
}

/// Like `with_a0`, but the individual baseline is `A0 * eta`: exactly 0 at `eta = 0` while its
/// derivative with respect to `eta` (`A0`) is not.
fn with_a0_times_eta(document: &mut Value, eta: &str) {
    with_a0(document, eta);
    let individual = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    individual["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "A0"}, {"op": "random_effect", "id": eta}]});
}

fn build(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

#[test]
fn michaelis_menten_baseline_and_reset_match_the_diffsol_generic_ode() {
    michaelis_menten_baseline_matches_the_diffsol_generic_ode(false);
}

/// A parameter-valued baseline that is exactly 0 (`A0 * eta` at `eta = 0`) still has a nonzero
/// sensitivity `dA/deta`; the kernel must carry it rather than short-circuit the zero amount.
#[test]
fn michaelis_menten_zero_valued_parameter_baseline_carries_its_sensitivity() {
    michaelis_menten_baseline_matches_the_diffsol_generic_ode(true);
}

fn michaelis_menten_baseline_matches_the_diffsol_generic_ode(zero_valued: bool) {
    let mut document = nonlinear_document("one_compartment_michaelis_menten_multi_dose.model.json");
    if zero_valued {
        with_a0_times_eta(&mut document, "ETA_VMAX");
    } else {
        with_a0(&mut document, "ETA_VMAX");
    }
    let mut kernel = document.clone();
    kernel["scientific_model"]["components"][0]["initial_state"] =
        json!({"central": {"source": "individual", "id": "A0_i"}});
    let mut ode = document;
    ode["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "divide",
            "numerator": {"op": "multiply", "args": [expr_individual("Vmax_i"),
                {"op": "state", "id": "Central"}]},
            "denominator": {"op": "add", "args": [expr_individual("Km_i"),
                {"op": "state", "id": "Central"}]}}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"},
        "initial_state": {"Central": {"source": "individual", "id": "A0_i"}}
    }]);
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let (kernel, ode) = (build(&kernel), build(&ode));
    let volume = kernel
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;
    let ids: Vec<&str> = kernel
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    let v_index = ids.iter().position(|id| *id == "V").unwrap();
    let records = vec![
        observe(0, 1.0),
        iv_dose(1, 2.0, None, 30.0),
        observe(2, 3.0),
        reset(3, 5.0, None, &[]),
        observe(4, 6.0),
        observe(5, 9.0),
    ];
    let population = compile_events(&records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let eta = [if zero_valued { 0.0 } else { 0.2 }];
    let k = simulate_subject_with_sensitivities(&kernel, &population.subjects[0], &eta, solver)
        .unwrap();
    let o =
        simulate_subject_with_sensitivities(&ode, &population.subjects[0], &eta, solver).unwrap();
    for (a, b) in k.iter().zip(&o) {
        let scaled = a.prediction.prediction * volume;
        assert!(
            (scaled - b.prediction.prediction).abs() < 1e-6 * (1.0 + scaled.abs()),
            "value {scaled} vs {}",
            b.prediction.prediction
        );
        for (i, (u, v)) in a
            .fixed_log_derivatives
            .iter()
            .zip(&b.fixed_log_derivatives)
            .enumerate()
        {
            if i != v_index {
                assert!(
                    (u * volume - v).abs() < 1e-5 * (1.0 + v.abs()),
                    "fixed[{i}] {} vs {v}",
                    u * volume
                );
            }
        }
        for (u, v) in a.eta_derivatives.iter().zip(&b.eta_derivatives) {
            assert!(
                (u * volume - v).abs() < 1e-5 * (1.0 + v.abs()),
                "eta {} vs {v}",
                u * volume
            );
        }
    }
    if zero_valued {
        // Before any dose the amount is 0, but its eta-derivative is dA/dA0 * A0 != 0.
        assert_eq!(k[0].prediction.prediction, 0.0);
        assert!(
            k[0].eta_derivatives[0].abs() > 1e-3,
            "{:?}",
            k[0].eta_derivatives
        );
    } else {
        assert!(k[0].prediction.prediction > 0.0);
    }
}

#[test]
fn zero_order_baseline_follows_the_clamped_linear_decay_with_exact_derivatives() {
    let mut document =
        nonlinear_document("one_compartment_zero_order_elimination_multi_dose.model.json");
    with_a0(&mut document, "ETA_K0");
    document["scientific_model"]["components"][0]["initial_state"] =
        json!({"central": {"source": "individual", "id": "A0_i"}});
    let plan = build(&document);
    let value = |id: &str| {
        plan.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let (k0, v) = (value("K0"), value("V"));
    let eta_k0 = 0.2_f64;
    let ids: Vec<&str> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    let ia = ids.iter().position(|id| *id == "A0").unwrap();
    let ik = ids.iter().position(|id| *id == "K0").unwrap();
    let k0_i = k0 * math::exp(eta_k0);
    let a0_i = A0 * math::exp(eta_k0);
    // Pick t before depletion (A0_i - K0_i t > 0) and t after it (clamped at exactly zero).
    let t_alive = 0.5 * a0_i / k0_i;
    let t_dead = 2.0 * a0_i / k0_i;
    let population = compile_events(&[observe(0, t_alive), observe(1, t_dead)]).unwrap();
    let out = simulate_subject_with_sensitivities(
        &plan,
        &population.subjects[0],
        &[eta_k0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    // Alive: p = (A0_i - K0_i t) / V with A0_i = A0 e^eta, K0_i = K0 e^eta.
    let alive = (a0_i - k0_i * t_alive) / v;
    assert!((out[0].prediction.prediction - alive).abs() < 1e-12);
    assert!((out[0].fixed_log_derivatives[ia] - a0_i / v).abs() < 1e-12);
    assert!((out[0].fixed_log_derivatives[ik] + k0_i * t_alive / v).abs() < 1e-12);
    assert!(
        (out[0].eta_derivatives[0] - alive * 1.0).abs() < 1e-12,
        "d/deta of a common e^eta factor"
    );
    // Dead: exactly zero, with exactly-zero derivatives (the clamp is exact, not smoothed).
    assert_eq!(out[1].prediction.prediction, 0.0);
    assert!(out[1].fixed_log_derivatives.iter().all(|d| *d == 0.0));
    assert_eq!(out[1].eta_derivatives[0], 0.0);
    // A reset revives the compartment at its baseline.
    let revived = predictions(
        &plan,
        &[
            record(0, t_dead, Some(0), EventKind::Observation { value: 0.0 }),
            reset(1, t_dead, Some(1), &[]),
            observe(2, t_dead + 0.25 * a0_i / k0_i),
        ],
        &[eta_k0],
    );
    assert_eq!(revived[0], 0.0);
    assert!((revived[1] - (a0_i - k0_i * 0.25 * a0_i / k0_i) / v).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------------------
// transit_absorption_linear
// ---------------------------------------------------------------------------------------------

fn transit_pair() -> (ExecutableModelPlan, ExecutableModelPlan) {
    let mut document = nonlinear_document("two_compartment_transit_savic.model.json");
    with_a0(&mut document, "ETA_CL");
    let initial = json!({"central": {"source": "individual", "id": "A0_i"},
                         "peripheral_1": {"source": "literal", "value": 15.0}});
    let mut transit = document.clone();
    transit["scientific_model"]["components"][0]["initial_state"] = initial.clone();
    let mut mammillary = document;
    mammillary["scientific_model"]["components"] = json!([{
        "kind": "mammillary_linear", "id": "PK",
        "dosing": {"mode": "direct", "route": "iv_bolus"},
        "central_clearance": "CL_i", "central_volume": "V_i",
        "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}],
        "initial_state": initial
    }]);
    (build(&transit), build(&mammillary))
}

#[test]
fn transit_baseline_alone_matches_the_direct_mammillary_disposition_with_sensitivities() {
    let (transit, mammillary) = transit_pair();
    let records = [observe(0, 0.5), observe(1, 2.0), observe(2, 7.0)];
    let population = compile_events(&records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let eta = [0.1, -0.05, 0.2, 0.15];
    let t = simulate_subject_with_sensitivities(&transit, &population.subjects[0], &eta, solver)
        .unwrap();
    let m = simulate_subject_with_sensitivities(
        &mammillary,
        &population.subjects[0],
        &eta[..4],
        solver,
    );
    // The mammillary model has the same four etas (KTR/NN etas are simply unused there).
    let m = m.unwrap();
    assert!(t[0].prediction.prediction > 0.0);
    for (a, b) in t.iter().zip(&m) {
        assert!(
            (a.prediction.prediction - b.prediction.prediction).abs()
                < 1e-9 * (1.0 + b.prediction.prediction.abs())
        );
        for (u, v) in a.fixed_log_derivatives.iter().zip(&b.fixed_log_derivatives) {
            assert!((u - v).abs() < 1e-8 * (1.0 + v.abs()), "fixed {u} vs {v}");
        }
        for (u, v) in a.eta_derivatives.iter().zip(&b.eta_derivatives) {
            assert!((u - v).abs() < 1e-8 * (1.0 + v.abs()), "eta {u} vs {v}");
        }
    }
}

#[test]
fn transit_baseline_superposes_linearly_with_doses_and_a_full_reset_discards_the_history() {
    let (transit, _) = transit_pair();
    let eta = [0.1, -0.05, 0.2, 0.15];
    let dose_only = {
        // No baseline: same model without `initial_state`.
        let mut document = nonlinear_document("two_compartment_transit_savic.model.json");
        with_a0(&mut document, "ETA_CL");
        build(&document)
    };
    let times = [1.0, 3.0, 8.0];
    let observations: Vec<EventRecord> = times
        .iter()
        .enumerate()
        .map(|(i, t)| observe(i + 1, *t))
        .collect();
    let mut with_dose = vec![extravascular_dose(0, 0.0, None, 100.0)];
    with_dose.extend(observations.clone());
    let combined = predictions(&transit, &with_dose, &eta);
    let dose = predictions(&dose_only, &with_dose, &eta);
    let baseline = predictions(&transit, &observations, &eta);
    for i in 0..times.len() {
        assert!(
            (combined[i] - (dose[i] + baseline[i])).abs() < 1e-9 * (1.0 + combined[i].abs()),
            "linearity at {}: {} vs {}",
            times[i],
            combined[i],
            dose[i] + baseline[i]
        );
    }
    // A full reset at t=4 discards the earlier dose (transit stages included) and restarts the
    // baseline decay from the reset time: afterwards the trajectory is the baseline alone, shifted.
    let reset_records = vec![
        extravascular_dose(0, 0.0, None, 100.0),
        reset(1, 4.0, None, &[]),
        observe(2, 5.0),
        observe(3, 9.0),
    ];
    let after = predictions(&transit, &reset_records, &eta);
    let shifted = predictions(&transit, &[observe(0, 1.0), observe(1, 5.0)], &eta);
    assert!((after[0] - shifted[0]).abs() < 1e-9 * (1.0 + shifted[0].abs()));
    assert!((after[1] - shifted[1]).abs() < 1e-9 * (1.0 + shifted[1].abs()));
    // A partial reset is an explicit rejection, never a silent approximation.
    let partial = compile_events(&[reset(0, 1.0, None, &["central"]), observe(1, 2.0)]).unwrap();
    let error = simulate_subject(
        &transit,
        &partial.subjects[0],
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("every compartment"));
}

// ---------------------------------------------------------------------------------------------
// Every derivative style agrees on every analytical kernel
// ---------------------------------------------------------------------------------------------

/// The first-order gradient, the joint second-order gradient, and the joint higher-order jet's
/// first derivatives are three independently seeded paths (`initial_state::first_order`,
/// `joint_second_order`, `joint_higher_order`); a parameter-valued baseline must produce the same
/// gradient through all three, under both the dense and the Hessian grading policies.
fn assert_derivative_styles_agree(
    plan: &ExecutableModelPlan,
    records: &[EventRecord],
    eta: &[f64],
) {
    assert_derivative_styles_agree_within(plan, records, eta, 1e-8);
}

fn assert_derivative_styles_agree_within(
    plan: &ExecutableModelPlan,
    records: &[EventRecord],
    eta: &[f64],
    relative: f64,
) {
    let population = compile_events(records).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let p = plan.fixed_parameter_ids.len();
    let first =
        simulate_subject_with_sensitivities(plan, &population.subjects[0], eta, solver).unwrap();
    let joint = simulate_subject_with_joint_second_order_sensitivities(
        plan,
        &population.subjects[0],
        eta,
        solver,
    )
    .unwrap();
    for policy in [GradingPolicy::Dense, GradingPolicy::Hessian] {
        let higher = simulate_subject_with_joint_higher_order_sensitivities(
            plan,
            &population.subjects[0],
            eta,
            policy,
            solver,
        )
        .unwrap();
        for ((f, j), h) in first.iter().zip(&joint).zip(&higher) {
            let reference: Vec<f64> = f
                .fixed_log_derivatives
                .iter()
                .chain(&f.eta_derivatives)
                .copied()
                .collect();
            assert_eq!(reference.len(), p + eta.len());
            for (i, expected) in reference.iter().enumerate() {
                let tolerance = relative * (1.0 + expected.abs());
                assert!(
                    (j.gradient[i] - expected).abs() < tolerance,
                    "joint second order [{i}]"
                );
                assert!(
                    (h.dual.d1[i] - expected).abs() < tolerance,
                    "higher order {policy:?} [{i}]"
                );
            }
        }
    }
    assert!(first
        .iter()
        .any(|f| f.fixed_log_derivatives.iter().any(|d| d.abs() > 1e-9)));

    // Gradient grading (the adjoint-gradient path): its contract is `max_order <= 3` with at most
    // one theta-typed index per third-order slot, so it is reached through the third-order entry
    // point. Value, gradient and Hessian must match the dense jet exactly, and every third-order
    // slot it does retain must equal the dense slot.
    let dense = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        &population.subjects[0],
        eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let graded = simulate_subject_with_joint_third_order_sensitivities(
        plan,
        &population.subjects[0],
        eta,
        GradingPolicy::Gradient,
        solver,
    )
    .unwrap();
    let width = p + eta.len();
    let mut retained = 0;
    for (d, g) in dense.iter().zip(&graded) {
        assert!((d.dual.value - g.dual.value).abs() <= relative * (1.0 + d.dual.value.abs()));
        for i in 0..width {
            let tol = relative * (1.0 + d.dual.d1[i].abs());
            assert!(
                (d.dual.d1[i] - g.dual.d1[i]).abs() < tol,
                "gradient d1[{i}]"
            );
            for j in 0..width {
                let tol = relative * (1.0 + d.dual.d2[i][j].abs());
                assert!(
                    (d.dual.d2[i][j] - g.dual.d2[i][j]).abs() < tol,
                    "gradient d2[{i}][{j}]"
                );
                for k in 0..width {
                    let theta_typed = [i, j, k].iter().filter(|&&index| index < p).count();
                    if theta_typed > 1 {
                        continue;
                    }
                    retained += 1;
                    let expected = d.dual.d3[[i, j, k]];
                    let tol = relative * (1.0 + expected.abs());
                    assert!(
                        (expected - g.dual.d3[[i, j, k]]).abs() < tol,
                        "gradient d3[{i}][{j}][{k}]"
                    );
                }
            }
        }
    }
    assert!(retained > 0);
}

#[test]
fn derivative_styles_agree_for_a_parameter_baseline_on_every_kernel() {
    let records = [
        observe(0, 0.7),
        iv_dose(1, 1.0, None, 25.0),
        observe(2, 2.0),
        reset(3, 3.0, None, &[]),
        observe(4, 4.0),
    ];
    // one_compartment_linear
    assert_derivative_styles_agree(
        &model(central_baseline(), false).unwrap(),
        &records,
        &[0.1, -0.1],
    );
    // mammillary_linear (direct)
    let (mammillary, _) = two_compartment_pair(
        json!({"central": {"source": "individual", "id": "A0_i"}}),
        json!({"Central": {"source": "individual", "id": "A0_i"}}),
        Absorption::None,
    );
    assert_derivative_styles_agree(&mammillary, &records, &[0.1]);
    // one_compartment_michaelis_menten
    let mut mm = nonlinear_document("one_compartment_michaelis_menten_multi_dose.model.json");
    with_a0(&mut mm, "ETA_VMAX");
    mm["scientific_model"]["components"][0]["initial_state"] =
        json!({"central": {"source": "individual", "id": "A0_i"}});
    assert_derivative_styles_agree(&build(&mm), &records, &[0.2]);
    // The same kernel with a baseline that is exactly 0 but parameter-dependent (`A0 * eta`, eta = 0).
    let mut mm_zero = nonlinear_document("one_compartment_michaelis_menten_multi_dose.model.json");
    with_a0_times_eta(&mut mm_zero, "ETA_VMAX");
    mm_zero["scientific_model"]["components"][0]["initial_state"] =
        json!({"central": {"source": "individual", "id": "A0_i"}});
    assert_derivative_styles_agree(&build(&mm_zero), &records, &[0.0]);
    // one_compartment_zero_order_elimination
    let mut zo = nonlinear_document("one_compartment_zero_order_elimination_multi_dose.model.json");
    with_a0(&mut zo, "ETA_K0");
    zo["scientific_model"]["components"][0]["initial_state"] =
        json!({"central": {"source": "individual", "id": "A0_i"}});
    assert_derivative_styles_agree(&build(&zo), &records[..3], &[0.1]);
    // transit_absorption_linear (full reset only)
    let (transit, _) = transit_pair();
    let transit_records = [
        observe(0, 0.5),
        extravascular_dose(1, 1.0, None, 40.0),
        observe(2, 2.0),
        reset(3, 3.0, None, &[]),
        observe(4, 4.0),
    ];
    assert_derivative_styles_agree(&transit, &transit_records, &[0.1, -0.05, 0.2, 0.15]);
    // The two kernels whose seeders actually honor the grading policy: diffsol-backed
    // `generic_ode` and the matrix-exponential kernel (ODE solves agree to solver tolerance).
    let (matrix, two_compartment_ode) = matrix_and_ode_pair();
    assert_derivative_styles_agree_within(&matrix, &records, &[0.1, -0.15], 1e-6);
    assert_derivative_styles_agree_within(&two_compartment_ode, &records, &[0.1, -0.15], 1e-6);
    assert_derivative_styles_agree_within(
        &ode_model(ode_baseline()).unwrap(),
        &records,
        &[0.1, -0.15],
        1e-6,
    );
}

/// Issue #46: two endpoints on one system, `Central` (additive `SIGMA_ADD`) and `Peripheral`
/// (proportional `SIGMA_PROP`), across a partial reset. The adjoint carries one output row per
/// endpoint plus the identity rows that read the surviving state at the reset, so the terminal
/// seed must land on the rows *after* the endpoint rows; a survivor read from row 1 would take the
/// wrong compartment's value. Records of both endpoints share every sampling time.
#[test]
fn checkpointed_adjoint_matches_forward_gradient_across_a_partial_reset_on_two_endpoints() {
    let mut document = two_compartment_document("Central");
    document["scientific_model"]["endpoints"] = json!([
        {"id": "CENTRAL", "component": "PK",
         "prediction": {"compartment": {"id": "Central"}},
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}},
        {"id": "PERIPHERAL", "component": "PK",
         "prediction": {"compartment": {"id": "Peripheral"}},
         "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
    ]);
    // The fixture's additive sigma (0.05) against amounts of tens of mg would put the adjoint's
    // seeds near 1e4, past what its quadrature tolerance resolves; scale it to the data.
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "SIGMA_ADD" {
            parameter["value"] = json!(5.0);
        }
    }
    let plan = compile_document(&document);
    let on = |endpoint: &str, row: usize, time: f64, value: f64| {
        let mut record = observed(row, time, value);
        record.endpoint = Some(mantra_types::SemanticId(endpoint.into()));
        record
    };
    for reset_compartment in ["Peripheral", "Central"] {
        adjoint_matches_forward(
            &plan,
            &[
                on("CENTRAL", 0, 0.5, 2.5),
                on("PERIPHERAL", 1, 0.5, 8.0),
                on("CENTRAL", 2, 2.0, 2.2),
                on("PERIPHERAL", 3, 2.0, 9.0),
                reset(4, 3.0, None, &[reset_compartment]),
                on("CENTRAL", 5, 4.0, 2.0),
                on("PERIPHERAL", 6, 4.0, 8.5),
                on("CENTRAL", 7, 6.0, 1.4),
                on("PERIPHERAL", 8, 6.0, 7.0),
            ],
            &[0.15, -0.2],
        );
    }
}
