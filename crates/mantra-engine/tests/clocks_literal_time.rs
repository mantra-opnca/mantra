//! Issue #303, Stage 1: the literal event time, `{"op": "time", "unit": ...}`.
//!
//! Expected values are closed forms derived by hand here, never through a MANTRA kernel. Each test
//! fails under a plausible wrong clock: a time re-origined at each dose or solver segment, a time
//! frozen at the segment start (a stepper that ignores it), a dose value read at the wrong time,
//! a likelihood that never sees the record's time, or a solver that steps across a switch.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    custom_likelihood::evaluate_custom_nll, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, ResidualError,
};
use mantra_types::math;
use serde_json::{json, Value};

const SINE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/sine_elimination.model.json");
const SINE_EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/sine_elimination.events.json");
const DELAYED_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/delayed_input.model.json");
const DELAYED_EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/delayed_input.events.json");
const ONE_VALUE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.model.json");
const ONE_VALUE_EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.events.json");

fn compile(bytes: &[u8]) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(bytes)?.package.compile()
}

fn compile_value(value: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    compile(&serde_json::to_vec(value).unwrap())
}

fn subject(bytes: &[u8]) -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_slice(bytes).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn policy(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    }
}

// The sine fixture: dA/dt = -k (1 + a sin(w t)) A, k = K exp(eta), doses of 100 at 0 and 12.
const K: f64 = 0.2;
const AMP: f64 = 0.5;
const W: f64 = std::f64::consts::PI / 12.0;
const DOSES: [f64; 2] = [0.0, 12.0];

/// `int_0^t (1 + a sin(w s)) ds`, the clock of the sine system.
fn sine_integral(t: f64, w: f64) -> f64 {
    t + AMP / w * (1.0 - math::cos(w * t))
}

/// `d sine_integral / d w`.
fn sine_integral_dw(t: f64, w: f64) -> f64 {
    -AMP / (w * w) * (1.0 - math::cos(w * t)) + AMP / w * t * math::sin(w * t)
}

/// The amount from each dose given before `t`, and `u = k J` for it: `A_d = 100 exp(-u)`.
fn sine_terms(t: f64, eta: f64) -> Vec<(f64, f64, f64)> {
    let k = K * math::exp(eta);
    DOSES
        .iter()
        .filter(|&&dose| dose <= t)
        .map(|&dose| {
            let j = sine_integral(t, W) - sine_integral(dose, W);
            let u = k * j;
            let dj_dw = sine_integral_dw(t, W) - sine_integral_dw(dose, W);
            (100.0 * math::exp(-u), u, -k * dj_dw * W)
        })
        .collect()
}

/// The amount, and its derivatives of orders 1-4 in `eta` (`exp(-u)` with `du/deta = u`: the
/// alternating Touchard polynomials), and in `log W`.
fn sine_oracle(t: f64, eta: f64) -> ([f64; 5], f64) {
    let mut out = [0.0; 5];
    let mut dlogw = 0.0;
    for (amount, u, du_dlogw_scaled) in sine_terms(t, eta) {
        let polys = [
            1.0,
            -u,
            u * u - u,
            -u.powi(3) + 3.0 * u * u - u,
            u.powi(4) - 6.0 * u.powi(3) + 7.0 * u * u - u,
        ];
        for (slot, poly) in out.iter_mut().zip(polys) {
            *slot += amount * poly;
        }
        dlogw += amount * du_dlogw_scaled;
    }
    (out, dlogw)
}

/// The amount if the clock were re-origined at each dose (`sin(w (t - t_dose))`): the wrong
/// clock some tools use, which a literal event time must not be.
fn re_origined(t: f64, eta: f64) -> f64 {
    let k = K * math::exp(eta);
    DOSES
        .iter()
        .filter(|&&dose| dose <= t)
        .map(|&dose| 100.0 * math::exp(-k * sine_integral(t - dose, W)))
        .sum()
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

#[test]
fn the_event_time_is_absolute_in_the_dynamics_under_every_stepper() {
    let plan = compile(SINE_MODEL).unwrap();
    let subject = subject(SINE_EVENTS);
    let eta = 0.3;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let predictions = simulate_subject(&plan, &subject, &[eta], policy(method)).unwrap();
        let mut separated = false;
        for prediction in &predictions {
            let (exact, _) = sine_oracle(prediction.time, eta);
            assert!(
                relative(prediction.prediction, exact[0]) < 2e-6,
                "{method:?} t={}: {} against {}",
                prediction.time,
                prediction.prediction,
                exact[0]
            );
            // After the second dose, the re-origined clock is a different system.
            if prediction.time > 12.0 {
                separated |= relative(re_origined(prediction.time, eta), exact[0]) > 1e-2;
            }
        }
        assert!(separated, "the control must differ from the literal clock");
    }
}

#[test]
fn first_order_sensitivities_carry_the_time_dependence_under_every_stepper() {
    let plan = compile(SINE_MODEL).unwrap();
    let subject = subject(SINE_EVENTS);
    let eta = 0.3;
    let w_index = plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "W")
        .unwrap();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &[eta], policy(method)).unwrap();
        for row in rows {
            let (exact, dlogw) = sine_oracle(row.prediction.time, eta);
            assert!(
                (row.eta_derivatives[0] - exact[1]).abs() < 2e-5 * exact[0].abs().max(1.0),
                "{method:?} d/deta at t={}: {} against {}",
                row.prediction.time,
                row.eta_derivatives[0],
                exact[1]
            );
            assert!(
                (row.fixed_log_derivatives[w_index] - dlogw).abs() < 2e-5 * exact[0].abs(),
                "{method:?} d/dlogW at t={}: {} against {}",
                row.prediction.time,
                row.fixed_log_derivatives[w_index],
                dlogw
            );
        }
    }
}

#[test]
fn second_and_higher_order_derivatives_match_the_closed_form() {
    let plan = compile(SINE_MODEL).unwrap();
    let subject = subject(SINE_EVENTS);
    let eta = -0.2;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let second = simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &[eta],
            policy(method),
        )
        .unwrap();
        for row in second {
            let (exact, _) = sine_oracle(row.prediction.time, eta);
            assert!(
                (row.eta_hessian[0][0] - exact[2]).abs() < 5e-5 * exact[0].abs(),
                "{method:?} d2/deta2 at t={}: {} against {}",
                row.prediction.time,
                row.eta_hessian[0][0],
                exact[2]
            );
        }
    }
    let eta_index = plan.fixed_parameter_ids.len();
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &[eta],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in higher {
        let (exact, _) = sine_oracle(row.prediction.time, eta);
        let e = eta_index;
        let d3 = row.dual.d3[[e, e, e]];
        let d4 = row.dual.d4[[e, e, e, e]];
        assert!(
            (d3 - exact[3]).abs() < 1e-4 * exact[0].abs(),
            "d3 at t={}: {d3} against {}",
            row.prediction.time,
            exact[3]
        );
        assert!(
            (d4 - exact[4]).abs() < 2e-4 * exact[0].abs(),
            "d4 at t={}: {d4} against {}",
            row.prediction.time,
            exact[4]
        );
    }
}

// The delayed fixture: dA/dt = H(t - 6) R exp(c t) - k A, a dose of 10 at 0.
fn delayed_oracle(t: f64, eta: f64) -> f64 {
    let (k, r, c, t0) = (0.3 * math::exp(eta), 5.0, 0.05, 6.0);
    let mut amount = 10.0 * math::exp(-k * t);
    if t > t0 {
        amount += r / (k + c) * (math::exp(c * t) - math::exp(c * t0 - k * (t - t0)));
    }
    amount
}

#[test]
fn a_switch_in_time_is_stopped_at_and_differentiated_across() {
    let plan = compile(DELAYED_MODEL).unwrap();
    let subject = subject(DELAYED_EVENTS);
    let eta = 0.1;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &[eta], policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let exact = delayed_oracle(t, eta);
            let h = 1e-5;
            let slope = (delayed_oracle(t, eta + h) - delayed_oracle(t, eta - h)) / (2.0 * h);
            assert!(
                relative(row.prediction.prediction, exact) < 2e-6,
                "{method:?} t={t}: {} against {exact}",
                row.prediction.prediction
            );
            assert!(
                (row.eta_derivatives[0] - slope).abs() < 2e-5 * exact.abs(),
                "{method:?} d/deta at t={t}: {} against {slope}",
                row.eta_derivatives[0]
            );
        }
    }
}

#[test]
fn one_time_is_read_by_the_dynamics_an_output_a_dose_value_and_a_likelihood() {
    let subject = subject(ONE_VALUE_EVENTS);
    // On the matrix exponential (the dynamics read no time) and on the integrator.
    for backend in ["auto", "integrator"] {
        let plan = compile(ONE_VALUE_MODEL).unwrap();
        let policy = GenericOdeSolverPolicy {
            backend: serde_json::from_value(json!(backend)).unwrap(),
            ..GenericOdeSolverPolicy::default()
        };
        let predictions = simulate_subject(&plan, &subject, &[0.0], policy).unwrap();
        let gap = plan
            .endpoints
            .iter()
            .position(|endpoint| endpoint.id.0 == "GAP")
            .unwrap();
        let k: f64 = 0.2;
        for prediction in &predictions {
            let t = prediction.time;
            if prediction.endpoint == gap {
                // `time - T` with `dT/dt = 1` from `T(0) = 0`: zero, whatever the dose or segment.
                assert!(prediction.prediction.abs() < 1e-10, "{backend} gap at {t}");
                continue;
            }
            // Doses of `DRATE * time` at 2 and 12: 20 and 120.
            let mut amount = 0.0;
            for (dose_time, dose) in [(2.0, 20.0), (12.0, 120.0)] {
                if dose_time <= t {
                    amount += dose * math::exp(-k * (t - dose_time));
                }
            }
            assert!(
                relative(prediction.prediction, amount.max(1e-300)) < 1e-6 || amount == 0.0,
                "{backend} amount at {t}: {} against {amount}",
                prediction.prediction
            );
            // The likelihood reads the record's own time: 0.5 ((y - SLOPE t) / SIG)^2 + ln SIG.
            let ResidualError::Custom(custom) = plan.endpoint_residual(prediction.endpoint) else {
                panic!("DV is a custom likelihood");
            };
            let y = prediction.observation.unwrap();
            let expected = 0.5 * ((y - 2.0 * t) / 1.5).powi(2) + math::ln(1.5);
            let nll = evaluate_custom_nll(prediction, custom).unwrap();
            assert!((nll - expected).abs() < 1e-12, "{backend} nll at {t}");
        }
    }
}

fn sine_document() -> Value {
    serde_json::from_slice(SINE_MODEL).unwrap()
}

fn set_derivative(document: &mut Value, derivative: Value) {
    document["scientific_model"]["components"][0]["derivatives"][0] = derivative;
}

fn time_h() -> Value {
    json!({"op": "time", "unit": {"symbol": "h"}})
}

fn assert_refused(result: mantra_types::Result<ExecutableModelPlan>, needle: &str) {
    let message = match result {
        Ok(_) => panic!("expected a refusal containing {needle:?}"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains(needle), "{message}");
}

#[test]
fn a_switch_that_is_not_a_data_instant_is_refused_by_name() {
    // `-K A`, in mg/h: what each switch below turns on or off.
    let elimination = json!({"op": "negate", "arg": {"op": "multiply", "args": [
        {"op": "fixed", "id": "K"}, {"op": "state", "id": "A"}]}});
    let off = json!({"op": "constant", "value": 0.0});
    // A switch where a non-affine function of time crosses zero.
    let mut document = sine_document();
    set_derivative(
        &mut document,
        json!({"op": "select", "cmp": "gt",
               "lhs": {"op": "sin", "arg": {"op": "divide", "numerator": time_h(),
                       "denominator": {"op": "add", "args": [time_h(), {"op": "constant", "value": 1.0}]}}},
               "rhs": {"op": "constant", "value": 0.0},
               "then": elimination.clone(), "otherwise": off.clone()}),
    );
    assert_refused(compile_value(&document), "not affine in `time`");
    // A switch at an instant that moves with the state: `relu(time - time A / A)`, whose instant the
    // solver would have to search for (a parameter-dependent instant is Stage 5's, and compiles).
    let mut document = sine_document();
    set_derivative(
        &mut document,
        json!({"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "fixed", "id": "K"}, {"op": "fixed", "id": "K"},
            {"op": "relu", "arg": {"op": "subtract", "left": time_h(),
                "right": {"op": "multiply", "args": [time_h(), {"op": "divide",
                    "numerator": {"op": "state", "id": "A"},
                    "denominator": {"op": "state", "id": "A"}}]}}},
            {"op": "state", "id": "A"}]}}),
    );
    assert_refused(compile_value(&document), "depends on `A`");
    // An equality on the event time holds at one instant only.
    let mut document = sine_document();
    set_derivative(
        &mut document,
        json!({"op": "select", "cmp": "eq", "lhs": time_h(), "rhs": {"op": "constant", "value": 3.0},
               "then": elimination, "otherwise": off}),
    );
    assert_refused(compile_value(&document), "equality");
}

#[test]
fn a_clock_has_a_time_unit_and_a_closed_form_kernel_refuses_it() {
    fn retime(value: &mut Value, unit: &str) {
        match value {
            Value::Object(map) => {
                if map.get("op") == Some(&json!("time")) {
                    map.insert("unit".into(), json!({ "symbol": unit }));
                }
                map.values_mut().for_each(|child| retime(child, unit));
            }
            Value::Array(items) => items.iter_mut().for_each(|child| retime(child, unit)),
            _ => {}
        }
    }
    let mut document = sine_document();
    retime(&mut document, "mg");
    assert_refused(compile_value(&document), "not a time");

    let mut oral: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let individuals = oral["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let cl = individuals
        .iter_mut()
        .find(|p| p["id"] == "CL_i")
        .expect("the oral fixture declares CL_i");
    let expression = cl["expression"].clone();
    cl["expression"] = json!({"op": "multiply", "args": [expression,
        {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [{"op": "constant", "value": 0.0},
                                        {"op": "fixed", "id": "Ka"}, time_h()]}]}]});
    assert_refused(compile_value(&oral), "has no closed form");
}

#[test]
fn a_time_reading_derivative_is_never_proved_affine() {
    let plan = compile(SINE_MODEL).unwrap();
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        panic!("the sine fixture is a generic_ode");
    };
    let mantra_model::AffineStateAnalysis::NotAffine(reasons) = &ode.affine_state else {
        panic!("a time-reading derivative is not affine between events");
    };
    assert!(reasons.iter().any(|reason| matches!(
        reason.reason,
        mantra_model::NotAffineReason::TimeCoefficient { .. }
    )));
}

#[test]
fn a_clock_is_read_only_in_the_events_time_unit() {
    use mantra_data::CanonicalEventUnits;
    use mantra_engine::unit_boundary::{validate_clock_units, validate_plan_against_units};
    let plan = compile(SINE_MODEL).unwrap();
    let units = |time: &str| CanonicalEventUnits {
        time: time.into(),
        amount: "mg".into(),
        concentration: "mg/L".into(),
    };
    // Equal units, and an equal unit spelled differently, agree.
    assert!(validate_clock_units(&plan, Some(&units("h"))).is_ok());
    assert!(validate_clock_units(&plan, Some(&units("60.min"))).is_ok());
    // Minutes against a clock in hours are refused, naming the binding's conversion, never
    // converted at run time; the full boundary check refuses them too.
    let refused = validate_clock_units(&plan, Some(&units("min")))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("units.time"), "{refused}");
    assert!(validate_plan_against_units(&plan, &units("min")).is_err());
    // Events that declare no units leave nothing to check a clock against: refused, not
    // reported as unverified.
    let refused = validate_clock_units(&plan, None).unwrap_err().to_string();
    assert!(refused.contains("declares no units"), "{refused}");
    // A model that reads no time is unaffected by either.
    let plain = compile(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    assert!(validate_clock_units(&plain, None).is_ok());
}

/// The directional primitive refuses a time-reading model by name; the checkpointed adjoint reads
/// `time` on the subject's own timeline (issue #451) and gives the dense forward gradient.
#[test]
fn the_research_primitives_refuse_a_time_reading_model_by_name() {
    let plan = compile(SINE_MODEL).unwrap();
    let subject = subject(SINE_EVENTS);
    let refused = mantra_engine::simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &[0.0],
        &[vec![1.0; plan.fixed_parameter_ids.len() + 1]],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("`time`"), "{refused}");
    let policy = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        first_order: mantra_model::GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    };
    let adjoint =
        mantra_engine::conditional_nll_adjoint_gradient(&plan, &subject, &[0.0], policy).unwrap();
    let (_, dense, _) =
        mantra_engine::conditional_nll_joint_gradient_hessian(&plan, &subject, &[0.0], policy)
            .unwrap();
    for (a, d) in adjoint.iter().zip(&dense) {
        assert!((a - d).abs() <= 1e-5 * (1.0 + d.abs()), "{a} against {d}");
    }
}
