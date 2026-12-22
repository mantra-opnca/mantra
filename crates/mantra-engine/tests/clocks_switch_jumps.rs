//! Issue #303, Stage 5: a `generic_ode` switch whose instant moves with the parameters.
//!
//! The fixture is `dA/dt = H(t - T) R exp(c t) - k A` with `T = TLAG exp(ETA_T)` and
//! `k = K exp(ETA_K)`, a dose of 10 at 0. Its closed form is
//! `A = 10 exp(-k t) + H(t - T) R / (k + c) (exp(c t) - exp((k + c) T - k t))`, so after the switch
//! `dA/dT = -R exp((k + c) T - k t)` and `d^m A / dT^m = -R (k + c)^(m-1) exp((k + c) T - k t)`;
//! the derivatives in `ETA_T` follow by Faa di Bruno with `T^(m)(eta) = T`. Each check fails for a
//! solver that treats the instant as data (every derivative in `ETA_T` would be zero) or that
//! carries only the first-order jump (the second and higher would be wrong).

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../validation/clocks/fixtures/moving_switch.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/moving_switch.events.json");

const R: f64 = 5.0;
const C: f64 = 0.05;
const ETA: [f64; 2] = [0.1, 0.1];

fn compile(bytes: &[u8]) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(bytes)?.package.compile()
}

fn subject() -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_slice(EVENTS).unwrap();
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

fn rates(eta: [f64; 2]) -> (f64, f64) {
    (0.3 * math::exp(eta[0]), 6.0 * math::exp(eta[1]))
}

fn amount(t: f64, eta: [f64; 2]) -> f64 {
    let (k, tau) = rates(eta);
    let mut a = 10.0 * math::exp(-k * t);
    if t >= tau {
        a += R / (k + C) * (math::exp(C * t) - math::exp((k + C) * tau - k * t));
    }
    a
}

/// `d^n A / d ETA_T^n`, `n` from 1 to 4, in closed form.
fn eta_t_derivatives(t: f64, eta: [f64; 2]) -> [f64; 4] {
    let (k, tau) = rates(eta);
    if t < tau {
        return [0.0; 4];
    }
    // g^(m)(T) for m = 1..4.
    let g = |m: i32| -R * (k + C).powi(m - 1) * math::exp((k + C) * tau - k * t);
    // Stirling numbers of the second kind, S(n, m).
    let stirling: [&[f64]; 4] = [&[1.0], &[1.0, 1.0], &[1.0, 3.0, 1.0], &[1.0, 7.0, 6.0, 1.0]];
    let mut out = [0.0; 4];
    for (n, row) in stirling.iter().enumerate() {
        out[n] = row
            .iter()
            .enumerate()
            .map(|(m, s)| s * tau.powi(m as i32 + 1) * g(m as i32 + 1))
            .sum();
    }
    out
}

fn shifted(eta: [f64; 2], index: usize, h: f64) -> [f64; 2] {
    let mut out = eta;
    out[index] += h;
    out
}

fn assert_close(label: &str, got: f64, exact: f64, scale: f64, tolerance: f64) {
    assert!(
        (got - exact).abs() <= tolerance * scale,
        "{label}: {got} against {exact}"
    );
}

#[test]
fn the_value_stops_at_the_moving_instant() {
    let plan = compile(MODEL).unwrap();
    let subject = subject();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let predictions = simulate_subject(&plan, &subject, &ETA, policy(method)).unwrap();
        for prediction in predictions {
            let exact = amount(prediction.time, ETA);
            assert_close(
                &format!("{method:?} A({})", prediction.time),
                prediction.prediction,
                exact,
                exact,
                2e-6,
            );
        }
    }
}

/// The value-only solve leaves out the flows that carry derivatives across the moving instant
/// (issue #448) and gives the first-order solve's values to the bit, `tsit45_jet` taking one
/// sequence of steps at every order.
#[test]
fn the_value_only_solve_crosses_the_instant_to_the_first_order_solves_bits() {
    let plan = compile(MODEL).unwrap();
    let subject = subject();
    let solver = policy(GenericOdeSolverMethod::Tsit45Jet);
    let values = simulate_subject(&plan, &subject, &ETA, solver).unwrap();
    let rows = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
    assert!(rows.iter().any(|row| row.eta_derivatives[1] != 0.0));
    assert_eq!(values.len(), rows.len());
    for (value, row) in values.iter().zip(&rows) {
        assert_eq!(
            value.prediction.to_bits(),
            row.prediction.prediction.to_bits(),
            "A({})",
            value.time
        );
    }
}

#[test]
fn first_order_sensitivities_jump_at_the_moving_instant() {
    let plan = compile(MODEL).unwrap();
    let subject = subject();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let scale = amount(t, ETA);
            let h = 1e-5;
            let d_k = (amount(t, shifted(ETA, 0, h)) - amount(t, shifted(ETA, 0, -h))) / (2.0 * h);
            assert_close(
                &format!("{method:?} dA/dETA_K at {t}"),
                row.eta_derivatives[0],
                d_k,
                scale,
                2e-5,
            );
            assert_close(
                &format!("{method:?} dA/dETA_T at {t}"),
                row.eta_derivatives[1],
                eta_t_derivatives(t, ETA)[0],
                scale,
                2e-5,
            );
        }
    }
}

#[test]
fn second_order_sensitivities_carry_the_jumps_curvature() {
    let plan = compile(MODEL).unwrap();
    let subject = subject();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, policy(method))
                .unwrap();
        for row in rows {
            let t = row.prediction.time;
            let scale = amount(t, ETA);
            let h = 1e-4;
            let mixed = (eta_t_derivatives(t, shifted(ETA, 0, h))[0]
                - eta_t_derivatives(t, shifted(ETA, 0, -h))[0])
                / (2.0 * h);
            assert_close(
                &format!("{method:?} d2A/dETA_T2 at {t}"),
                row.eta_hessian[1][1],
                eta_t_derivatives(t, ETA)[1],
                scale,
                5e-5,
            );
            assert_close(
                &format!("{method:?} d2A/dETA_K dETA_T at {t}"),
                row.eta_hessian[0][1],
                mixed,
                scale,
                5e-5,
            );
        }
    }
}

#[test]
fn third_and_fourth_derivatives_carry_the_jump() {
    let plan = compile(MODEL).unwrap();
    let subject = subject();
    let e = plan.fixed_parameter_ids.len() + 1;
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let scale = amount(t, ETA);
        let exact = eta_t_derivatives(t, ETA);
        assert_close(
            &format!("dA/dETA_T at {t}"),
            row.dual.d1[e],
            exact[0],
            scale,
            2e-5,
        );
        assert_close(
            &format!("d3A/dETA_T3 at {t}"),
            row.dual.d3[[e, e, e]],
            exact[2],
            scale,
            1e-4,
        );
        assert_close(
            &format!("d4A/dETA_T4 at {t}"),
            row.dual.d4[[e, e, e, e]],
            exact[3],
            scale,
            2e-4,
        );
    }
}

fn document() -> Value {
    serde_json::from_slice(MODEL).unwrap()
}

fn assert_refused(document: &Value, needle: &str) {
    let message = match compile(&serde_json::to_vec(document).unwrap()) {
        Ok(_) => panic!("expected a refusal containing {needle:?}"),
        Err(error) => error.to_string(),
    };
    assert!(message.contains(needle), "{message}");
}

#[test]
fn a_switch_on_the_state_or_a_covariance_cell_is_refused_by_name() {
    let mut on_state = document();
    on_state["scientific_model"]["components"][0]["derivatives"][0]["left"]["rhs"] = json!({"op": "multiply", "args": [{"op": "individual", "id": "TLAG_i"},
            {"op": "divide", "numerator": {"op": "state", "id": "A"},
             "denominator": {"op": "state", "id": "A"}}]});
    assert_refused(
        &on_state,
        "a comparison that read a parameter, random effect, prediction or state",
    );
}

#[test]
fn a_switch_that_moves_with_a_parameter_is_refused_in_an_output() {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/clocks/fixtures/one_value.model.json"
    ))
    .unwrap();
    // `select(time >= 1 / K, time - T, 0)`: the output would jump in K where 1 / K crosses a
    // record time.
    let time = json!({"op": "time", "unit": {"symbol": "h"}});
    let gap = document["scientific_model"]["interface"]["outputs"][0]["expression"].clone();
    document["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
        "op": "select", "cmp": "ge", "lhs": time,
        "rhs": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                "denominator": {"op": "fixed", "id": "K"}},
        "then": gap, "otherwise": {"op": "constant", "value": 0.0}});
    assert_refused(
        &document,
        "a `select` in an output or likelihood compares the event time",
    );
}

/// A kink rather than a jump: `dA/dt = (R / TLAG) relu(t - T) - k A`. The right-hand side is
/// continuous at the switch, so the first-order jump is zero and only the second and higher
/// orders carry it. After the switch, with `u = t - T` and `r = R / TLAG`,
/// `dA/dT = -(r / k)(1 - exp(-k u))` and `d^m A / dT^m = r k^(m-2) exp(-k u)` for `m >= 2`.
#[test]
fn a_kink_that_moves_with_a_parameter_is_differentiated_at_every_order() {
    let mut document = document();
    document["scientific_model"]["components"][0]["derivatives"][0]["left"] = json!({
        "op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "R"},
            {"op": "relu", "arg": {"op": "subtract",
                "left": {"op": "time", "unit": {"symbol": "h"}},
                "right": {"op": "individual", "id": "TLAG_i"}}}]},
        "denominator": {"op": "fixed", "id": "TLAG"}});
    let plan = compile(&serde_json::to_vec(&document).unwrap()).unwrap();
    let subject = subject();
    let r = R / 6.0;
    let kink = |t: f64, eta: [f64; 2]| -> (f64, [f64; 4]) {
        let (k, tau) = rates(eta);
        let mut a = 10.0 * math::exp(-k * t);
        if t <= tau {
            return (a, [0.0; 4]);
        }
        let u = t - tau;
        a += r * (u / k - (1.0 - math::exp(-k * u)) / (k * k));
        let g = |m: i32| {
            if m == 1 {
                -(r / k) * (1.0 - math::exp(-k * u))
            } else {
                r * k.powi(m - 2) * math::exp(-k * u)
            }
        };
        let stirling: [&[f64]; 4] = [&[1.0], &[1.0, 1.0], &[1.0, 3.0, 1.0], &[1.0, 7.0, 6.0, 1.0]];
        let mut out = [0.0; 4];
        for (n, row) in stirling.iter().enumerate() {
            out[n] = row
                .iter()
                .enumerate()
                .map(|(m, s)| s * tau.powi(m as i32 + 1) * g(m as i32 + 1))
                .sum();
        }
        (a, out)
    };
    // Every stepper, the Rosenbrock ones included: they read the right-hand side's derivatives at
    // a segment's start, where a comparison at the instant would decide the kink's side by rounding.
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let (a, exact) = kink(t, ETA);
            assert_close(
                &format!("{method:?} kink dA/dETA_T at {t}"),
                row.eta_derivatives[1],
                exact[0],
                a,
                2e-5,
            );
        }
    }
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in second {
        let t = row.prediction.time;
        let (a, exact) = kink(t, ETA);
        assert_close(
            &format!("kink A({t})"),
            row.prediction.prediction,
            a,
            a,
            2e-6,
        );
        assert_close(
            &format!("kink dA/dETA_T at {t}"),
            row.eta_gradient[1],
            exact[0],
            a,
            2e-5,
        );
        assert_close(
            &format!("kink d2A/dETA_T2 at {t}"),
            row.eta_hessian[1][1],
            exact[1],
            a,
            5e-5,
        );
    }
    let e = plan.fixed_parameter_ids.len() + 1;
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in higher {
        let t = row.prediction.time;
        let (a, exact) = kink(t, ETA);
        assert_close(
            &format!("kink d3 at {t}"),
            row.dual.d3[[e, e, e]],
            exact[2],
            a,
            1e-4,
        );
        assert_close(
            &format!("kink d4 at {t}"),
            row.dual.d4[[e, e, e, e]],
            exact[3],
            a,
            2e-4,
        );
    }
}

/// A bolus of 10 at 0 whose lag is the model's `T = TLAG exp(ETA_T)` (issue #197 item 2, lifted
/// by Stage 5): `A = 10 exp(-k (t - T))` after `T` and zero before, so `d^m A / dT^m = k^m A`.
#[test]
fn a_dose_whose_lag_is_a_parameter_is_applied_and_differentiated_at_its_shifted_time() {
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["components"][0]["derivatives"][0] = json!({"op": "negate", "arg": {"op": "multiply",
        "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}});
    model["components"][0]["dosing"] = json!({"mode": "routes", "iv": {"compartment": "A",
        "dose_values": {"lag": {"source": "individual", "id": "TLAG_i"}}}});
    let plan = compile(&serde_json::to_vec(&document).unwrap()).unwrap();
    let subject = subject();
    let lagged = |t: f64, eta: [f64; 2]| -> (f64, [f64; 4]) {
        let (k, tau) = rates(eta);
        if t < tau {
            return (0.0, [0.0; 4]);
        }
        let a = 10.0 * math::exp(-k * (t - tau));
        let stirling: [&[f64]; 4] = [&[1.0], &[1.0, 1.0], &[1.0, 3.0, 1.0], &[1.0, 7.0, 6.0, 1.0]];
        let mut out = [0.0; 4];
        for (n, row) in stirling.iter().enumerate() {
            out[n] = row
                .iter()
                .enumerate()
                .map(|(m, s)| s * (tau * k).powi(m as i32 + 1) * a)
                .sum();
        }
        (a, out)
    };
    // The dynamics are affine, so `auto` runs the matrix exponential (whose shared loop carries a
    // lagged dose in closed form) and `integrator` the flow composition: both against the oracle.
    let backends = |method| {
        ["auto", "integrator"].map(|backend| GenericOdeSolverPolicy {
            backend: serde_json::from_value(json!(backend)).unwrap(),
            ..policy(method)
        })
    };
    for (method, solver) in [GenericOdeSolverMethod::Bdf, GenericOdeSolverMethod::Tsit45]
        .into_iter()
        .flat_map(|method| backends(method).map(|solver| (method, solver)))
    {
        let rows = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let (a, exact) = lagged(t, ETA);
            let scale = a.max(1.0);
            assert_close(
                &format!("{method:?} A({t})"),
                row.prediction.prediction,
                a,
                scale,
                2e-6,
            );
            assert_close(
                &format!("{method:?} dA/dETA_T at {t}"),
                row.eta_derivatives[1],
                exact[0],
                scale,
                2e-5,
            );
        }
    }
    for solver in backends(GenericOdeSolverMethod::Bdf) {
        let second =
            simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, solver)
                .unwrap();
        for row in second {
            let t = row.prediction.time;
            let (a, exact) = lagged(t, ETA);
            assert_close(
                &format!("lagged d2A/dETA_T2 at {t}"),
                row.eta_hessian[1][1],
                exact[1],
                a.max(1.0),
                5e-5,
            );
        }
        let e = plan.fixed_parameter_ids.len() + 1;
        let higher = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &ETA,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        for row in higher {
            let t = row.prediction.time;
            let (a, exact) = lagged(t, ETA);
            assert_close(
                &format!("lagged d3 at {t}"),
                row.dual.d3[[e, e, e]],
                exact[2],
                a.max(1.0),
                1e-4,
            );
            assert_close(
                &format!("lagged d4 at {t}"),
                row.dual.d4[[e, e, e, e]],
                exact[3],
                a.max(1.0),
                2e-4,
            );
        }
    }
}

/// The jump smoothed over a window (owner decision, Stage 5): `select(time >= T, R exp(c time), 0)`
/// with `smoothing: {width: W}` blends the input by the ramp `clamp((t - T) / W + 1/2, 0, 1)`. With
/// `a = T - W/2`, `b = T + W/2`, `g = k + c` and `u = min(t, b)`, the closed form is
/// `10 e^{-kt} + (R/W) e^{-kt} [((u - a)/g - 1/g^2) e^{gu} + e^{ga}/g^2]` for `t > a`, plus
/// `(R/g) e^{-kt} (e^{gt} - e^{gb})` for `t > b`. The derivatives are checked against central
/// differences of the closed form (first order) and of the engine's own first order (second).
#[test]
fn a_smoothed_jump_blends_its_branches_over_the_window() {
    const W: f64 = 1.0;
    let mut document = document();
    document["scientific_model"]["components"][0]["derivatives"][0]["left"]["smoothing"] =
        json!({"width": W, "unit": {"symbol": "h"}});
    let plan = compile(&serde_json::to_vec(&document).unwrap()).unwrap();
    let subject = subject();
    let smoothed = |t: f64, eta: [f64; 2]| -> f64 {
        let (k, tau) = rates(eta);
        let g = k + C;
        let (a, b) = (tau - W / 2.0, tau + W / 2.0);
        let mut amount = 10.0 * math::exp(-k * t);
        if t > a {
            let u = t.min(b);
            amount += R / W
                * math::exp(-k * t)
                * (((u - a) / g - 1.0 / (g * g)) * math::exp(g * u) + math::exp(g * a) / (g * g));
        }
        if t > b {
            amount += R / g * math::exp(-k * t) * (math::exp(g * t) - math::exp(g * b));
        }
        amount
    };
    let h = 1e-5;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let a = smoothed(t, ETA);
            let slope =
                (smoothed(t, shifted(ETA, 1, h)) - smoothed(t, shifted(ETA, 1, -h))) / (2.0 * h);
            assert_close(
                &format!("{method:?} smoothed A({t})"),
                row.prediction.prediction,
                a,
                a,
                2e-6,
            );
            assert_close(
                &format!("{method:?} smoothed dA/dETA_T at {t}"),
                row.eta_derivatives[1],
                slope,
                a,
                2e-5,
            );
        }
    }
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let first = |eta: [f64; 2]| -> Vec<f64> {
        simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .iter()
        .map(|row| row.eta_derivatives[1])
        .collect()
    };
    let (up, down) = (first(shifted(ETA, 1, 1e-4)), first(shifted(ETA, 1, -1e-4)));
    for (index, row) in second.iter().enumerate() {
        let t = row.prediction.time;
        let curvature = (up[index] - down[index]) / 2e-4;
        let a = smoothed(t, ETA);
        assert_close(
            &format!("smoothed d2A/dETA_T2 at {t}"),
            row.eta_hessian[1][1],
            curvature,
            a,
            1e-4,
        );
    }
    // A smoothed select is continuous, so the same comparison is legal in an output.
    let mut output: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/clocks/fixtures/one_value.model.json"
    ))
    .unwrap();
    let gap = output["scientific_model"]["interface"]["outputs"][0]["expression"].clone();
    output["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
        "op": "select", "cmp": "ge", "lhs": {"op": "time", "unit": {"symbol": "h"}},
        "rhs": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                "denominator": {"op": "fixed", "id": "K"}},
        "then": gap, "otherwise": {"op": "constant", "value": 0.0},
        "smoothing": {"width": 0.5, "unit": {"symbol": "h"}}});
    compile(&serde_json::to_vec(&output).unwrap()).unwrap();
    // A width in another unit than the comparison's, and an equality, are refused by name.
    let mut minutes = document.clone();
    minutes["scientific_model"]["components"][0]["derivatives"][0]["left"]["smoothing"] =
        json!({"width": 30.0, "unit": {"symbol": "min"}});
    assert_refused(&minutes, "select smoothing width against its comparison");
    let mut equality = document.clone();
    equality["scientific_model"]["components"][0]["derivatives"][0]["left"]["cmp"] = json!("eq");
    assert_refused(
        &equality,
        "a smoothed select must compare with `gt` or `ge`",
    );
}

/// A dose whose lag is `T` with its arrival spread over `W` (owner decision, Stage 5): the bolus
/// enters as a triangular input of height `H = 4 D / W^2` rising on `[a, c]` and falling on
/// `[c, b]`, `a, c, b = T - W/2, T, T + W/2`, into `dA/dt = -k A`. With
/// `P(s) = e^{ks}((s - a)/k - 1/k^2)` and `Q(s) = e^{ks}((b - s)/k + 1/k^2)` the closed form is
/// `A = H e^{-kt} ([P]_a^{min(t,c)} + [Q]_c^{min(t,b)})`.
#[test]
fn a_spread_dose_arrives_as_a_triangle_around_its_shifted_time() {
    const W: f64 = 1.0;
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["components"][0]["derivatives"][0] = json!({"op": "negate", "arg": {"op": "multiply",
        "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}});
    model["components"][0]["dosing"] = json!({"mode": "routes", "iv": {"compartment": "A",
        "dose_values": {"lag": {"source": "individual", "id": "TLAG_i"},
                        "lag_spread": {"width": W, "unit": {"symbol": "h"}}}}});
    let plan = compile(&serde_json::to_vec(&document).unwrap()).unwrap();
    let subject = subject();
    let spread = |t: f64, eta: [f64; 2]| -> f64 {
        let (k, tau) = rates(eta);
        let (a, c, b) = (tau - W / 2.0, tau, tau + W / 2.0);
        let height = 4.0 * 10.0 / (W * W);
        let p = |s: f64| math::exp(k * s) * ((s - a) / k - 1.0 / (k * k));
        let q = |s: f64| math::exp(k * s) * ((b - s) / k + 1.0 / (k * k));
        if t <= a {
            return 0.0;
        }
        let mut integral = p(t.min(c)) - p(a);
        if t > c {
            integral += q(t.min(b)) - q(c);
        }
        height * math::exp(-k * t) * integral
    };
    let h = 1e-5;
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let a = spread(t, ETA);
            let slope =
                (spread(t, shifted(ETA, 1, h)) - spread(t, shifted(ETA, 1, -h))) / (2.0 * h);
            let scale = a.max(1.0);
            assert_close(
                &format!("{method:?} spread A({t})"),
                row.prediction.prediction,
                a,
                scale,
                2e-6,
            );
            assert_close(
                &format!("{method:?} spread dA/dETA_T at {t}"),
                row.eta_derivatives[1],
                slope,
                scale,
                2e-5,
            );
        }
    }
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let first = |eta: [f64; 2]| -> Vec<f64> {
        simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .iter()
        .map(|row| row.eta_derivatives[1])
        .collect()
    };
    let (up, down) = (first(shifted(ETA, 1, 1e-4)), first(shifted(ETA, 1, -1e-4)));
    for (index, row) in second.iter().enumerate() {
        let t = row.prediction.time;
        let curvature = (up[index] - down[index]) / 2e-4;
        assert_close(
            &format!("spread d2A/dETA_T2 at {t}"),
            row.eta_hessian[1][1],
            curvature,
            spread(t, ETA).max(1.0),
            1e-4,
        );
    }
    // A window wider than twice the lag would start before the dose's record.
    let mut wide = document.clone();
    wide["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"]["lag_spread"]
        ["width"] = json!(14.0);
    let plan = compile(&serde_json::to_vec(&wide).unwrap()).unwrap();
    let message = simulate_subject(&plan, &subject, &ETA, GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("needs the lag at least half its width"),
        "{message}"
    );
}
