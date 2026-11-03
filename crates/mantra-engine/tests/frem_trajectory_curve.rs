//! Curve trajectories (issue #216): a FREM trajectory that is an individual parameter written as
//! an explicit function of the event time, read by the response like any individual parameter.
//!
//! Expected values are closed forms derived here or the independent linear-Gaussian oracle, never
//! a MANTRA kernel. Each test fails under the plausible wrong implementation: a curve frozen at
//! the subject's start (no time), a curve whose random effects carry no derivative into the
//! response or the measurement (a covariate-like zero tangent), or a curve that differs from the
//! state it replaces.

use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::{
    evaluate_population, simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, RuntimePolicy,
};
use mantra_reference::frem_trajectory::{
    reference_trajectory_subject_loglik, ReferenceTrajectoryModel, ReferenceTrajectorySubject,
};
use mantra_types::math;

const LINEAR_CURVE: &[u8] =
    include_bytes!("../../../validation/covariate_trajectories/fixtures/linear_curve.model.json");
const LINEAR_CURVE_EVENTS: &[u8] =
    include_bytes!("../../../validation/covariate_trajectories/fixtures/linear_curve.events.json");
const LINEAR_STATE: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");
const LINEAR_STATE_EVENTS: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");
const EXPONENTIAL: &[u8] = include_bytes!(
    "../../../validation/covariate_trajectories/fixtures/exponential_curve_pk.model.json"
);
const EXPONENTIAL_EVENTS: &[u8] = include_bytes!(
    "../../../validation/covariate_trajectories/fixtures/exponential_curve_pk.events.json"
);

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subjects(bytes: &[u8]) -> Vec<SubjectEvents> {
    compile_event_document(&load_event_document(bytes).unwrap().document)
        .unwrap()
        .subjects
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

/// The linear curve `q_i(t) = A0 + b0 + (A1 + b1) t` is the linear state trajectory written out:
/// the joint likelihood is the oracle's, and the state version's, subject by subject.
#[test]
fn the_linear_curve_is_the_oracle_and_the_state_it_replaces() {
    let oracle_model = ReferenceTrajectoryModel {
        intercept: 3.2,
        slope: 0.05,
        response_mean: 1.0,
        coupling: 0.4,
        omega: [
            [0.09, 0.03, 0.002],
            [0.03, 0.16, -0.004],
            [0.002, -0.004, 0.0009],
        ],
        measurement_variance: 0.01,
        residual_variance: 0.04,
    };
    let policy = RuntimePolicy::default();
    let curve = evaluate_population(
        &compile(LINEAR_CURVE),
        &compile_event_document(&load_event_document(LINEAR_CURVE_EVENTS).unwrap().document)
            .unwrap(),
        &policy,
    )
    .unwrap();
    let state = evaluate_population(
        &compile(LINEAR_STATE),
        &compile_event_document(&load_event_document(LINEAR_STATE_EVENTS).unwrap().document)
            .unwrap(),
        &policy,
    )
    .unwrap();
    let document = load_event_document(LINEAR_CURVE_EVENTS).unwrap().document;
    assert_eq!(curve.subjects.len(), 4);
    for (c, s) in curve.subjects.iter().zip(&state.subjects) {
        let mut measurements = Vec::new();
        let mut responses = Vec::new();
        for record in document.records.iter().filter(|r| r.subject == c.subject) {
            match &record.event {
                EventKind::CovariateMeasurement { value, .. } => {
                    measurements.push((record.time, *value))
                }
                EventKind::Observation { value } => responses.push((record.time, Some(*value))),
                EventKind::MissingObservation => responses.push((record.time, None)),
                other => panic!("unexpected record {other:?}"),
            }
        }
        let oracle = reference_trajectory_subject_loglik(
            &ReferenceTrajectorySubject {
                measurements: &measurements,
                responses: &responses,
            },
            &oracle_model,
        );
        let tolerance = 1e-10 * (1.0 + oracle.abs());
        assert!(
            (c.laplace_nll + oracle).abs() < tolerance,
            "{}: curve {} oracle {}",
            c.subject.0,
            c.laplace_nll,
            -oracle
        );
        assert!(
            (c.laplace_nll - s.laplace_nll).abs() < tolerance,
            "{}: curve {} state {}",
            c.subject.0,
            c.laplace_nll,
            s.laplace_nll
        );
        for (a, b) in c.eta.iter().zip(&s.eta) {
            assert!((a - b).abs() < 1e-10, "{}: modes {a} vs {b}", c.subject.0);
        }
    }
}

// The exponential-approach curve: `q(t) = Q0 e^{b0} + D (1 - e^{-k t})`, `k = K e^{b1}`, read by
// clearance `CL_i = CL e^{eta} (q / WREF)^BWCL` with `BWCL = 1`, so after a bolus of 100 at 0 the
// amount is `100 exp(-c I(t))`, `c = CL e^{eta} / (V WREF)`, `I(t) = Q0 e^{b0} t + D (t - (1 -
// e^{-k t}) / k)`.
const Q0: f64 = 3.0;
const D: f64 = 1.2;
const K: f64 = 0.05;
const CL: f64 = 0.6;
const V: f64 = 4.0;
const WREF: f64 = 3.0;

struct Point {
    eta: f64,
    b0: f64,
    b1: f64,
}

fn k(p: &Point) -> f64 {
    K * math::exp(p.b1)
}

fn curve(t: f64, p: &Point) -> f64 {
    Q0 * math::exp(p.b0) + D * (1.0 - math::exp(-k(p) * t))
}

fn integral(t: f64, p: &Point) -> f64 {
    let k = k(p);
    Q0 * math::exp(p.b0) * t + D * (t - (1.0 - math::exp(-k * t)) / k)
}

fn c(p: &Point) -> f64 {
    CL * math::exp(p.eta) / (V * WREF)
}

fn amount(t: f64, p: &Point) -> f64 {
    100.0 * math::exp(-c(p) * integral(t, p))
}

/// `d^n/dx^n exp(-(a + v(x)))` over `exp(-(a + v))` for `v' = v`: the alternating Touchard
/// polynomials, orders 0-4.
fn touchard(v: f64) -> [f64; 5] {
    [
        1.0,
        -v,
        v * v - v,
        -v.powi(3) + 3.0 * v * v - v,
        v.powi(4) - 6.0 * v.powi(3) + 7.0 * v * v - v,
    ]
}

fn exponential_point() -> Point {
    Point {
        eta: 0.2,
        b0: -0.1,
        b1: 0.3,
    }
}

fn eta_vector(plan: &ExecutableModelPlan, p: &Point) -> Vec<f64> {
    plan.eta_ids
        .iter()
        .map(|id| match id.0.as_str() {
            "ETA_CL" => p.eta,
            "ETA_Q0" => p.b0,
            "ETA_K" => p.b1,
            other => panic!("unexpected effect {other}"),
        })
        .collect()
}

fn eta_index(plan: &ExecutableModelPlan, id: &str) -> usize {
    plan.eta_ids.iter().position(|e| e.0 == id).unwrap()
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

/// The amount (response) and the measured curve, at every record, under every stepper: the curve
/// moves with the event time inside the dynamics and at each record.
#[test]
fn the_curve_moves_with_time_in_the_dynamics_and_at_each_record() {
    let plan = compile(EXPONENTIAL);
    let p = exponential_point();
    let eta = eta_vector(&plan, &p);
    let weight = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == "WT_OBS")
        .unwrap();
    for subject in subjects(EXPONENTIAL_EVENTS) {
        for method in [GenericOdeSolverMethod::Bdf, GenericOdeSolverMethod::Tsit45] {
            let predictions = simulate_subject(&plan, &subject, &eta, policy(method)).unwrap();
            let mut moved = false;
            for prediction in &predictions {
                let t = prediction.time;
                if prediction.endpoint == weight {
                    assert!(
                        relative(prediction.prediction, curve(t, &p)) < 1e-12,
                        "{method:?} weight at {t}: {} against {}",
                        prediction.prediction,
                        curve(t, &p)
                    );
                    moved |= t > 0.0 && relative(curve(t, &p), curve(0.0, &p)) > 1e-2;
                } else {
                    let exact = amount(t, &p) / V;
                    assert!(
                        relative(prediction.prediction, exact) < 2e-6,
                        "{method:?} concentration at {t}: {} against {exact}",
                        prediction.prediction
                    );
                    // A curve frozen at its start value would give a different response.
                    let frozen = 100.0 * math::exp(-c(&p) * curve(0.0, &p) * t) / V;
                    if t >= 12.0 {
                        assert!(relative(frozen, exact) > 1e-2, "control too close at {t}");
                    }
                }
            }
            assert!(moved, "the curve must move over the window");
        }
    }
}

/// First-order derivatives of the response and of the measured curve in every effect, against
/// the closed form: a curve's effects reach both through the jets, never as a zero tangent.
#[test]
fn the_curve_s_effects_carry_exact_first_order_derivatives() {
    let plan = compile(EXPONENTIAL);
    let p = exponential_point();
    let eta = eta_vector(&plan, &p);
    let (i_cl, i_b0, i_b1) = (
        eta_index(&plan, "ETA_CL"),
        eta_index(&plan, "ETA_Q0"),
        eta_index(&plan, "ETA_K"),
    );
    let weight = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == "WT_OBS")
        .unwrap();
    let subject = subjects(EXPONENTIAL_EVENTS).remove(0);
    for method in [GenericOdeSolverMethod::Bdf, GenericOdeSolverMethod::Tsit45] {
        let rows =
            simulate_subject_with_sensitivities(&plan, &subject, &eta, policy(method)).unwrap();
        for row in rows {
            let t = row.prediction.time;
            let kt = k(&p) * t;
            let (d_cl, d_b0, d_b1) = if row.prediction.endpoint == weight {
                (0.0, Q0 * math::exp(p.b0), D * kt * math::exp(-kt))
            } else {
                let conc = amount(t, &p) / V;
                let di_db1 = D * ((1.0 - math::exp(-kt)) / k(&p) - t * math::exp(-kt));
                (
                    -conc * c(&p) * integral(t, &p),
                    -conc * c(&p) * Q0 * math::exp(p.b0) * t,
                    -conc * c(&p) * di_db1,
                )
            };
            let scale = row.prediction.prediction.abs().max(1.0);
            for (index, exact, name) in
                [(i_cl, d_cl, "eta"), (i_b0, d_b0, "b0"), (i_b1, d_b1, "b1")]
            {
                let got = row.eta_derivatives[index];
                assert!(
                    (got - exact).abs() < 2e-5 * scale,
                    "{method:?} d/d{name} at t={t} (endpoint {}): {got} against {exact}",
                    row.prediction.endpoint
                );
            }
        }
    }
}

/// Orders 2-4 in the curve's intercept effect: `d^n A / db0^n = A T_n(v)` with
/// `v = c Q0 e^{b0} t`, and every order of the measured curve `Q0 e^{b0}`.
#[test]
fn the_curve_s_effects_carry_exact_higher_order_derivatives() {
    let plan = compile(EXPONENTIAL);
    let p = exponential_point();
    let eta = eta_vector(&plan, &p);
    let b0 = eta_index(&plan, "ETA_Q0");
    let weight = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == "WT_OBS")
        .unwrap();
    let subject = subjects(EXPONENTIAL_EVENTS).remove(0);
    let expected = |t: f64, endpoint: usize| -> [f64; 5] {
        if endpoint == weight {
            let d = Q0 * math::exp(p.b0);
            [curve(t, &p), d, d, d, d]
        } else {
            let conc = amount(t, &p) / V;
            touchard(c(&p) * Q0 * math::exp(p.b0) * t).map(|poly| conc * poly)
        }
    };
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &eta,
        policy(GenericOdeSolverMethod::Bdf),
    )
    .unwrap();
    for row in second {
        let exact = expected(row.prediction.time, row.prediction.endpoint);
        let got = row.eta_hessian[b0][b0];
        assert!(
            (got - exact[2]).abs() < 5e-5 * exact[0].abs().max(1.0),
            "d2/db0^2 at t={}: {got} against {}",
            row.prediction.time,
            exact[2]
        );
    }
    let e = plan.fixed_parameter_ids.len() + b0;
    let higher = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &eta,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in higher {
        let exact = expected(row.prediction.time, row.prediction.endpoint);
        let scale = exact[0].abs().max(1.0);
        let d3 = row.dual.d3[[e, e, e]];
        let d4 = row.dual.d4[[e, e, e, e]];
        assert!(
            (d3 - exact[3]).abs() < 1e-4 * scale,
            "d3 at t={}: {d3} against {}",
            row.prediction.time,
            exact[3]
        );
        assert!(
            (d4 - exact[4]).abs() < 2e-4 * scale,
            "d4 at t={}: {d4} against {}",
            row.prediction.time,
            exact[4]
        );
    }
}
