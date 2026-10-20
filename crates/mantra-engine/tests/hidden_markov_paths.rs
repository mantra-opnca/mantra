//! Issue #82, stage 7c/7d: the generic_ode-only derivative paths (forward directional, the
//! conditional-mode cross term and the checkpointed adjoint) score a hidden-Markov chain exactly.
//!
//! The chain's cotangent for one record depends on every record, so the adjoint takes a two-phase
//! seed; the identity `adjoint . v == directional(v)` and finite differences of the objective pin it.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_eta_theta_fixed_cross_directional, conditional_nll_gradient,
    conditional_nll_joint_gradient_hessian,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use support::*;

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

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

const ETA: [f64; 1] = [0.12];

fn joint_point(plan: &ExecutableModelPlan) -> (Vec<f64>, usize, usize) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let mut x: Vec<f64> = plan
        .fixed_parameter_values()
        .iter()
        .map(|(_, v)| math::ln(*v))
        .collect();
    x.extend(plan.residual_log_coordinates());
    x.extend(ETA);
    (x, p, r)
}

fn at(
    plan: &ExecutableModelPlan,
    x: &[f64],
    p: usize,
    r: usize,
) -> (ExecutableModelPlan, Vec<f64>) {
    (
        plan.with_fixed_log_coordinates(&x[..p])
            .unwrap()
            .with_residual_log_coordinates(&x[p..p + r])
            .unwrap(),
        x[p + r..].to_vec(),
    )
}

#[test]
fn the_generic_ode_objective_and_joint_hessian_match_the_all_paths_oracle_and_finite_differences() {
    let scenario = seizure_chain();
    let plan = &scenario.plan;
    let subject = seizure_subject(7);
    let (x, p, r) = joint_point(plan);
    let (moved, eta) = at(plan, &x, p, r);
    let predictions = mantra_engine::simulate_subject(&moved, &subject, &eta, solver()).unwrap();
    let scored: Vec<_> = predictions
        .iter()
        .filter(|q| q.record_state == mantra_engine::PredictionRecordState::Observed)
        .collect();
    let mu: Vec<f64> = scored.iter().map(|q| q.prediction).collect();
    let y: Vec<f64> = scored.iter().map(|q| q.observation.unwrap()).collect();
    let data = mantra_engine::observation_nll_for_plan(&predictions, &moved).unwrap();
    let oracle = scenario.oracle.nll(&mu, &y);
    assert!(
        (data - oracle).abs() < 1e-10 * (1.0 + oracle.abs()),
        "{data} vs {oracle}"
    );

    let f = |x: &[f64]| {
        let (m, e) = at(plan, x, p, r);
        conditional_nll(&m, &subject, &e, solver()).unwrap()
    };
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&moved, &subject, &eta, solver()).unwrap();
    let n = x.len();
    let h = 1e-5;
    for i in 0..n {
        let mut a = x.clone();
        let mut b = x.clone();
        a[i] += h;
        b[i] -= h;
        let fd = (f(&a) - f(&b)) / (2.0 * h);
        assert!(
            (fd - gradient[i]).abs() < 5e-6 * (1.0 + fd.abs()),
            "gradient[{i}] fd {fd} ad {}",
            gradient[i]
        );
    }
    let h = 1e-4;
    for i in 0..n {
        for j in 0..=i {
            let at2 = |si: f64, sj: f64| {
                let mut v = x.clone();
                v[i] += si * h;
                v[j] += sj * h;
                f(&v)
            };
            let fd =
                (at2(1.0, 1.0) - at2(1.0, -1.0) - at2(-1.0, 1.0) + at2(-1.0, -1.0)) / (4.0 * h * h);
            assert!(
                (fd - hessian[i][j]).abs() < 5e-4 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] fd {fd} ad {}",
                hessian[i][j]
            );
        }
    }
}

#[test]
fn the_directional_derivative_and_the_two_phase_adjoint_equal_the_joint_gradient() {
    let scenario = seizure_chain();
    let plan = &scenario.plan;
    let subject = seizure_subject(7);
    let (x, p, r) = joint_point(plan);
    let (moved, eta) = at(plan, &x, p, r);
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&moved, &subject, &eta, integrator()).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&moved, &subject, &eta, integrator()).unwrap();
    assert_eq!(adjoint.len(), gradient.len());
    for (i, (a, g)) in adjoint.iter().zip(&gradient).enumerate() {
        assert!(
            (a - g).abs() < 1e-5 * (1.0 + g.abs()),
            "adjoint[{i}] {a} vs joint {g}"
        );
    }
    let n = gradient.len();
    let directions: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            (0..n)
                .map(|i| math::sin((i + 2 * k) as f64 * 0.37) + 0.1)
                .collect()
        })
        .collect();
    let directional =
        conditional_nll_directional_derivative(&moved, &subject, &eta, &directions, integrator())
            .unwrap();
    for (d, direction) in directions.iter().enumerate() {
        let expected: f64 = gradient.iter().zip(direction).map(|(g, v)| g * v).sum();
        assert!(
            (directional[d] - expected).abs() < 1e-6 * (1.0 + expected.abs()),
            "direction {d}: {} vs {expected}",
            directional[d]
        );
    }
}

#[test]
fn the_eta_theta_cross_term_matches_a_finite_difference_of_the_eta_gradient() {
    let scenario = seizure_chain();
    let plan = &scenario.plan;
    let subject = seizure_subject(7);
    let (x, p, r) = joint_point(plan);
    let (_, eta) = at(plan, &x, p, r);
    let direction = vec![0.4, -0.7, 0.25];
    let cross = conditional_nll_eta_theta_fixed_cross_directional(
        plan,
        &subject,
        &eta,
        &direction,
        integrator(),
    )
    .unwrap();
    let h = 1e-5;
    let gradient_at = |sign: f64| {
        let coordinates: Vec<f64> = x[..p]
            .iter()
            .zip(&direction)
            .map(|(c, d)| c + sign * h * d)
            .collect();
        let moved = plan.with_fixed_log_coordinates(&coordinates).unwrap();
        conditional_nll_gradient(&moved, &subject, &eta, integrator())
            .unwrap()
            .1
    };
    let (plus, minus) = (gradient_at(1.0), gradient_at(-1.0));
    for k in 0..eta.len() {
        let fd = (plus[k] - minus[k]) / (2.0 * h);
        assert!(
            (fd - cross[k]).abs() < 1e-5 * (1.0 + fd.abs()),
            "cross[{k}] fd {fd} ad {}",
            cross[k]
        );
    }
}
