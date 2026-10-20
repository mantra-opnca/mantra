//! Issue #82, stage 7c: the joint `[fixed_log; residual; eta]` derivatives of a hidden-Markov
//! objective, through order 4 and the Hessian-vector jet, are exact.
//!
//! Every tensor is checked against finite differences of the next lower order of the production
//! objective itself, and the low orders against the joint gradient/Hessian.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::SubjectEvents;
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_higher_order_derivatives,
    conditional_nll_joint_third_order_derivatives,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

const ETA: [f64; 3] = [0.15, -0.10, 0.20];

fn test_subject() -> SubjectEvents {
    subject(&[
        ("observation", 2.0),
        ("observation", 0.0),
        ("missing_observation", 0.0),
        ("observation", 3.0),
        ("observation", 5.0),
        ("observation", 4.0),
    ])
}

fn coordinates(plan: &ExecutableModelPlan) -> (Vec<f64>, Vec<f64>) {
    let fixed = plan
        .fixed_parameter_values()
        .iter()
        .map(|(_, v)| math::ln(*v))
        .collect();
    // Every residual here is a `real` logit or shift, on the identity chart.
    let residual = plan
        .residual_parameter_values()
        .iter()
        .map(|(_, v)| *v)
        .collect();
    (fixed, residual)
}

/// The plan at joint coordinate `x = [fixed_log; residual; eta]`, and its eta.
fn at(plan: &ExecutableModelPlan, x: &[f64]) -> (ExecutableModelPlan, Vec<f64>) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let moved = plan
        .with_fixed_log_coordinates(&x[..p])
        .unwrap()
        .with_residual_log_coordinates(&x[p..p + r])
        .unwrap();
    (moved, x[p + r..].to_vec())
}

fn base_point(plan: &ExecutableModelPlan) -> Vec<f64> {
    let (fixed, residual) = coordinates(plan);
    let mut x = fixed;
    x.extend(residual);
    x.extend(ETA);
    x
}

fn objective(plan: &ExecutableModelPlan, subject: &SubjectEvents, x: &[f64]) -> f64 {
    let (moved, eta) = at(plan, x);
    conditional_nll(&moved, subject, &eta, solver()).unwrap()
}

fn joint(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    x: &[f64],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let (moved, eta) = at(plan, x);
    conditional_nll_joint_gradient_hessian(&moved, subject, &eta, solver()).unwrap()
}

#[test]
fn the_joint_gradient_and_hessian_match_finite_differences_over_every_coordinate() {
    let subject = test_subject();
    for scenario in scenarios() {
        let plan = &scenario.plan;
        let x = base_point(plan);
        let n = x.len();
        let (value, gradient, hessian) = joint(plan, &subject, &x);
        assert!((value - objective(plan, &subject, &x)).abs() < 1e-12 * (1.0 + value.abs()));
        let shifted = |i: usize, hi: f64, j: usize, hj: f64| {
            let mut y = x.clone();
            y[i] += hi;
            y[j] += hj;
            objective(plan, &subject, &y)
        };
        let h = 1e-5;
        for i in 0..n {
            let fd = (shifted(i, h, i, 0.0) - shifted(i, -h, i, 0.0)) / (2.0 * h);
            assert!(
                (fd - gradient[i]).abs() < 2e-6 * (1.0 + fd.abs()),
                "{} gradient[{i}] fd {fd} ad {}",
                scenario.name,
                gradient[i]
            );
        }
        let h = 1e-4;
        for i in 0..n {
            for j in 0..=i {
                let fd = (shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h)
                    + shifted(i, -h, j, -h))
                    / (4.0 * h * h);
                assert!(
                    (fd - hessian[i][j]).abs() < 2e-4 * (1.0 + fd.abs()),
                    "{} hessian[{i}][{j}] fd {fd} ad {}",
                    scenario.name,
                    hessian[i][j]
                );
            }
        }
    }
}

#[test]
fn orders_three_and_four_match_finite_differences_of_the_next_lower_order() {
    let subject = test_subject();
    let scenario = two_state();
    let plan = &scenario.plan;
    let x = base_point(plan);
    let n = x.len();
    let dual_at = |y: &[f64]| {
        let (moved, eta) = at(plan, y);
        conditional_nll_joint_higher_order_derivatives(
            &moved,
            &subject,
            &eta,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    };
    let base = dual_at(&x);
    // Low orders agree with the joint gradient/Hessian wherever the eta prior does not enter.
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let (_, gradient, hessian) = joint(plan, &subject, &x);
    for i in 0..p + r {
        assert!((base.d1[i] - gradient[i]).abs() < 1e-10 * (1.0 + gradient[i].abs()));
    }
    for i in 0..n {
        for j in 0..p + r {
            assert!(
                (base.d2[i][j] - hessian[i][j]).abs() < 1e-9 * (1.0 + hessian[i][j].abs()),
                "d2[{i}][{j}]"
            );
        }
    }
    let third_only = {
        let (moved, eta) = at(plan, &x);
        conditional_nll_joint_third_order_derivatives(
            &moved,
            &subject,
            &eta,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    };
    // Third order: central difference of the AD Hessian. Fourth order: a five-point stencil of the
    // AD third-order tensor at a larger step (some third derivatives here are in the thousands, so a
    // tiny step is dominated by rounding, not truncation).
    let h3 = 1e-5;
    let h4 = 2e-3;
    for l in 0..n {
        let bump = |step: f64| {
            let mut y = x.clone();
            y[l] += step;
            dual_at(&y)
        };
        let (plus, minus) = (bump(h3), bump(-h3));
        let (p1, m1, p2, m2) = (bump(h4), bump(-h4), bump(2.0 * h4), bump(-2.0 * h4));
        for i in 0..n {
            for j in 0..n {
                let fd = (plus.d2[i][j] - minus.d2[i][j]) / (2.0 * h3);
                assert!(
                    (fd - base.d3[[i, j, l]]).abs() < 1e-5 * (1.0 + fd.abs()),
                    "d3[{i},{j},{l}] fd {fd} ad {}",
                    base.d3[[i, j, l]]
                );
                assert!(
                    (third_only.d3[[i, j, l]] - base.d3[[i, j, l]]).abs()
                        < 1e-12 * (1.0 + base.d3[[i, j, l]].abs())
                );
                for k in 0..n {
                    let fd = (-p2.d3[[i, j, k]] + 8.0 * p1.d3[[i, j, k]] - 8.0 * m1.d3[[i, j, k]]
                        + m2.d3[[i, j, k]])
                        / (12.0 * h4);
                    assert!(
                        (fd - base.d4[[i, j, k, l]]).abs() < 1e-4 * (1.0 + fd.abs()),
                        "d4[{i},{j},{k},{l}] fd {fd} ad {}",
                        base.d4[[i, j, k, l]]
                    );
                }
            }
        }
    }
}

#[test]
fn the_hessian_vector_jet_contracts_the_hessian_against_the_direction() {
    let subject = test_subject();
    for scenario in scenarios() {
        let plan = &scenario.plan;
        let x = base_point(plan);
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_ids().len();
        let q = ETA.len();
        let direction: Vec<f64> = (0..p + r).map(|i| 0.3 - 0.11 * i as f64).collect();
        let (moved, eta) = at(plan, &x);
        let jet =
            conditional_nll_joint_hessian_vector_jet(&moved, &subject, &eta, &direction, solver())
                .unwrap();
        let (_, _, hessian) = joint(plan, &subject, &x);
        let t = p + r + q;
        for i in 0..q {
            let contracted: f64 = (0..p + r)
                .map(|a| direction[a] * hessian[p + r + i][a])
                .sum();
            assert!(
                (jet.d2[p + r + i][t] - contracted).abs() < 1e-9 * (1.0 + contracted.abs()),
                "{} jet d2[eta {i}][t] {} vs {contracted}",
                scenario.name,
                jet.d2[p + r + i][t]
            );
        }
    }
}
