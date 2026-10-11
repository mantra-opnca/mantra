//! Issue #280: the Omega-coordinate derivatives of the Laplace objective as Omega goes singular.
//!
//! The closure used to reach them through `Omega^-1` and `Omega^-1 J Omega^-1`, and its gradient
//! in the Omega log-Cholesky coordinates disagreed with a finite difference of the objective by
//! an error that grew as `1 / lambda_min^2`: about `1e-5` down to a smallest eigenvalue of `1e-8`,
//! `2e-2` at `1e-10` and `1.6e3` at `1e-12` on this fixture, with the matrix-free Hessian action
//! off by `6.5e7` there. It now works in the basis where Omega is the identity
//! (`mantra_information`'s `whitened_eta`), and both agree with finite differences to the
//! differences' own accuracy at every pivot below.

use super::support::*;
use crate::*;
use mantra_engine::evaluate_population;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{LaplaceGradientBackend, MarginalApproximation, RuntimePolicy};

const BACKENDS: [LaplaceGradientBackend; 2] = [
    LaplaceGradientBackend::FullImplicitClosure,
    LaplaceGradientBackend::ImplicitAdjoint,
];

/// The second Cholesky pivot of Omega, from an ordinary one down to a smallest eigenvalue of
/// about `1e-12`. One decade further `mantra_model::cholesky`'s absolute pivot threshold refuses
/// the matrix (issue #278).
fn pivots() -> impl Iterator<Item = f64> {
    (1..=6).map(|exponent| 10f64.powi(-exponent))
}

/// An Omega whose second Cholesky pivot is `pivot`, at fixed effects and a residual scale away
/// from the generating ones so that no gradient component is near zero.
fn collapsing_model(pivot: f64) -> mantra_model::ExecutableModelPlan {
    let l = [[0.3, 0.0], [0.05, pivot]];
    let omega = [
        [l[0][0] * l[0][0], l[0][0] * l[1][0]],
        [l[0][0] * l[1][0], l[1][0] * l[1][0] + l[1][1] * l[1][1]],
    ];
    iv_model(3.6, 22.0, omega, 0.15)
}

fn policy_for(backend: LaplaceGradientBackend) -> RuntimePolicy {
    RuntimePolicy {
        laplace_gradient_backend: backend,
        ..RuntimePolicy::default()
    }
}

/// The gradient in every chart coordinate against a central difference of the cold population
/// objective. The difference is good to about `1e-7` of the gradient's largest component here
/// (step `1e-4`, objective noise from the conditional modes), which the bound leaves a factor of
/// ten above; the old closure missed it by `4e-5` at a pivot of `1e-5` and by `3` at `1e-6`.
#[test]
fn omega_gradient_matches_finite_differences_as_omega_goes_singular() {
    let people = truth_population();
    let approximation = MarginalApproximation::LaplaceContinuous;
    for backend in BACKENDS {
        let policy = policy_for(backend);
        for pivot in pivots() {
            let model = collapsing_model(pivot);
            let base = read_coordinates(&model).unwrap();
            let x = base.to_vec();
            let analytic =
                full_gradient(&model, &people, &policy, approximation, &base, None, None)
                    .unwrap()
                    .to_vec();
            let objective = |v: &[f64]| {
                let moved = apply_coordinates(&model, &base.with_vec(v)).unwrap();
                evaluate_population(&moved, &people, &policy)
                    .unwrap()
                    .objective
                    .unwrap()
            };
            let h = 1e-4;
            let finite: Vec<f64> = (0..x.len())
                .map(|j| {
                    let (mut a, mut b) = (x.clone(), x.clone());
                    a[j] += h;
                    b[j] -= h;
                    (objective(&a) - objective(&b)) / (2.0 * h)
                })
                .collect();
            let scale = finite.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for j in 0..x.len() {
                assert!(
                    (analytic[j] - finite[j]).abs() <= 2e-6 * scale,
                    "{backend:?}, pivot {pivot:.0e}, coordinate {j}: analytic {} against finite \
                     difference {} (gradient scale {scale})",
                    analytic[j],
                    finite[j]
                );
            }
        }
    }
}

/// The Hessian action on every coordinate axis (the dense exact Hessian, and the matrix-free
/// operator of the adjoint backend) against a central difference of the backend's own gradient.
/// The step is `1e-3`: the gradient carries the conditional modes' residual, about `1e-5` once
/// Omega is nearly singular, and a smaller step divides by it. The difference's truncation error
/// is then `3e-5` of the Hessian's largest entry at every pivot, a third of the bound.
#[test]
fn omega_hessian_action_matches_finite_differences_as_omega_goes_singular() {
    let people = truth_population();
    let approximation = MarginalApproximation::LaplaceContinuous;
    for backend in BACKENDS {
        let policy = policy_for(backend);
        for pivot in pivots() {
            let model = collapsing_model(pivot);
            let base = read_coordinates(&model).unwrap();
            let x = base.to_vec();
            let (_, action) = crate::rtr::full_gradient_and_hessian_action(
                &model,
                &people,
                &policy,
                approximation,
                &base,
                None,
                None,
            )
            .unwrap();
            let gradient_at = |v: &[f64]| {
                let moved = apply_coordinates(&model, &base.with_vec(v)).unwrap();
                let at = read_coordinates(&moved).unwrap();
                full_gradient(&moved, &people, &policy, approximation, &at, None, None)
                    .unwrap()
                    .to_vec()
            };
            let h = 1e-3;
            let mut columns = Vec::new();
            for j in 0..x.len() {
                let mut axis = vec![0.0; x.len()];
                axis[j] = 1.0;
                let (mut a, mut b) = (x.clone(), x.clone());
                a[j] += h;
                b[j] -= h;
                let (plus, minus) = (gradient_at(&a), gradient_at(&b));
                let finite: Vec<f64> = (0..x.len())
                    .map(|i| (plus[i] - minus[i]) / (2.0 * h))
                    .collect();
                columns.push((action.apply(&axis).unwrap(), finite));
            }
            let scale = columns
                .iter()
                .flat_map(|(_, finite)| finite)
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            for (j, (column, finite)) in columns.iter().enumerate() {
                for i in 0..x.len() {
                    assert!(
                        (column[i] - finite[i]).abs() <= 1e-4 * scale,
                        "{backend:?}, pivot {pivot:.0e}, entry ({i}, {j}): action {} against \
                         finite difference {} (Hessian scale {scale})",
                        column[i],
                        finite[i]
                    );
                }
            }
        }
    }
}

/// The adaptive Gauss-Hermite objective's gradient against a central difference of that
/// objective, for both grid factors. Its closure builds the grid and differentiates it in the
/// basis where Omega is the identity too; in the eta basis it missed the difference by `1.5e-3`
/// at a pivot of `1e-5` and by `8.3` at `1e-6` (the transposed factor by `0.77`), on a gradient
/// whose largest component is `5.3e2`.
#[test]
fn adaptive_quadrature_gradient_matches_finite_differences_as_omega_goes_singular() {
    let people = truth_population();
    let policy = RuntimePolicy::default();
    for factor in [
        mantra_model::GridFactor::LowerCholeskyOfInverse,
        mantra_model::GridFactor::InverseTransposeCholesky,
    ] {
        let approximation =
            MarginalApproximation::from_spec(mantra_model::AgqSpec::new(3, factor)).unwrap();
        for pivot in pivots() {
            let model = collapsing_model(pivot);
            let base = read_coordinates(&model).unwrap();
            let x = base.to_vec();
            let analytic =
                full_gradient(&model, &people, &policy, approximation, &base, None, None)
                    .unwrap()
                    .to_vec();
            let objective = |v: &[f64]| {
                let moved = apply_coordinates(&model, &base.with_vec(v)).unwrap();
                mantra_engine::agq::evaluate_population_with_approximation(
                    &moved,
                    &people,
                    &policy,
                    approximation,
                    None,
                    None,
                )
                .unwrap()
                .objective
                .unwrap()
            };
            let h = 1e-4;
            let finite: Vec<f64> = (0..x.len())
                .map(|j| {
                    let (mut a, mut b) = (x.clone(), x.clone());
                    a[j] += h;
                    b[j] -= h;
                    (objective(&a) - objective(&b)) / (2.0 * h)
                })
                .collect();
            let scale = finite.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for j in 0..x.len() {
                assert!(
                    (analytic[j] - finite[j]).abs() <= 2e-6 * scale,
                    "{factor:?}, pivot {pivot:.0e}, coordinate {j}: analytic {} against finite \
                     difference {} (gradient scale {scale})",
                    analytic[j],
                    finite[j]
                );
            }
        }
    }
}
