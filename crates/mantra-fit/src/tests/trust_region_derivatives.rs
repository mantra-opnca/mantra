//! The gradient and Hessian the trust-region fitters build their model from, under each marginal
//! approximation, against differences of the objective itself and against each other:
//! the dense Hessian, the same Hessian with mode sensitivities, and the matrix-free action.

use super::support::*;
use crate::rtr::{full_gradient_and_hessian, full_gradient_and_hessian_action};
use crate::*;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{LaplaceGradientBackend, MarginalApproximation, RuntimePolicy};
use mantra_types::MantraError;

fn approximations() -> [MarginalApproximation; 2] {
    [
        MarginalApproximation::LaplaceContinuous,
        MarginalApproximation::from_nodes(3).unwrap(),
    ]
}

fn objective_at(
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    point: &[f64],
) -> f64 {
    let model = apply_coordinates(&perturbed_initial_model(), &base.with_vec(point)).unwrap();
    mantra_engine::evaluate_population_with_approximation(
        &model,
        &truth_population(),
        &RuntimePolicy::default(),
        approximation,
        None,
        None,
    )
    .unwrap()
    .objective_value()
    .unwrap()
}

fn derivatives_at(
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    point: &[f64],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    full_gradient_and_hessian(
        &perturbed_initial_model(),
        &truth_population(),
        &RuntimePolicy::default(),
        approximation,
        &base.with_vec(point),
        None,
        None,
    )
    .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64, scale: f64) -> bool {
    (a - b).abs() <= tolerance * scale.max(1.0)
}

/// Gradient against central differences of the objective, and Hessian against central differences
/// of the gradient (so neither check uses the code that assembles the Hessian), for the Laplace
/// objective and for the adaptive Gauss-Hermite one; the two objectives differ at this point, and
/// so do their derivatives.
#[test]
fn the_dense_gradient_and_hessian_differentiate_the_objective_they_are_asked_for() {
    let base = read_coordinates(&perturbed_initial_model()).unwrap();
    let point = base.to_vec();
    let mut gradients = Vec::new();
    for approximation in approximations() {
        let (gradient, hessian) = derivatives_at(approximation, &base, &point);
        let n = point.len();
        assert_eq!(gradient.len(), n);
        assert_eq!(hessian.len(), n);
        let step = 1e-5;
        for j in 0..n {
            let shifted = |direction: f64| {
                let mut moved = point.clone();
                moved[j] += direction * step;
                moved
            };
            let (up, down) = (shifted(1.0), shifted(-1.0));
            let fd_gradient = (objective_at(approximation, &base, &up)
                - objective_at(approximation, &base, &down))
                / (2.0 * step);
            assert!(
                close(gradient[j], fd_gradient, 1e-5, gradient[j].abs()),
                "{approximation:?} gradient[{j}]: {} vs {fd_gradient}",
                gradient[j]
            );
            let (g_up, _) = derivatives_at(approximation, &base, &up);
            let (g_down, _) = derivatives_at(approximation, &base, &down);
            for i in 0..n {
                let fd_hessian = (g_up[i] - g_down[i]) / (2.0 * step);
                assert!(
                    close(hessian[i][j], fd_hessian, 1e-4, hessian[i][j].abs()),
                    "{approximation:?} hessian[{i}][{j}]: {} vs {fd_hessian}",
                    hessian[i][j]
                );
                assert!(close(
                    hessian[i][j],
                    hessian[j][i],
                    1e-8,
                    hessian[i][j].abs()
                ));
            }
        }
        gradients.push(gradient);
    }
    let largest = gradients[0]
        .iter()
        .zip(&gradients[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(largest > 1e-6, "the objectives differ here: {largest}");
}

/// The variant that also returns the mode sensitivities is the same closure evaluation: it gives
/// the same gradient and Hessian bit for bit, plus one record, under either approximation.
#[test]
fn the_derivatives_with_sensitivities_are_the_same_derivatives_plus_a_record() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let base = read_coordinates(&model).unwrap();
    for approximation in approximations() {
        let (gradient, hessian) = full_gradient_and_hessian(
            &model,
            &population,
            &policy,
            approximation,
            &base,
            None,
            None,
        )
        .unwrap();
        let (with_gradient, with_hessian, record) =
            crate::rtr::full_gradient_and_hessian_with_sensitivities(
                &model,
                &population,
                &policy,
                approximation,
                &base,
                None,
                None,
            )
            .unwrap();
        assert_eq!(with_gradient, gradient, "{approximation:?}");
        assert_eq!(with_hessian, hessian, "{approximation:?}");
        match record {
            SensitivityRecord::Single(map) => assert_eq!(map.len(), ETAS.len()),
            SensitivityRecord::Mixture { .. } => panic!("a plain plan has a single record"),
        }
    }
}

/// The dense action is the Hessian as a matrix; the matrix-free one, which never forms it, agrees
/// with it on any direction. The adaptive objective has only the dense one and says so.
#[test]
fn the_hessian_action_is_the_dense_hessian_or_its_matrix_free_equivalent() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let base = read_coordinates(&model).unwrap();
    let laplace = MarginalApproximation::LaplaceContinuous;
    let dense_policy = RuntimePolicy::default();
    let (gradient, hessian) = full_gradient_and_hessian(
        &model,
        &population,
        &dense_policy,
        laplace,
        &base,
        None,
        None,
    )
    .unwrap();
    let (dense_gradient, dense_action) = full_gradient_and_hessian_action(
        &model,
        &population,
        &dense_policy,
        laplace,
        &base,
        None,
        None,
    )
    .unwrap();
    assert_eq!(dense_gradient, gradient);
    assert_eq!(dense_action.dimension(), gradient.len());
    let direction: Vec<f64> = (0..gradient.len())
        .map(|i| 0.3 + 0.2 * i as f64 - 0.5 * (i % 2) as f64)
        .collect();
    let by_hand: Vec<f64> = hessian
        .iter()
        .map(|row| row.iter().zip(&direction).map(|(h, v)| h * v).sum())
        .collect();
    let applied = dense_action.apply(&direction).unwrap();
    for (a, b) in applied.iter().zip(&by_hand) {
        assert!(close(*a, *b, 1e-12, b.abs()));
    }

    let adjoint_policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let (adjoint_gradient, free_action) = full_gradient_and_hessian_action(
        &model,
        &population,
        &adjoint_policy,
        laplace,
        &base,
        None,
        None,
    )
    .unwrap();
    for (a, b) in adjoint_gradient.iter().zip(&gradient) {
        assert!(close(*a, *b, 1e-6, b.abs()), "{a} vs {b}");
    }
    assert_eq!(free_action.dimension(), gradient.len());
    let free = free_action.apply(&direction).unwrap();
    for (a, b) in free.iter().zip(&by_hand) {
        assert!(close(*a, *b, 1e-5, b.abs()), "{a} vs {b}");
    }

    // The adaptive objective has the dense exact Hessian only.
    let adaptive = MarginalApproximation::from_nodes(3).unwrap();
    match full_gradient_and_hessian_action(
        &model,
        &population,
        &adjoint_policy,
        adaptive,
        &base,
        None,
        None,
    ) {
        Err(MantraError::Unsupported(message)) => assert!(
            message
                .starts_with("the matrix-free implicit-adjoint Hessian action is the Laplace one"),
            "{message}"
        ),
        other => panic!("expected the refusal, got {:?}", other.err()),
    }
    let (_, adaptive_action) = full_gradient_and_hessian_action(
        &model,
        &population,
        &dense_policy,
        adaptive,
        &base,
        None,
        None,
    )
    .unwrap();
    assert_eq!(adaptive_action.dimension(), gradient.len());
}
