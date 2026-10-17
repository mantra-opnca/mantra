//! The gradient every first-order fitter reads (`full_gradient` and the variant that also returns
//! the mode sensitivities), under each marginal approximation and each gradient backend, against
//! central differences of the objective and against the other providers.

use super::support::*;
use crate::*;
use mantra_model::{LaplaceGradientBackend, MarginalApproximation, RuntimePolicy};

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

fn central_difference_gradient(
    approximation: MarginalApproximation,
    base: &JointCoordinates,
) -> Vec<f64> {
    let point = base.to_vec();
    let step = 1e-5;
    (0..point.len())
        .map(|j| {
            let mut up = point.clone();
            up[j] += step;
            let mut down = point.clone();
            down[j] -= step;
            (objective_at(approximation, base, &up) - objective_at(approximation, base, &down))
                / (2.0 * step)
        })
        .collect()
}

fn assert_vectors_agree(label: &str, got: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len(), "{label}");
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.0),
            "{label}[{index}]: {a} vs {b}"
        );
    }
}

/// Every provider returns the gradient of the objective it is asked about: the closure's, the
/// implicit adjoint's and, with the sensitivities, the closure's again; for the adaptive objective
/// the closure only. The adaptive gradient is not the Laplace one.
#[test]
fn each_gradient_provider_differentiates_the_objective_it_is_asked_for() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let base = read_coordinates(&model).unwrap();
    let laplace = MarginalApproximation::LaplaceContinuous;
    let adaptive = MarginalApproximation::from_nodes(3).unwrap();
    let closure = RuntimePolicy::default();
    let adjoint = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };

    let laplace_reference = central_difference_gradient(laplace, &base);
    let adaptive_reference = central_difference_gradient(adaptive, &base);
    let by_closure = full_gradient(&model, &population, &closure, laplace, &base, None, None)
        .unwrap()
        .to_vec();
    assert_vectors_agree("closure", &by_closure, &laplace_reference, 1e-5);
    let by_adjoint = full_gradient(&model, &population, &adjoint, laplace, &base, None, None)
        .unwrap()
        .to_vec();
    assert_vectors_agree("adjoint", &by_adjoint, &laplace_reference, 1e-5);
    let by_adaptive = full_gradient(&model, &population, &closure, adaptive, &base, None, None)
        .unwrap()
        .to_vec();
    assert_vectors_agree("adaptive", &by_adaptive, &adaptive_reference, 1e-5);
    let apart = by_adaptive
        .iter()
        .zip(&by_closure)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        apart > 1e-6,
        "the two objectives' gradients differ: {apart}"
    );

    for (approximation, reference, label) in [
        (laplace, &laplace_reference, "laplace with sensitivities"),
        (adaptive, &adaptive_reference, "adaptive with sensitivities"),
    ] {
        let (gradient, record) = full_gradient_with_sensitivities(
            &model,
            &population,
            &closure,
            approximation,
            &base,
            None,
            None,
        )
        .unwrap();
        assert_vectors_agree(label, &gradient.to_vec(), reference, 1e-5);
        match record {
            SensitivityRecord::Single(map) => assert_eq!(map.len(), ETAS.len(), "{label}"),
            SensitivityRecord::Mixture { .. } => panic!("{label}: a plain plan has one record"),
        }
    }
}

/// The closure is cached by point and approximation: asking again at the same point returns the
/// same gradient and Hessian, and asking at another point, or under another approximation, never
/// returns the cached one.
#[test]
fn the_cached_closure_is_never_returned_for_another_point_or_approximation() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let base = read_coordinates(&model).unwrap();
    let laplace = MarginalApproximation::LaplaceContinuous;
    let adaptive = MarginalApproximation::from_nodes(3).unwrap();
    let ask = |approximation, base: &JointCoordinates| {
        let candidate = apply_coordinates(&model, base).unwrap();
        let (gradient, information) =
            evaluate_cached_closure(&candidate, &population, &policy, approximation, base, None)
                .unwrap();
        (gradient.gradient.values, information.information.values)
    };
    let first = ask(laplace, &base);
    assert_eq!(ask(laplace, &base), first);
    let adaptive_result = ask(adaptive, &base);
    assert_ne!(adaptive_result.0, first.0);
    // Back at the Laplace point the Laplace result, not the adaptive one.
    assert_eq!(ask(laplace, &base), first);
    let mut moved = base.to_vec();
    moved[0] += 0.05;
    let elsewhere = ask(laplace, &base.with_vec(&moved));
    assert_ne!(elsewhere.0, first.0);
    assert_eq!(ask(laplace, &base), first);
}
