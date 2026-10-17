//! The intrinsic-Hessian comparator (`fit_rtr_intrinsic_experimental`) runs the same trust-region
//! fit as `fit_rtr` with the Hessian corrected by the metric's connection, so the two share their
//! stationary points; it declines what it does not support by name.

use super::support::*;
use crate::*;
use mantra_model::{EtaPredictorMode, LaplaceGradientBackend, RuntimePolicy};
use mantra_types::MantraError;

fn validation_message(result: mantra_types::Result<FitResult>) -> String {
    match result {
        Err(MantraError::Validation(message)) => message,
        other => panic!("expected a validation error, got {:?}", other.err()),
    }
}

/// The connection term is zero where the gradient is, so the intrinsic and pullback Hessians agree
/// at a stationary point and the two fits end at the same optimum. They differ on the way there.
#[test]
fn the_intrinsic_hessian_fit_ends_at_the_pullback_fits_optimum() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let intrinsic = fit_rtr_intrinsic_experimental(&model, &population, &policy, &config).unwrap();
    let pullback = fit_rtr(&model, &population, &policy, &config).unwrap();
    assert!(intrinsic.converged && pullback.converged);
    assert_eq!(
        intrinsic.optimizer,
        "riemannian_trust_region_intrinsic_hessian_experimental"
    );
    assert!(intrinsic
        .metric
        .starts_with("EXPERIMENTAL (issue #167, not production)"));
    assert!(
        (intrinsic.objective - pullback.objective).abs()
            <= 1e-6 * pullback.objective.abs().max(1.0),
        "{} vs {}",
        intrinsic.objective,
        pullback.objective
    );
    for (a, b) in intrinsic
        .model
        .parameters
        .iter()
        .zip(&pullback.model.parameters)
    {
        assert!(
            (a.value - b.value).abs() <= 1e-3 * b.value.abs().max(1e-3),
            "{}: {} vs {}",
            a.id.0,
            a.value,
            b.value
        );
    }
    // The fit improved on the start.
    let start = fit_rtr(
        &model,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 0,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(intrinsic.objective < start.objective - 1e-3);
}

#[test]
fn the_intrinsic_hessian_fit_declines_what_it_does_not_support_by_name() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let config = FitConfig::default();

    // A fixed-effect metric other than the default has nothing to act on here.
    let metric = FitConfig {
        fixed_effect_metric: FixedEffectMetric::EtaZeroExpected,
        ..FitConfig::default()
    };
    let message = validation_message(fit_rtr_intrinsic_experimental(
        &model,
        &population,
        &RuntimePolicy::default(),
        &metric,
    ));
    assert!(
        message.starts_with("fixed_effect_metric = EtaZeroExpected has no effect under fit_rtr_intrinsic_experimental"),
        "{message}"
    );

    let predictor = RuntimePolicy {
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    assert!(validation_message(fit_rtr_intrinsic_experimental(
        &model,
        &population,
        &predictor,
        &config
    ))
    .starts_with("fit_rtr_intrinsic_experimental (issue #167) does not support eta_predictor"));

    let adjoint = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    assert_eq!(
        validation_message(fit_rtr_intrinsic_experimental(
            &model,
            &population,
            &adjoint,
            &config
        )),
        "fit_rtr_intrinsic_experimental (issue #167) only supports a closure gradient backend \
         (auto or full_implicit_closure)"
    );
}
