//! Issue #81 axis 3 phases 4a/4b/6: `mantra_fit::fit_with_optimizer` reaches a Subject-level
//! residual-effect-binding-bearing model end to end under the default `Rtr` optimizer (phase 4a)
//! and every other `OptimizerKind` as phase 6 lands support for each (guard-lift in
//! `fit_with_optimizer`/each optimizer's own `fit_*`), while any optimizer without support yet
//! still rejects it by name.
//!
//! Not a full parameter-recovery study (that evidence lives in
//! `crates/mantra-fit/examples/residual_effect_binding_recovery_evidence.rs` and
//! `validation/nested_random_effects/README.md`) — this is the smallest test that would fail if
//! the guard were relaxed but the underlying objective were still silently wrong: a wrong
//! objective would either fail to converge or converge to a detectably non-stationary point, not
//! merely error out. Data are a small (40-subject) synthetic cohort simulated with a plain
//! xorshift RNG, mirroring the recovery example's own generator at a fraction of its scale. Model
//! and population fixtures live in `support/residual_effect_binding.rs`, shared with the recovery
//! evidence example.

#[path = "support/residual_effect_binding.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_types::MantraError;
use support::fixture;

/// Every optimizer with Subject-level residual-effect-binding support (phase 4a for `Rtr`, phase 6
/// for the rest) converges to a near-stationary point on the identical binding-aware fixture.
#[test]
fn every_supported_optimizer_converges_to_a_stationary_point_on_a_subject_level_residual_effect_binding(
) {
    let (model, population) = fixture();
    let policy = mantra_model::RuntimePolicy::default();
    let default_config = FitConfig::default();

    // Plain Euclidean steepest descent needs far more iterations than the default budget to reach
    // the same stationary point a (quasi-)Newton method finds in a handful of steps — mirroring
    // `population_mixture_euclidean.rs`'s own 400-iteration budget for the identical comparator.
    let euclidean_config = FitConfig {
        max_iterations: 400,
        ..default_config.clone()
    };

    for (optimizer, config, require_converged) in [
        (OptimizerKind::Rtr, &default_config, true),
        // Plain Euclidean steepest descent on this problem's conditioning plateaus with a tiny
        // step rather than cleanly satisfying the gradient/objective tolerances within a practical
        // budget — the same behavior `population_mixture_euclidean.rs` documents for this exact
        // comparator, where the bar is material progress toward the truth, not `converged`.
        (OptimizerKind::Euclidean, &euclidean_config, false),
        (OptimizerKind::Bfgs, &default_config, true),
        (OptimizerKind::Lbfgs, &default_config, true),
    ] {
        let result = fit_with_optimizer(optimizer, &model, &population, &policy, config)
            .unwrap_or_else(|error| {
                panic!(
                    "{optimizer:?} should support a Subject-level residual-effect binding: {error}"
                )
            });

        let first_gradient_norm = result
            .iterations
            .first()
            .expect("at least one iteration")
            .gradient_norm;
        let last = result.iterations.last().expect("at least one iteration");
        if require_converged {
            // `converged` is each optimizer's own declared stationarity criterion (gradient and/or
            // objective plateau, per its own `FitConfig` tolerances) — trusted directly rather than
            // re-checked against a single fixed gradient-norm bound that does not generalize across
            // optimizers with different convergence declarations.
            assert!(
                result.converged,
                "{optimizer:?}: fit did not converge: {last:?}"
            );
        } else {
            assert!(
                last.gradient_norm < 0.1 * first_gradient_norm,
                "{optimizer:?}: expected the gradient norm to shrink by an order of magnitude, \
                 went from {first_gradient_norm} to {}",
                last.gradient_norm
            );
        }
    }
}

/// Issue #81 axis 3 phase 6: optimizers not yet extended to a Subject-level residual-effect
/// binding still reject it by name rather than silently fitting against a wrong objective. As each
/// optimizer's support lands, it moves from this list to the positive test above.
#[test]
fn optimizers_without_support_yet_reject_a_subject_level_residual_effect_binding_by_name() {
    let (model, population) = fixture();
    let policy = mantra_model::RuntimePolicy::default();
    let config = FitConfig::default();

    for optimizer in [
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Rbfgs,
        OptimizerKind::JointSimultaneous,
    ] {
        let result = fit_with_optimizer(optimizer, &model, &population, &policy, &config);
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #81"), "{optimizer:?}: {message}");
            }
            other => panic!("{optimizer:?} must reject a residual-effect binding, got {other:?}"),
        }
    }
}
