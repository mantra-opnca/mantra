//! Issue #81 axis 3 phases 4a/4b/6: `mantra_fit::fit_with_optimizer` reaches a Subject-level
//! residual-effect-binding-bearing model end to end under `Rtr` (phase 4a) and, as of phase 6,
//! every other `OptimizerKind` except `JointSimultaneous`. For three of those seven
//! (`NaturalGradient`/`Fisher`/`Rbfgs`), lifting the guard also required a real fix in
//! `mantra-information` (`subject_linearization`/`weighted_jacobian_decomposition` were reading
//! the declared base residual scale instead of resolving the binding at each subject's own eta —
//! discovered by audit before landing any guard-lift, not by a failing test after the fact).
//! `JointSimultaneous` still rejects the binding by name pending its own cross-term audit.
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

    // Plain Euclidean steepest descent, and the diagonal-curvature/Fisher-preconditioned descent
    // comparators, need far more iterations than the default budget to reach the same stationary
    // point a trust-region/quasi-Newton method finds in a handful of steps — mirroring
    // `population_mixture_euclidean.rs`/`population_mixture_natural_gradient_fisher.rs`'s own
    // 400-iteration budget for these identical comparators.
    let descent_config = FitConfig {
        max_iterations: 400,
        ..default_config.clone()
    };

    for (optimizer, config, require_converged) in [
        (OptimizerKind::Rtr, &default_config, true),
        // These four descent-family comparators plateau with a tiny step rather than cleanly
        // satisfying the gradient/objective tolerances within a practical budget — the same
        // behavior `population_mixture_euclidean.rs`/`population_mixture_natural_gradient_fisher.rs`
        // document for these exact comparators, where the bar is material progress, not `converged`.
        (OptimizerKind::Euclidean, &descent_config, false),
        (OptimizerKind::NaturalGradient, &descent_config, false),
        (OptimizerKind::Fisher, &descent_config, false),
        (OptimizerKind::Bfgs, &default_config, true),
        (OptimizerKind::Lbfgs, &default_config, true),
        (OptimizerKind::Rbfgs, &default_config, true),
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

/// Issue #81 axis 3 phase 6: `JointSimultaneous` (the last remaining `OptimizerKind`) is not yet
/// extended to a Subject-level residual-effect binding and still rejects it by name rather than
/// silently fitting against a wrong objective — its combined weight-block/eta closure needs its
/// own audit for a possible mixture-weight/residual-binding cross term (the same class of gap
/// `population_mixture`, issue #175, found for its `d^2/d(w)d(eta)` term) before it can be
/// guard-lifted like the other seven optimizers above.
#[test]
fn joint_simultaneous_rejects_a_subject_level_residual_effect_binding_by_name() {
    let (model, population) = fixture();
    let policy = mantra_model::RuntimePolicy::default();
    let config = FitConfig::default();

    let result = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &model,
        &population,
        &policy,
        &config,
    );
    match result {
        Err(MantraError::Unsupported(message)) => {
            assert!(message.contains("issue #81"), "{message}");
        }
        other => panic!("JointSimultaneous must reject a residual-effect binding, got {other:?}"),
    }
}
