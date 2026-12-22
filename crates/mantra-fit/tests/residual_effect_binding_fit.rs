//! Issue #81 axis 3 phases 4a/4b/6: `mantra_fit::fit_with_optimizer` reaches a Subject-level
//! residual-effect-binding-bearing model end to end under every `OptimizerKind` (`Rtr` in phase
//! 4a; the rest in phase 6). For three optimizers (`NaturalGradient`/`Fisher`/`Rbfgs`), lifting the
//! guard also required a real fix in `mantra-information` (`subject_linearization`/
//! `weighted_jacobian_decomposition` were reading the declared base residual scale instead of
//! resolving the binding at each subject's own eta — discovered by audit before landing any
//! guard-lift, not by a failing test after the fact). `JointSimultaneous`'s combination with a
//! fitted `population_mixture` is checked separately in `residual_effect_binding_joint_simultaneous_mixture.rs`.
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

    // A population search, polished by `rtr` from its best basin: its convergence is the polish's.
    let gage_config = mantra_fit::global_search::polished_probe_config(
        OptimizerKind::Gage,
        &model,
        &default_config,
    );
    let cma_config = mantra_fit::global_search::polished_probe_config(
        OptimizerKind::CmaEs,
        &model,
        &default_config,
    );
    let multistart_config = mantra_fit::global_search::polished_probe_config(
        OptimizerKind::Multistart,
        &model,
        &default_config,
    );
    let ess_config = mantra_fit::global_search::polished_probe_config(
        OptimizerKind::Ess,
        &model,
        &default_config,
    );

    let cases = [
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
        (OptimizerKind::JointSimultaneous, &default_config, true),
        (OptimizerKind::Gage, &gage_config, true),
        (OptimizerKind::CmaEs, &cma_config, true),
        (OptimizerKind::Multistart, &multistart_config, true),
        (OptimizerKind::Ess, &ess_config, true),
    ];
    OptimizerKind::require_accounted_for(
        &cases.map(|(optimizer, _, _)| optimizer),
        &[
            (
                OptimizerKind::FullFisherRaoTrustRegion,
                "its objective refuses residual-effect bindings (issue #305)",
            ),
            (
                OptimizerKind::IterativeTwoStage,
                "a recovery stage whose result is a stage result, not a marginal fit (issue #307)",
            ),
            (
                OptimizerKind::Saem,
                "a reference stage whose result is a stage result, not a marginal fit (issue #54)",
            ),
            (
                OptimizerKind::ImportanceSampling,
                "an evaluation that refuses residual-effect bindings (issue #54)",
            ),
            (
                OptimizerKind::ImportanceEm,
                "an EM stage whose shared M-step refuses residual-effect bindings (issue #304)",
            ),
            (
                OptimizerKind::Variational,
                "a variational stage: its result is a bound's point, not a marginal fit (issue #55)",
            ),
            (
                OptimizerKind::Nuts,
                "a posterior sampler whose target refuses residual-effect bindings (issue #304)",
            ),
            (
                OptimizerKind::MetropolisGibbs,
                "a posterior sampler whose target refuses residual-effect bindings (issue #304)",
            ),
            (
                OptimizerKind::Npag,
                "a stage whose result is a support distribution, not a marginal fit (issue #304)",
            ),
            (
                OptimizerKind::GroupLasso,
                "a penalized fit needs declared coefficient groups (issue #368): \
                 `tests/group_lasso_catalog.rs`",
            ),
        ],
    )
    .expect("every optimizer is covered");
    for (optimizer, config, require_converged) in cases {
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
