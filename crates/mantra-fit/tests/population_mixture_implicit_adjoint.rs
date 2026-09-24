//! Issue #175: `population_mixture` fitting under the `ImplicitAdjoint` gradient backend
//! (`policy.laplace_gradient_backend = LaplaceGradientBackend::ImplicitAdjoint`), previously
//! rejected for every optimizer — `full_gradient` now dispatches a mixture plan to
//! `population_mixture_laplace_nll_implicit_adjoint_gradient_cached` (gradient-only, cross-checked
//! against the dense `FullImplicitClosure` mixture gradient in `mixture_information.rs`'s own
//! tests) for `Bfgs`/`Lbfgs`, which need only a gradient; `Rtr` additionally needs curvature, now
//! supplied by `PopulationMixtureLaplaceHessianVectorOperator` (`mixture_hessian_vector.rs`'s own
//! Louis'-identity rank-K matrix-free operator, cross-checked against the same dense closure's
//! Hessian in `rtr.rs`'s own inline tests).

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{EtaPredictorMode, LaplaceGradientBackend, RuntimePolicy};
use serde_json::json;
use support::{fixed_value, two_class_mixture_model, CL_FAST, CL_SLOW};

fn implicit_adjoint_policy() -> RuntimePolicy {
    RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    }
}

/// `Lbfgs` + `ImplicitAdjoint` separates `CL_SLOW`/`CL_FAST` from a slightly asymmetric start —
/// same rationale/offset as `population_mixture_recovery_lbfgs`'s own `FullImplicitClosure` test.
#[test]
fn population_mixture_recovery_lbfgs_implicit_adjoint() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let slow_start = midpoint - 0.2;
    let fast_start = midpoint + 0.2;
    let initial = two_class_mixture_model(
        slow_start,
        fast_start,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = implicit_adjoint_policy();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &initial,
        &population,
        &policy,
        &config,
    )
    .expect("the fit runs");
    let cl_slow = fixed_value(&result, "CL_SLOW");
    let cl_fast = fixed_value(&result, "CL_FAST");
    let (low, high) = (cl_slow.min(cl_fast), cl_slow.max(cl_fast));

    assert!(
        (low - CL_SLOW).abs() < 0.5 * (slow_start - CL_SLOW).abs(),
        "the lower class-typical clearance should move materially closer to {CL_SLOW}: started at \
{slow_start}, fitted to {low}"
    );
    assert!(
        (high - CL_FAST).abs() < 0.5 * (fast_start - CL_FAST).abs(),
        "the higher class-typical clearance should move materially closer to {CL_FAST}: started \
at {fast_start}, fitted to {high}"
    );
}

/// `Lbfgs` + `ImplicitAdjoint` + `MixtureWeights::Fit`: recovers the unbalanced 0.3/0.7 split,
/// exercising the adjoint backend's own weight-block gradient end to end.
#[test]
fn population_mixture_recovery_weights_lbfgs_implicit_adjoint() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let population = support::truth_population(3);
    let policy = implicit_adjoint_policy();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &initial,
        &population,
        &policy,
        &config,
    )
    .expect("the fit runs");
    let fitted_mixture = result
        .model
        .population_mixture
        .as_ref()
        .expect("fitted model keeps its population_mixture");
    let weights = fitted_mixture.weights.values();
    let (w_slow, w_fast) = (weights[0], weights[1]);

    let true_w_slow = 0.3_f64;
    assert!(
        (w_slow - true_w_slow).abs() < 0.5 * (0.5 - true_w_slow).abs(),
        "w_slow should move materially closer to {true_w_slow}: fitted to {w_slow}"
    );
    assert!(
        (w_slow + w_fast - 1.0).abs() < 1e-6,
        "weights must still sum to 1: w_slow={w_slow}, w_fast={w_fast}"
    );
}

/// `Rtr` + `ImplicitAdjoint` separates `CL_SLOW`/`CL_FAST` from the exact shared midpoint, just
/// like `population_mixture_recovery_rtr`'s own `FullImplicitClosure` test — the new
/// `PopulationMixtureLaplaceHessianVectorOperator` computes the *same* exact Hessian the dense
/// closure does (cross-checked directly in `rtr.rs`'s own
/// `mixture_matrix_free_hessian_action_matches_dense_hessian_action_fixed_weights` test), so it
/// escapes the same saddle via the same negative-curvature mechanism, not a different one.
#[test]
fn population_mixture_recovery_rtr_implicit_adjoint() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let initial = two_class_mixture_model(
        midpoint,
        midpoint,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = implicit_adjoint_policy();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .expect("the fit runs");
    let cl_slow = fixed_value(&result, "CL_SLOW");
    let cl_fast = fixed_value(&result, "CL_FAST");
    let (low, high) = (cl_slow.min(cl_fast), cl_slow.max(cl_fast));

    let initial_error = (midpoint - CL_SLOW).abs();
    assert!(
        (low - CL_SLOW).abs() < 0.5 * initial_error,
        "the lower class-typical clearance should move materially closer to {CL_SLOW}: started at \
{midpoint}, fitted to {low}"
    );
    assert!(
        (high - CL_FAST).abs() < 0.5 * initial_error,
        "the higher class-typical clearance should move materially closer to {CL_FAST}: started \
at {midpoint}, fitted to {high}"
    );
    assert!(
        (cl_slow - cl_fast).abs() > 2.0,
        "CL_SLOW ({cl_slow}) and CL_FAST ({cl_fast}) should separate materially"
    );
}

/// `Rtr` + `ImplicitAdjoint` + `MixtureWeights::Fit`: recovers the unbalanced 0.3/0.7 split, the
/// `Rtr` analogue of `population_mixture_recovery_weights_lbfgs_implicit_adjoint` — exercises the
/// weight block's small dense Hessian/theta-cross splice (`mixture_hessian_vector.rs`'s
/// `MixtureWeightHessianBlock`) inside the matrix-free operator, not just its gradient.
#[test]
fn population_mixture_recovery_weights_rtr_implicit_adjoint() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let population = support::truth_population(3);
    let policy = implicit_adjoint_policy();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .expect("the fit runs");
    let fitted_mixture = result
        .model
        .population_mixture
        .as_ref()
        .expect("fitted model keeps its population_mixture");
    let weights = fitted_mixture.weights.values();
    let (w_slow, w_fast) = (weights[0], weights[1]);

    let true_w_slow = 0.3_f64;
    assert!(
        (w_slow - true_w_slow).abs() < 0.5 * (0.5 - true_w_slow).abs(),
        "w_slow should move materially closer to {true_w_slow}: fitted to {w_slow}"
    );
    assert!(
        (w_slow + w_fast - 1.0).abs() < 1e-6,
        "weights must still sum to 1: w_slow={w_slow}, w_fast={w_fast}"
    );
}

/// `Rtr` still rejects `population_mixture` combined with a non-default `eta_predictor`, even
/// under the default `FullImplicitClosure` backend (where `eta_predictor` is otherwise supported
/// for a non-mixture plan) — neither the dense mixture closure nor the new `ImplicitAdjoint`
/// matrix-free operator has a warm-start sensitivity design that tracks the posterior class
/// weights `P_ik(theta)` shifting across outer iterations (see `fit_rtr`'s own guard comment).
/// `ImplicitAdjoint` + a non-default `eta_predictor` is rejected even more fundamentally, by
/// `validate_eta_predictor_backend` (issue #138), regardless of mixture — this test isolates the
/// mixture-specific guard by using the backend that check doesn't otherwise touch.
#[test]
fn rtr_still_rejects_population_mixture_with_nondefault_eta_predictor() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig::default();

    let error = fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .unwrap_err();
    assert!(
        matches!(&error, mantra_types::MantraError::Unsupported(m) if m.contains("issue #175")),
        "{error}"
    );
}

/// `Rtr` + `ImplicitAdjoint` + a non-default `eta_predictor` is rejected too, just by the more
/// general, non-mixture-specific `validate_eta_predictor_backend` guard (issue #138) rather than
/// `fit_rtr`'s own mixture guard — confirms the two checks compose rather than one masking a gap
/// in the other.
#[test]
fn rtr_still_rejects_population_mixture_implicit_adjoint_with_nondefault_eta_predictor() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig::default();

    let error = fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .unwrap_err();
    assert!(
        matches!(&error, mantra_types::MantraError::Validation(m) if m.contains("issue #138")),
        "{error}"
    );
}
