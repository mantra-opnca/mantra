//! Issue #175: `population_mixture` fitting under `Bfgs`/`Lbfgs` with the `ImplicitAdjoint`
//! gradient backend (`policy.laplace_gradient_backend = LaplaceGradientBackend::ImplicitAdjoint`),
//! previously rejected — `full_gradient` now dispatches a mixture plan to
//! `population_mixture_laplace_nll_implicit_adjoint_gradient_cached` (gradient-only, cross-checked
//! against the dense `FullImplicitClosure` mixture gradient in `mixture_information.rs`'s own
//! tests) under this backend too, and `run_quasi_newton` needs only a gradient.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{LaplaceGradientBackend, RuntimePolicy};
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

/// `Rtr` still rejects `population_mixture` + `ImplicitAdjoint` (its matrix-free Hessian-vector
/// backend has no mixture-aware operator yet — see issue #175's own deferred-scope comments).
#[test]
fn rtr_still_rejects_population_mixture_implicit_adjoint() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = implicit_adjoint_policy();
    let config = FitConfig::default();

    let error = fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .unwrap_err();
    assert!(
        matches!(&error, mantra_types::MantraError::Unsupported(m) if m.contains("issue #175")),
        "{error}"
    );
}
