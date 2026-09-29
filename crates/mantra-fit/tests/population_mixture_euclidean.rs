//! Issue #175: `population_mixture` fitting under the `Euclidean` optimizer — the first per-commit
//! gate exercising `JointCoordinates.weights` through a real fitter's line search (`joint_norm`/
//! `joint_dot`), not just the closure's own finite-difference tests in `mantra-information`.
//! `Euclidean` is gradient-only (no metric preconditioning in any block, see
//! `crates/mantra-fit/src/lib.rs`'s `fit_euclidean`), so — like `Lbfgs` — it needs a start away from
//! the exact-midpoint saddle `population_mixture_recovery.rs`'s `Rtr` test escapes via Hessian
//! curvature; see that file's own doc comments for why.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{EtaPredictorMode, LaplaceGradientBackend, RuntimePolicy};
use serde_json::json;
use support::{fit, fixed_value, two_class_mixture_model, CL_FAST, CL_SLOW};

/// `Euclidean` separates `CL_SLOW`/`CL_FAST` from a slightly asymmetric start, with fixed 50/50
/// weights — mirrors `population_mixture_recovery_lbfgs`'s own starting-point rationale.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_euclidean() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let slow_start = midpoint - 0.2;
    let fast_start = midpoint + 0.2;
    let initial = two_class_mixture_model(
        slow_start,
        fast_start,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();

    let result = fit(&initial, &population, OptimizerKind::Euclidean, 400);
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

/// `Euclidean` + `MixtureWeights::Fit`: recovers the unbalanced 0.3/0.7 split from a misspecified
/// 0.5/0.5 starting guess — exercises `full_gradient`'s weight block through `fit_euclidean`'s
/// `direction_of` closure and `joint_norm`/`joint_dot`'s weight-aware Armijo check end to end.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_weights_euclidean() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let population = support::truth_population(3);

    let result = fit(&initial, &population, OptimizerKind::Euclidean, 400);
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

/// `Euclidean` + a non-default `eta_predictor`, `MixtureWeights::Fixed` (issue #175's extension of
/// `eta_predictor` beyond `Rtr`) — same slightly-asymmetric start as
/// `population_mixture_recovery_euclidean`'s own predictor-`Off` test.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_euclidean_with_eta_predictor() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let slow_start = midpoint - 0.2;
    let fast_start = midpoint + 0.2;
    let initial = two_class_mixture_model(
        slow_start,
        fast_start,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 400,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Euclidean,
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

/// `Euclidean` + `MixtureWeights::Fit` combined with a non-default `eta_predictor` (issue #175's
/// further extension, beyond `Rtr`) — same unbalanced-split recovery as
/// `population_mixture_recovery_weights_euclidean`'s own predictor-`Off` test.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_weights_euclidean_with_eta_predictor() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let population = support::truth_population(3);
    let policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 400,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Euclidean,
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
