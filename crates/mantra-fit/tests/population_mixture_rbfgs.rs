//! Issue #175: `population_mixture` fitting under the `Rbfgs` optimizer, unblocked by the
//! weight-block BHHH metric (`mantra_fit::mixture_weight_bhhh_metric`, wired into `rbfgs.rs`'s
//! `assemble_metric`) — `Rbfgs` already had the exact gradient/Hessian and metric-dimension-aware
//! plumbing for a mixture plan; only the weight block's identity placeholder blocked it.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{EtaPredictorMode, LaplaceGradientBackend, RuntimePolicy};
use serde_json::json;
use support::{fit, fixed_value, two_class_mixture_model, CL_FAST, CL_SLOW};

/// `Rbfgs` separates `CL_SLOW`/`CL_FAST` from a slightly asymmetric start — mirrors
/// `population_mixture_recovery_lbfgs`'s own starting-point rationale (a quasi-Newton method
/// building its own curvature estimate from BFGS updates, not `Rtr`'s exact trust-region Hessian,
/// so it needs the same symmetry-breaking start). A smaller offset than `Lbfgs`'s own `±0.2`:
/// `Rbfgs`'s Riemannian metric (including the Monte Carlo-estimated fixed-effect block a mixture
/// plan uses) is noisier than `Lbfgs`'s plain gradient, and `±0.2` occasionally drove a subject's
/// conditional-mode search to a non-positive-definite failure partway through the fit; `±0.05` is
/// still a materially wrong, shared-looking guess relative to the true 6.0 separation.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_rbfgs() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let slow_start = midpoint - 0.05;
    let fast_start = midpoint + 0.05;
    let initial = two_class_mixture_model(
        slow_start,
        fast_start,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();

    let result = fit(&initial, &population, OptimizerKind::Rbfgs, 60);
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

/// `Rbfgs` + `MixtureWeights::Fit`: recovers the unbalanced 0.3/0.7 split from a misspecified
/// 0.5/0.5 starting guess — direct evidence the weight-block BHHH metric (replacing the old
/// identity placeholder) makes the trust-region-free R-BFGS step behave sensibly, not just that
/// the metric is FD-exact in isolation (`mixture_information.rs`'s own tests cover that).
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn population_mixture_recovery_weights_rbfgs() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let population = support::truth_population(3);

    let result = fit(&initial, &population, OptimizerKind::Rbfgs, 60);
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

/// `Rbfgs` + a non-default `eta_predictor`, `MixtureWeights::Fixed` (issue #175's extension of
/// `eta_predictor` beyond `Rtr`) — same `±0.05` start as
/// `population_mixture_recovery_rbfgs`'s own predictor-`Off` test. Surfaced a genuine,
/// pre-existing gap along the way: `finalize_result`'s own final re-evaluation of the fitted model
/// warm-started every mixture class from the flat, non-mixture `SubjectModeCache` alone, which
/// only ever holds each subject's *MAP*-class eta — a class-mismatched seed for every other class,
/// occasionally bad enough to fail a positive-definite Hessian check outright once `eta_predictor`
/// changed which fitted point this test's trajectory landed on. Fixed by threading `mixture_cache`
/// into `finalize_result` too (`crates/mantra-fit/src/lib.rs`), not by choosing an offset that
/// happens to avoid the fitted point that exposed it.
#[test]
fn population_mixture_recovery_rbfgs_with_eta_predictor() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let slow_start = midpoint - 0.05;
    let fast_start = midpoint + 0.05;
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
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Rbfgs,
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

/// `Rbfgs` + `MixtureWeights::Fit` combined with a non-default `eta_predictor` (issue #175's
/// further extension, beyond `Rtr`) — same unbalanced-split recovery as
/// `population_mixture_recovery_weights_rbfgs`'s own predictor-`Off` test.
#[test]
fn population_mixture_recovery_weights_rbfgs_with_eta_predictor() {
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
        max_iterations: 60,
        ..FitConfig::default()
    };

    let result = fit_with_optimizer(
        OptimizerKind::Rbfgs,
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

/// Issue #278: the fit above is one that follows a variance toward zero. A covariance is carried
/// by its factor, so nothing in the chart stops the search (before, a point was refused once its
/// product `L L^T` no longer factored, which was an accident of the representation): what stops
/// it is the fit's declared `covariance_pivot_floor`, and a fit that meets it says so. With the
/// floor at zero the same search follows the pivot far below it.
#[test]
fn a_fit_that_follows_a_variance_to_zero_stops_at_its_declared_floor_and_says_so() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let initial = two_class_mixture_model(
        midpoint - 0.05,
        midpoint + 0.05,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = support::balanced_truth_population();
    let policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let fit_with_floor = |covariance_pivot_floor: Option<f64>| {
        let config = FitConfig {
            max_iterations: 60,
            covariance_pivot_floor,
            ..FitConfig::default()
        };
        fit_with_optimizer(
            OptimizerKind::Rbfgs,
            &initial,
            &population,
            &policy,
            &config,
        )
        .expect("the fit runs")
    };
    let pivot_fraction = |result: &mantra_fit::FitResult| {
        let lower = result.model.random_effects[0]
            .covariance_cholesky
            .as_ref()
            .expect("a fitted covariance is written with its factor");
        mantra_model::min_pivot_fraction_of_factor(lower)
    };
    let says_so = |result: &mantra_fit::FitResult| {
        result
            .boundary_diagnostics
            .iter()
            .any(|diagnostic| diagnostic.contains("covariance pivot floor"))
    };
    let default = fit_with_floor(None);
    assert!(pivot_fraction(&default) > mantra_fit::COVARIANCE_PIVOT_FLOOR);
    assert!(
        says_so(&default),
        "the fit met its floor: diagnostics {:?}",
        default.boundary_diagnostics
    );

    let unbounded = fit_with_floor(Some(0.0));
    assert!(
        pivot_fraction(&unbounded) < 1e-6 * mantra_fit::COVARIANCE_PIVOT_FLOOR,
        "with no floor the search follows the pivot: fraction {:e}",
        pivot_fraction(&unbounded)
    );
    assert!(!says_so(&unbounded));

    let config = FitConfig {
        covariance_pivot_floor: Some(1.0),
        ..FitConfig::default()
    };
    assert!(
        fit_with_optimizer(
            OptimizerKind::Rbfgs,
            &initial,
            &population,
            &policy,
            &config
        )
        .is_err(),
        "a floor of one refuses every covariance and is not a request"
    );
}
