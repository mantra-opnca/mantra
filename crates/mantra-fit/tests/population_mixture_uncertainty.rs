//! Issue #175: uncertainty-aware fitted-mixture support for both experimental metrics.
//! `PopulationMetricField::metric_at`'s `ObservedLaplaceHessian` branch dispatches to the
//! class-marginalized closure (`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`)
//! for a mixture plan, including its weight block (`MixtureWeights::Fit`) via the simplex chart's
//! additive-log-ratio coordinates appended as a fourth block alongside fixed/residual/Omega.
//! `ExpectedBlockProduct` now also supports a mixture plan: its fixed/Omega/residual blocks route
//! through `crate::monte_carlo_metric` (the same Monte Carlo score-outer-product estimator every
//! profiled optimizer's own fitting metric already uses for a mixture plan, since
//! `uses_monte_carlo_information()` is always true for one — no closed-form expected information
//! exists for a K-way class marginal in general), and its weight block through
//! `crate::mixture_weight_bhhh_metric` (the same observed-data BHHH estimator `Rbfgs`'s own
//! `assemble_metric` already uses).

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, MetricOperator, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, RuntimePolicy};

/// Loads the checked-in `MixtureWeights::Fit` two-class fixture as a `ModelPackage` (not the
/// already-compiled `ExecutableModelPlan` `support::two_class_mixture_model` returns —
/// `estimate_parameter_uncertainty` needs the package to reconstruct its own compiled plan from
/// the fitted `ScientificModel`) — identical to `two_class_recovery.model.json` except its
/// `population_mixture.weights` is `{"kind": "fit", "initial": [0.5, 0.5]}` in place of the fixed
/// 0.5/0.5 block, so this scenario has a genuine standalone fixture rather than patching the
/// fixed-weights fixture's JSON at runtime.
fn two_class_package_with_fit_weights() -> mantra_model::ModelPackage {
    load_model_package(include_bytes!(
        "../../../validation/population_mixture/fixtures/two_class_recovery_fit_weights.model.json"
    ))
    .unwrap()
    .package
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn estimate_parameter_uncertainty_supports_a_fitted_population_mixture() {
    let package = two_class_package_with_fit_weights();
    let plan = package.scientific_model.compile().unwrap();
    let population = support::truth_population(3);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let fit_result = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config)
        .expect("the fit runs");
    assert!(
        fit_result
            .model
            .population_mixture
            .as_ref()
            .is_some_and(|m| matches!(m.weights, mantra_model::MixtureWeights::Fit { .. })),
        "fitted model keeps its population_mixture with Fit weights"
    );

    let request = ParameterUncertaintyRequest::default();
    assert_eq!(
        request.metric_operator,
        MetricOperator::FullObservedLaplaceHessian,
        "the default metric operator is the one this test exercises"
    );

    let report =
        estimate_parameter_uncertainty(&package, &fit_result, &population, &policy, &request)
            .expect("uncertainty estimation for a population_mixture plan no longer errors");

    let weight_summaries: Vec<_> = report
        .parameter_summaries
        .iter()
        .filter(|summary| {
            matches!(
                summary.descriptor.kind,
                mantra_fit::geometric_uncertainty::NaturalParameterKind::MixtureWeight
            )
        })
        .collect();
    assert_eq!(
        weight_summaries.len(),
        2,
        "both mixture classes (SLOW, FAST) get a natural-parameter summary"
    );
    for summary in &weight_summaries {
        let sd = summary
            .natural
            .standard_deviation
            .expect("mixture weight standard deviation is reported (not suppressed)");
        assert!(
            sd.is_finite() && sd > 0.0,
            "{}: weight standard deviation should be finite and positive, got {sd}",
            summary.descriptor.parameter
        );
    }
}

/// `ExpectedBlockProductInformation` now also supports a `population_mixture` plan (issue #175):
/// its fixed/Omega/residual blocks route through `crate::monte_carlo_metric`, its weight block
/// through `crate::mixture_weight_bhhh_metric` — both already-production estimators, not new
/// derivations (see `geometric_uncertainty.rs`'s `metric_at` doc comment). Mirrors
/// `estimate_parameter_uncertainty_supports_a_fitted_population_mixture`'s own structure/checks so
/// the two metrics are held to the same standard.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn expected_block_product_information_supports_a_fitted_population_mixture() {
    let package = two_class_package_with_fit_weights();
    let plan = package.scientific_model.compile().unwrap();
    let population = support::truth_population(3);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let fit_result = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config)
        .expect("the fit runs");

    let request = ParameterUncertaintyRequest {
        metric_operator: MetricOperator::ExpectedBlockProductInformation,
        ..ParameterUncertaintyRequest::default()
    };
    let report =
        estimate_parameter_uncertainty(&package, &fit_result, &population, &policy, &request)
            .expect(
                "ExpectedBlockProductInformation for a population_mixture plan no longer errors",
            );

    let weight_summaries: Vec<_> = report
        .parameter_summaries
        .iter()
        .filter(|summary| {
            matches!(
                summary.descriptor.kind,
                mantra_fit::geometric_uncertainty::NaturalParameterKind::MixtureWeight
            )
        })
        .collect();
    assert_eq!(
        weight_summaries.len(),
        2,
        "both mixture classes (SLOW, FAST) get a natural-parameter summary"
    );
    for summary in &weight_summaries {
        let sd = summary
            .natural
            .standard_deviation
            .expect("mixture weight standard deviation is reported (not suppressed)");
        assert!(
            sd.is_finite() && sd > 0.0,
            "{}: weight standard deviation should be finite and positive, got {sd}",
            summary.descriptor.parameter
        );
    }
}

/// `ExpectedBlockProduct` and `ObservedLaplaceHessian` are two independent estimators of the same
/// underlying curvature/information for the same fit — one a Monte Carlo score-outer-product
/// (fixed/Omega/residual) plus observed-data BHHH (weight), the other the exact realized-data
/// observed Hessian including cross-block curvature. They are not expected to agree bit for bit
/// (different mechanisms, and `ExpectedBlockProduct` is block-diagonal while `ObservedLaplaceHessian`
/// carries the exact theta-weight cross curvature), but for a well-identified fit on real data they
/// should agree in order of magnitude — a gross disagreement (a fixed-effect SE off by a factor of
/// 10, say) would be strong evidence one of the two new/changed code paths has a scaling or wiring
/// bug, since both are supposed to approximate the same information.
///
/// The two reports are computed at `eta_tolerance = 1e-9`, not the default. This fixture's data
/// are noise-free, so the fit ends unconverged at a near-singular Omega (smallest eigenvalue near
/// `1e-12`; both reports are `qualified = false`), and there the observed Hessian is so
/// ill-conditioned that conditional modes agreeing to `1e-9` move its standard errors threefold:
/// at the default tolerance `CL_SLOW`'s is `0.0071` on one build and `0.0215` on the one before
/// it, while every tolerance from `1e-7` down gives `0.0215` on both (issue #273). A comparison of
/// estimators should not hang on which side of that a mode search happens to stop.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn expected_block_product_and_observed_laplace_hessian_agree_in_order_of_magnitude() {
    let package = two_class_package_with_fit_weights();
    let plan = package.scientific_model.compile().unwrap();
    let population = support::truth_population(3);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let fit_result = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config)
        .expect("the fit runs");

    let tight_modes = RuntimePolicy {
        eta_tolerance: 1e-9,
        ..RuntimePolicy::default()
    };
    let observed_report = estimate_parameter_uncertainty(
        &package,
        &fit_result,
        &population,
        &tight_modes,
        &ParameterUncertaintyRequest::default(),
    )
    .expect("ObservedLaplaceHessian succeeds");
    let expected_report = estimate_parameter_uncertainty(
        &package,
        &fit_result,
        &population,
        &tight_modes,
        &ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        },
    )
    .expect("ExpectedBlockProduct succeeds");

    for parameter in ["CL_SLOW", "CL_FAST"] {
        let sd_of = |report: &mantra_fit::uncertainty::ParameterUncertaintyReport| {
            report
                .parameter_summaries
                .iter()
                .find(|summary| summary.descriptor.parameter == parameter)
                .and_then(|summary| summary.natural.standard_deviation)
                .unwrap_or_else(|| panic!("{parameter}: no reported standard deviation"))
        };
        let observed_sd = sd_of(&observed_report);
        let expected_sd = sd_of(&expected_report);
        let ratio = expected_sd / observed_sd;
        assert!(
            (0.1..10.0).contains(&ratio),
            "{parameter}: ExpectedBlockProduct SE ({expected_sd}) and ObservedLaplaceHessian SE \
({observed_sd}) disagree by more than 10x (ratio {ratio}) — a scaling/wiring bug, not just \
estimator-mechanism noise"
        );
    }
}
