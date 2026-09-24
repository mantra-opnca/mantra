//! Issue #175: uncertainty-aware fitted-mixture support — `estimate_parameter_uncertainty` with
//! the default `MetricOperator::FullObservedLaplaceHessian` metric no longer errors on a
//! `population_mixture` plan. `PopulationMetricField::metric_at`'s `ObservedLaplaceHessian` branch
//! now dispatches to the class-marginalized closure (`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`)
//! for a mixture plan, including its weight block (`MixtureWeights::Fit`) via the simplex chart's
//! additive-log-ratio coordinates appended as a fourth block alongside fixed/residual/Omega —
//! `ExpectedBlockProductInformation` still rejects mixtures (no expected-info derivation for that
//! variant; explicit, deliberate scope boundary, not attempted this round).

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, MetricOperator, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

/// Loads the checked-in two-class fixture as a `ModelPackage` (not the already-compiled
/// `ExecutableModelPlan` `support::two_class_mixture_model` returns — `estimate_parameter_uncertainty`
/// needs the package to reconstruct its own compiled plan from the fitted `ScientificModel`), with
/// `MixtureWeights::Fit` from a misspecified 0.5/0.5 starting guess.
fn two_class_package_with_fit_weights() -> mantra_model::ModelPackage {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    ))
    .unwrap();
    document["scientific_model"]["population_mixture"]["weights"] =
        json!({"kind": "fit", "initial": [0.5, 0.5]});
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
}

#[test]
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

/// `ExpectedBlockProductInformation` stays an explicit rejection for a `population_mixture` plan
/// (no expected-information derivation for that variant) — confirms the narrower scope is still
/// enforced, not silently broadened by this session's `ObservedLaplaceHessian` work.
#[test]
fn expected_block_product_information_still_rejects_population_mixture() {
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
    let error =
        estimate_parameter_uncertainty(&package, &fit_result, &population, &policy, &request)
            .unwrap_err();
    assert!(
        matches!(&error, mantra_types::MantraError::Unsupported(m) if m.contains("issue #175")),
        "{error}"
    );
}
