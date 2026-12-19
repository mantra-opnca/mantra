//! Issue #383: under a population prior a fit's uncertainty report is qualified by the posterior's
//! curvature, so a likelihood metric that factors at no declared ridge leaves `posterior_local`
//! standing. Here a real-domain coefficient the likelihood carries exactly no information on
//! (multiplied by zero), which the likelihood's own report refuses by name rather than lift with
//! a ridge: with a proper prior on it the posterior is proper, the likelihood's covariance is
//! named unavailable with its failure, and the coefficient's local posterior SD is the prior's.

#[path = "support/oral_posterior.rs"]
mod oral_posterior;

use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use oral_posterior::{full_prior, population, ORAL};
use serde_json::{json, Value};

/// The oral fixture with `CL_i` multiplied by `exp(BETA * 0)`.
fn package() -> ModelPackage {
    let mut package: Value = serde_json::from_slice(ORAL).unwrap();
    let model = &mut package["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "BETA", "value": 0.2, "unit": {"symbol": "1"}, "domain": "real",
         "role": "structural"}));
    let cl = model["individual_parameters"][0]["expression"].clone();
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [cl,
        {"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "fixed", "id": "BETA"}, {"op": "constant", "value": 0.0}]}}]});
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
}

#[test]
fn a_direction_only_the_prior_informs_leaves_posterior_local_and_names_the_likelihood_unavailable()
{
    let package = package();
    let population = population();
    let policy = RuntimePolicy::default();
    let mut prior = serde_json::to_value(full_prior()).unwrap();
    prior["factors"].as_array_mut().unwrap().push(json!(
        {"kind": "scalar", "parameter": "BETA", "measure": "chart", "chart": "identity_euclidean",
         "family": {"kind": "normal", "mean": 0.2, "dispersion": {"sd": 0.3}}}));
    let config = FitConfig {
        population_prior: Some(Box::new(serde_json::from_value(prior).unwrap())),
        max_iterations: 60,
        ..FitConfig::default()
    };
    let plan = package.compile().unwrap();
    let fit = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config).unwrap();
    let report = estimate_parameter_uncertainty(
        &package,
        &fit,
        &population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    // The likelihood's block: unavailable, by its own failure, and flagged.
    assert!(report.metric.log_determinant.is_none());
    let unavailable = report
        .coordinate_matrix_summary
        .unavailable
        .as_deref()
        .unwrap();
    assert!(unavailable.contains("does not factor"), "{unavailable}");
    assert!(report.coordinate_matrix_summary.covariance.is_none());
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "likelihood_metric_unfactored"));
    // The posterior's: proper, and along BETA the prior's own variance, since the likelihood
    // adds nothing there.
    let posterior = report.posterior_local.as_ref().unwrap();
    assert_eq!(
        posterior.metric_spectrum.outcome,
        MetricOutcome::PositiveDefinite
    );
    let summary = &posterior.coordinate_matrix_summary;
    let k = summary.parameters.iter().position(|p| p == "BETA").unwrap();
    let variance = summary.covariance.as_ref().unwrap()[k][k];
    assert!((variance - 0.09).abs() < 1e-9 * 0.09, "{variance}");
}
