//! Issue #103: a fit's parameter uncertainty on a model with networks is, by default, conditional
//! on the network weights held at their estimates (`NetworkWeightTreatment::Conditional`).
//!
//! The conditional metric is the full observed information's block over the other parameters,
//! read off a closure on the plan with the weights held, never the Schur complement (which would
//! profile the weights out) and never the full matrix with rows dropped after the fact: a wrong
//! implementation of either kind fails the block comparison below.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::uncertainty::NetworkWeightTreatment;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, parameter_draws_from_uncertainty_report,
    FitConfig, FitResult, OptimizerKind, ParameterUncertaintyReport, ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::json;

fn fitted() -> (ModelPackage, FitResult, SegmentedPopulation) {
    fitted_under(None)
}

/// The weight penalty the studies fit under: an independent `normal(0, 1)` on every weight's chart.
fn weight_penalty(package: &ModelPackage) -> PopulationPriorDocument {
    let factors: Vec<serde_json::Value> = package.scientific_model.networks[0]
        .parameters()
        .iter()
        .map(|id| {
            json!({"kind": "scalar", "parameter": id.0, "measure": "chart",
                   "chart": "identity_euclidean",
                   "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}})
        })
        .collect();
    serde_json::from_value(json!({"schema_version": "mantra.population-prior/v1alpha1",
                                  "factors": factors}))
    .unwrap()
}

fn fitted_under(
    prior: Option<fn(&ModelPackage) -> PopulationPriorDocument>,
) -> (ModelPackage, FitResult, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/neural_covariate.model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../fixtures/neural_covariate.events.json"
    ))
    .unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let plan = package.compile().unwrap();
    let config = FitConfig {
        max_iterations: 20,
        population_prior: prior.map(|prior| Box::new(prior(&package))),
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    (package, fit, population)
}

fn report(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    treatment: NetworkWeightTreatment,
) -> ParameterUncertaintyReport {
    estimate_parameter_uncertainty(
        package,
        fit,
        population,
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest {
            network_weights: treatment,
            ..ParameterUncertaintyRequest::default()
        },
    )
    .unwrap()
}

#[test]
fn a_network_fit_reports_uncertainty_conditional_on_its_weights_by_default() {
    let (package, fit, population) = fitted();
    let weights = fit.model.networks[0].parameters();
    assert!(weights.len() > 10);
    assert_eq!(
        ParameterUncertaintyRequest::default().network_weights,
        NetworkWeightTreatment::Conditional
    );

    let conditional = report(
        &package,
        &fit,
        &population,
        NetworkWeightTreatment::Conditional,
    );
    let included = report(
        &package,
        &fit,
        &population,
        NetworkWeightTreatment::Included,
    );

    // The conditional report names what it held, leaves every weight out of its coordinates, and
    // is never qualified.
    let condition = conditional.conditional_on_network_weights.as_ref().unwrap();
    assert_eq!(condition.held_weights, weights.len());
    assert_eq!(condition.networks, vec![fit.model.networks[0].id.clone()]);
    let is_weight = |name: &str| weights.iter().any(|id| id.0 == name);
    assert!(conditional
        .metric
        .parameters
        .iter()
        .all(|name| !is_weight(name)));
    assert!(!conditional.qualification.qualified);
    assert!(conditional
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "conditional_on_network_weights"));

    // The included report carries every weight and states no condition.
    assert!(included.conditional_on_network_weights.is_none());
    for id in &weights {
        assert!(included.metric.parameters.contains(&id.0), "{}", id.0);
    }

    // The conditional metric is the full metric's block over the other parameters, both read
    // before any ridge (the full one, with its weights' null directions, takes one; issue #106).
    let (full, held) = (
        &included.metric_spectrum.unregularized_values,
        &conditional.metric_spectrum.unregularized_values,
    );
    let (full_names, held_names) = (
        &included.metric_spectrum.parameters,
        &conditional.metric_spectrum.parameters,
    );
    let position = |name: &String| full_names.iter().position(|other| other == name).unwrap();
    let scale = held
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let mut worst = 0.0_f64;
    for (i, row) in held_names.iter().enumerate() {
        for (j, column) in held_names.iter().enumerate() {
            let value = full[position(row)][position(column)];
            worst = worst.max((held[i][j] - value).abs() / scale);
        }
    }
    assert!(
        worst < 1e-9,
        "conditional block differs from the full one by {worst:e}"
    );
    // ... and not its Schur complement: the weights carry information about the others.
    let coupled = held_names.iter().any(|row| {
        weights
            .iter()
            .any(|weight| full[position(row)][position(&weight.0)].abs() > 1e-6 * scale)
    });
    assert!(
        coupled,
        "the weights should be coupled to some other parameter"
    );
}

#[test]
fn a_reader_that_applies_every_coordinate_refuses_a_conditional_report_by_name() {
    let (package, fit, population) = fitted();
    let conditional = report(
        &package,
        &fit,
        &population,
        NetworkWeightTreatment::Conditional,
    );
    let error =
        parameter_draws_from_uncertainty_report(&package, &population, &conditional, None, true)
            .unwrap_err()
            .to_string();
    assert!(error.contains("conditional on"), "{error}");
    assert!(error.contains("network_weights: included"), "{error}");
}

/// A fit under a penalty on its weights reads the penalty conditional on them: a factor over held
/// weights alone is a constant there and leaves the posterior's local approximation, which is over
/// the other parameters. A factor coupling a weight with an estimated parameter is refused by name.
#[test]
fn a_weight_penalty_is_read_conditional_on_the_held_weights() {
    let (package, fit, population) = fitted_under(Some(weight_penalty));
    assert!(fit.population_prior.is_some());
    let conditional = report(
        &package,
        &fit,
        &population,
        NetworkWeightTreatment::Conditional,
    );
    let posterior = conditional.posterior_local.as_ref().unwrap();
    let weights = fit.model.networks[0].parameters();
    assert!(posterior
        .metric_spectrum
        .parameters
        .iter()
        .all(|name| !weights.iter().any(|id| &id.0 == name)));
    // Without a factor on any estimated parameter, the posterior's metric is the likelihood's.
    assert_eq!(
        posterior.metric_spectrum.unregularized_values,
        conditional.metric_spectrum.unregularized_values
    );

    let mut coupled = fit.clone();
    let record = coupled.population_prior.as_mut().unwrap();
    record.declaration.factors.push(
        serde_json::from_value(json!({"kind": "multivariate_normal",
            "parameters": [weights[0].0, "CL"], "measure": "natural",
            "mean": [0.0, 4.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}))
        .unwrap(),
    );
    record.digest = record.declaration.digest().unwrap();
    let error = estimate_parameter_uncertainty(
        &package,
        &coupled,
        &population,
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("held and estimated"), "{error}");
}
