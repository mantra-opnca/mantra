//! A fit with no estimated coordinate (issue #382): every parameter held, as a simple hypothesis
//! is. Every marginal optimizer reports one evaluation of the objective at the package's values,
//! converged at iteration 0, with its uncertainty not applicable rather than failed; a stage that
//! steps or samples coordinates refuses it by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    estimated_coordinate_names, fit_any, fit_with_optimizer, record_parameter_uncertainty,
    stage::fit_stage_with, AnyFitResult, FitConfig, LatentStructureSettings, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::held::HeldParameterRequest;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::json;

const LINEAR: &[u8] =
    include_bytes!("../../../validation/model_discrimination/fixtures/linear_a.model.json");
const LINEAR_EVENTS: &[u8] =
    include_bytes!("../../../validation/model_discrimination/fixtures/linear.events.json");
const OCCASION: &[u8] =
    include_bytes!("../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json");
const OCCASION_EVENTS: &[u8] =
    include_bytes!("../../../validation/iov_lumped_eta/fixtures/population.events.json");

fn population(events: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(events).unwrap().document).unwrap()
}

fn held_plan(
    model: &[u8],
    held: serde_json::Value,
    population: &SegmentedPopulation,
) -> (ModelPackage, ExecutableModelPlan) {
    let package = load_model_package(model).unwrap().package;
    let held: HeldParameterRequest = serde_json::from_value(held).unwrap();
    let plan = mantra_fit::compile_with_held(&package, Some(&held), population).unwrap();
    (package, plan)
}

fn linear() -> (ModelPackage, ExecutableModelPlan, SegmentedPopulation) {
    let population = population(LINEAR_EVENTS);
    let (package, plan) = held_plan(
        LINEAR,
        json!({"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [
            {"kind": "parameter", "id": "THETA"},
            {"kind": "parameter", "id": "SIGMA_ADD"},
            {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA"]}
        ]}),
        &population,
    );
    (package, plan, population)
}

/// Fails under the optimizer-dependent answer the issue found: `rtr` (and every metric optimizer)
/// failing to factor an empty metric, `bfgs` converging and then reporting its uncertainty as a
/// failure.
#[test]
fn every_marginal_optimizer_reports_one_evaluation_converged_at_iteration_zero() {
    let (package, plan, population) = linear();
    assert!(estimated_coordinate_names(&plan).is_empty());
    let policy = RuntimePolicy::default();
    let evaluation = mantra_engine::evaluate_population(&plan, &population, &policy).unwrap();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Fisher,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Euclidean,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::JointSimultaneous,
    ] {
        let mut fit = fit_with_optimizer(
            optimizer,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", optimizer.name()));
        let name = optimizer.name();
        assert!(fit.converged, "{name}");
        assert_eq!(fit.iterations.len(), 1, "{name}");
        assert_eq!(fit.objective, evaluation.objective.unwrap(), "{name}");
        assert!(
            fit.fit_metric_provenance[0].contains("no coordinate is estimated"),
            "{name}: {:?}",
            fit.fit_metric_provenance
        );
        assert!(fit.uncertainty_not_applicable.is_some(), "{name}");
        // The default uncertainty step is not run and is no failure.
        let failure = record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        );
        assert_eq!(failure, None, "{name}");
        assert!(fit.uncertainty.is_none() && fit.uncertainty_unavailable.is_none());
    }
}

#[test]
fn a_structured_plan_with_nothing_to_estimate_is_one_evaluation_too() {
    let population = population(OCCASION_EVENTS);
    let (_, plan) = held_plan(
        OCCASION,
        json!({"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [
            {"kind": "parameter", "id": "CL"},
            {"kind": "parameter", "id": "V"},
            {"kind": "parameter", "id": "SIGMA_ADD"},
            {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_V"]},
            {"kind": "random_effect_group", "block": "IOV", "effects": ["KAPPA_CL"]}
        ]}),
        &population,
    );
    assert!(estimated_coordinate_names(&plan).is_empty());
    let fit = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap();
    assert!(matches!(fit, AnyFitResult::Occasion(_)));
    assert!(fit.converged());
    assert!(fit.uncertainty_not_applicable().is_some());
    assert!(fit.uncertainty_unavailable().is_none());
}

#[test]
fn a_stage_that_steps_or_samples_coordinates_refuses_a_plan_with_none() {
    let (_, plan, population) = linear();
    let error = fit_stage_with(
        "s",
        OptimizerKind::Saem,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("saem stage has no coordinate to estimate") && error.contains("#382"),
        "{error}"
    );
}
