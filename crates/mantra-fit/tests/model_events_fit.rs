//! What a plan with `model_events` rules (issue #194) is fitted by: `LaplaceContinuous` through
//! `rtr`, and nothing else until it is verified with generated events. Each refusal names what it
//! refuses.

use mantra_fit::{AnyFitConfig, FitConfig, LatentStructureSettings, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use std::num::NonZeroUsize;

fn plan() -> ExecutableModelPlan {
    let bytes = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn resolve(optimizer: OptimizerKind, config: &FitConfig) -> Result<AnyFitConfig, String> {
    AnyFitConfig::resolve(
        optimizer,
        &plan(),
        &RuntimePolicy::default(),
        config,
        &LatentStructureSettings::default(),
    )
    .map_err(|e| e.to_string())
}

#[test]
fn the_default_laplace_rtr_fit_is_accepted() {
    assert!(resolve(OptimizerKind::Rtr, &FitConfig::default()).is_ok());
}

#[test]
fn every_other_optimizer_is_refused_by_name() {
    let error = resolve(OptimizerKind::Lbfgs, &FitConfig::default()).unwrap_err();
    assert!(
        error.contains("the `lbfgs` optimizer") && error.contains("issue #194"),
        "{error}"
    );
}

#[test]
fn agq_and_expected_curvature_are_refused_by_name() {
    let agq = FitConfig {
        marginal_approximation: MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: NonZeroUsize::new(3).unwrap(),
            grid_factor: Default::default(),
        },
        ..FitConfig::default()
    };
    let error = resolve(OptimizerKind::Rtr, &agq).unwrap_err();
    assert!(
        error.contains("adaptive Gauss-Hermite quadrature"),
        "{error}"
    );
    let expected = FitConfig {
        marginal_approximation: MarginalApproximation::LaplaceExpectedCurvatureContinuous,
        ..FitConfig::default()
    };
    let error = resolve(OptimizerKind::Rtr, &expected).unwrap_err();
    assert!(error.contains("expected-curvature"), "{error}");
}

#[test]
fn a_plan_without_rules_is_not_affected() {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let plan = load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(AnyFitConfig::resolve(
        OptimizerKind::Lbfgs,
        &plan,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default()
    )
    .is_ok());
}

#[test]
fn a_fit_with_a_threshold_trigger_is_refused_by_name() {
    let bytes = include_bytes!("../../../validation/model_events/fixtures/threshold.model.json");
    let plan = load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let error = AnyFitConfig::resolve(
        OptimizerKind::Rtr,
        &plan,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("threshold trigger") && error.contains("issue #194"),
        "{error}"
    );
}
