//! What a plan with `model_events` rules (issue #194) is fitted by: `LaplaceContinuous` through
//! `rtr` on any latent structure, and nothing else until it is verified with generated events. Each refusal names what it
//! refuses, at every entry point (issue #326: the library's direct fit, the first-order and
//! iterative two-stage stages and the pipeline read the same table as `AnyFitConfig::resolve`).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    AnyFitConfig, FitConfig, LatentStructureSettings, OptimizerKind, PopulationObjective,
};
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

/// Issue #326: every latent structure's fitter runs the full derivative scope, which carries the
/// generated events, so an occasion- or group-level plan is fitted through `rtr`, and refused by
/// name through an optimizer the table does not list.
#[test]
fn a_structured_plan_is_fitted_through_rtr_only() {
    for level in [
        serde_json::json!({"occasion": {"trigger": {"kind": "dose"},
                                        "sharing": {"mode": "independent"},
                                        "before_first_boundary": "own_occasion"}}),
        serde_json::json!({"group": {"covariate": "SITE"}}),
    ] {
        let mut model: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/model_events/fixtures/rescue.model.json"
        ))
        .unwrap();
        let science = &mut model["scientific_model"];
        science["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"id": "LEVEL", "effects": ["KAPPA_T"],
                                     "covariance": [[0.04]], "level": level}));
        science["individual_parameters"][1]["expression"] = serde_json::json!(
            {"op": "multiply", "args": [{"op": "fixed", "id": "TRES"},
             {"op": "exp", "arg": {"op": "add", "args": [
                 {"op": "random_effect", "id": "ETA_T"},
                 {"op": "random_effect", "id": "KAPPA_T"}]}}]});
        let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let resolve = |optimizer| {
            AnyFitConfig::resolve(
                optimizer,
                &plan,
                &RuntimePolicy::default(),
                &FitConfig::default(),
                &LatentStructureSettings::default(),
            )
            .map_err(|e| e.to_string())
        };
        assert!(resolve(OptimizerKind::Rtr).is_ok(), "{level}");
        let error = resolve(OptimizerKind::Lbfgs).unwrap_err();
        assert!(
            error.contains("`lbfgs` optimizer")
                && error.contains("not verified with model-triggered events"),
            "{error}"
        );
    }
}

#[test]
fn every_other_optimizer_is_refused_by_name() {
    let error = resolve(OptimizerKind::Lbfgs, &FitConfig::default()).unwrap_err();
    assert!(
        error.contains("the `lbfgs` optimizer") && error.contains("#194"),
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

/// Issue #326: a threshold's crossing and a guard's decision are read from the trajectory at each
/// evaluation, so a fit with either is verified through the default path and refused off it.
#[test]
fn a_fit_with_a_threshold_trigger_runs_through_the_verified_path_only() {
    let bytes = include_bytes!("../../../validation/model_events/fixtures/threshold.model.json");
    let plan = load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(AnyFitConfig::resolve(
        OptimizerKind::Rtr,
        &plan,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .is_ok());
    let error = AnyFitConfig::resolve(
        OptimizerKind::Lbfgs,
        &plan,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("`lbfgs` optimizer"), "{error}");
}

fn population() -> SegmentedPopulation {
    let bytes = include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

/// Issue #326: the library's direct fit read no table, so an optimizer other than `rtr`, a
/// population search or a population prior ran on a plan with rules.
#[test]
fn the_direct_fit_reads_the_same_table() {
    for optimizer in [
        OptimizerKind::Lbfgs,
        OptimizerKind::Bfgs,
        OptimizerKind::NaturalGradient,
    ] {
        let error = mantra_fit::fit_with_optimizer(
            optimizer,
            &plan(),
            &population(),
            &RuntimePolicy::default(),
            &FitConfig::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(&format!("the `{}` optimizer", optimizer.name()))
                && error.contains("#326"),
            "{error}"
        );
    }
    let saddle = FitConfig {
        saddle_audit: serde_json::from_value(serde_json::json!({"policy": "audit"})).unwrap(),
        ..FitConfig::default()
    };
    let error = mantra_fit::fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &saddle,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("the saddle audit"), "{error}");
}

#[test]
fn the_first_order_and_iterative_two_stage_stages_read_the_same_table() {
    let first_order = FitConfig {
        population_objective: PopulationObjective::FirstOrderGaussianContinuous {
            information: Default::default(),
        },
        ..FitConfig::default()
    };
    let error = mantra_fit::fit_first_order_gaussian(
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &first_order,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("not verified with model-triggered events"),
        "{error}"
    );
    let iterative = FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        ..FitConfig::default()
    };
    let error = mantra_fit::fit_iterative_two_stage(
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &iterative,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("not verified with model-triggered events"),
        "{error}"
    );
}

#[test]
fn the_pipeline_checks_every_stage_before_any_runs() {
    let package = load_model_package(include_bytes!(
        "../../../validation/model_events/fixtures/rescue.model.json"
    ))
    .unwrap()
    .package;
    let request: mantra_fit::pipeline::PipelineRequest =
        serde_json::from_value(serde_json::json!({
            "schema_version": mantra_fit::pipeline::FIT_PIPELINE_REQUEST_SCHEMA,
            "stages": [
                {"id": "fo", "optimizer": "full-fisher-rao-trust-region",
                 "config": {"population_objective": {"kind": "first_order_gaussian_continuous"}},
                 "continuation": "allow_finite_seed"},
                {"id": "laplace", "optimizer": "rtr", "from": "fo"}
            ]
        }))
        .unwrap();
    let error = mantra_fit::pipeline::run_pipeline(
        &package,
        &population(),
        &RuntimePolicy::default(),
        &request,
        &|package| package.compile(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("stage `fo`") && error.contains("not verified with model-triggered events"),
        "{error}"
    );
}
