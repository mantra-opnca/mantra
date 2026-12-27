//! What a plan with `model_events` rules (issue #194) is fitted by: since issue #326, every catalog
//! optimizer, marginal approximation and population objective, on every latent structure. Each refusal names what it
//! refuses, at every entry point (issue #326: the library's direct fit, the first-order and
//! iterative two-stage stages and the pipeline read the same table as `AnyFitConfig::resolve`).

use mantra_data::{compile_event_document, load_event_document};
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
/// generated events, so an occasion- or group-level plan is fitted through `rtr` and the line
/// searches its fitter lists (on a group plan since issue #331 scaled the quasi-Newton first step;
/// `validation/model_events/structured`), and a population search ranks by the same objective.
#[test]
fn a_structured_plan_is_fitted_with_events() {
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
        for optimizer in [OptimizerKind::Bfgs, OptimizerKind::Lbfgs] {
            let resolved = resolve(optimizer);
            assert!(
                resolved.is_ok(),
                "{level} {}: {resolved:?}",
                optimizer.name()
            );
        }
        // A population search scores candidates by the same objective. `natural-gradient` creeps
        // on an occasion plan with events, and a group plan's fitter does not list it.
        for optimizer in [
            OptimizerKind::Gage,
            OptimizerKind::CmaEs,
            OptimizerKind::Multistart,
        ] {
            let search = AnyFitConfig::resolve(
                optimizer,
                &plan,
                &RuntimePolicy::default(),
                &mantra_fit::global_search::probe_config(optimizer, &plan, &FitConfig::default()),
                &LatentStructureSettings::default(),
            );
            assert!(search.is_ok(), "{level} {}: {search:?}", optimizer.name());
        }
        let occasion = level.get("occasion").is_some();
        assert_eq!(resolve(OptimizerKind::Rbfgs).is_err(), occasion, "{level}");
        let error = resolve(OptimizerKind::NaturalGradient).unwrap_err();
        assert_eq!(
            error.contains("makes no useful progress with model-triggered events"),
            occasion,
            "{error}"
        );
    }
}

/// Issue #326: every catalog optimizer, marginal approximation and population objective is
/// verified with generated events (`validation/model_events/objectives`), so each resolves on a
/// plan with rules; a threshold's plan included.
#[test]
fn every_optimizer_and_approximation_resolves_on_a_plan_with_rules() {
    let threshold = load_model_package(include_bytes!(
        "../../../validation/model_events/fixtures/threshold.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    for plan in [plan(), threshold] {
        for optimizer in [
            OptimizerKind::Rtr,
            OptimizerKind::Bfgs,
            OptimizerKind::Lbfgs,
            OptimizerKind::Rbfgs,
            OptimizerKind::NaturalGradient,
            OptimizerKind::Fisher,
            OptimizerKind::Euclidean,
            OptimizerKind::JointSimultaneous,
        ] {
            let resolved = AnyFitConfig::resolve(
                optimizer,
                &plan,
                &RuntimePolicy::default(),
                &FitConfig::default(),
                &LatentStructureSettings::default(),
            );
            assert!(
                resolved.is_ok(),
                "{}: {:?}",
                optimizer.name(),
                resolved.err()
            );
        }
        for approximation in [
            MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: NonZeroUsize::new(3).unwrap(),
                grid_factor: Default::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            MarginalApproximation::LaplaceExpectedCurvatureContinuous,
        ] {
            let config = FitConfig {
                marginal_approximation: approximation,
                ..FitConfig::default()
            };
            assert!(AnyFitConfig::resolve(
                OptimizerKind::Rtr,
                &plan,
                &RuntimePolicy::default(),
                &config,
                &LatentStructureSettings::default(),
            )
            .is_ok());
        }
    }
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

/// Issue #326: the first-order laws, the iterative two-stage stage and the pipeline read the same
/// table, and pass a plan with rules on to their own checks (a one-subject population is too
/// small for any of them to estimate Omega, which is what they refuse here).
#[test]
fn the_stages_and_the_pipeline_pass_a_plan_with_rules_to_their_own_checks() {
    let population = {
        let bytes = include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");
        compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
    };
    let first_order = FitConfig {
        population_objective: PopulationObjective::FirstOrderGaussianContinuous {
            information: Default::default(),
        },
        ..FitConfig::default()
    };
    let iterative = FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        ..FitConfig::default()
    };
    let errors = [
        mantra_fit::fit_first_order_gaussian(
            &plan(),
            &population,
            &RuntimePolicy::default(),
            &first_order,
        )
        .err(),
        mantra_fit::fit_iterative_two_stage(
            &plan(),
            &population,
            &RuntimePolicy::default(),
            &iterative,
        )
        .err(),
    ];
    for error in errors.into_iter().flatten() {
        assert!(
            !error.to_string().contains("model-triggered events"),
            "{error}"
        );
    }
    // Every structural parameter of this plan is mu-referenced, so SAEM has an exact step for each
    // (`tests/model_event_stages.rs` holds the refusal of one that is not).
    let saem = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        ..FitConfig::default()
    };
    if let Err(error) = mantra_fit::fit_saem(&plan(), &population, &RuntimePolicy::default(), &saem)
    {
        assert!(
            !error.to_string().contains("model-triggered events"),
            "{error}"
        );
    }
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
    if let Err(error) = mantra_fit::pipeline::run_pipeline(
        &package,
        &population,
        &RuntimePolicy::default(),
        &request,
        &|package| package.compile(),
    ) {
        assert!(
            !error.to_string().contains("model-triggered events"),
            "{error}"
        );
    }
}
