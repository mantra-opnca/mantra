//! Which fits of a plan with `model_events` rules are verified (issues #194, #326).
//!
//! One table, read by every fit entry point (`fit_with_optimizer`, the first-order and iterative
//! two-stage stages, the fit pipeline and `AnyFitConfig::resolve`) and by the CLI, so no entry
//! can skip it. Since issue #326 every optimizer, marginal approximation and population objective
//! is verified with generated events on a single-level plan (`validation/model_events/objectives`),
//! and `rtr` on every structure, with the line searches on occasion plans
//! (`validation/model_events/structured`); the table's matches are exhaustive, so what is added
//! later is placed here with its evidence before it compiles.

use mantra_engine::LatentStructure;
use mantra_model::quadrature::ApproximationKind;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::{FitConfig, OptimizerKind, PopulationObjective};

/// Refuses, by name, a fit request on a plan with `model_events` rules that is not verified with
/// generated events. A plan without rules passes unchanged.
///
/// Every entry is an exhaustive match over what is verified (issue #326,
/// `validation/model_events/objectives`): a new optimizer, marginal approximation or population
/// objective does not compile until it is placed here, with its evidence.
pub fn check_model_events_fit(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    structure: LatentStructure,
    config: &FitConfig,
) -> Result<()> {
    if plan.model_events.is_empty() {
        return Ok(());
    }
    // Thresholds and guards are decided on the trajectory at each evaluation; a trial whose
    // decision falls in a refusal band (a tangential crossing, a near-zero guard margin) is a
    // refused trial named in the trace, and a start in one is the fit's error (issue #326). Every
    // latent structure's fitter runs a derivative scope that carries generated events
    // (`validation/model_events/structured`).
    // On an occasion- or group-level plan the verified optimizers are `rtr` on every structure and
    // the line searches measured on occasion plans; on the group study's plan `bfgs` had not
    // finished one iteration in 20 minutes, its first trial being the unscaled negative gradient
    // (docs/model-events.md).
    let structured_verified = match structure {
        LatentStructure::SingleLevel => true,
        LatentStructure::Occasion => matches!(
            optimizer,
            OptimizerKind::Rtr
                | OptimizerKind::Bfgs
                | OptimizerKind::Lbfgs
                | OptimizerKind::NaturalGradient
        ),
        LatentStructure::Group | LatentStructure::GroupChain | LatentStructure::GroupOccasion => {
            optimizer == OptimizerKind::Rtr
        }
    };
    if !structured_verified {
        return Err(MantraError::Unsupported(format!(
            "the `{}` optimizer on a {} plan is not verified with model-triggered events (issue \
             #326): such a plan is fitted with events by `rtr`{} (docs/model-events.md)",
            optimizer.name(),
            structure.name(),
            if structure == LatentStructure::Occasion {
                ", `bfgs`, `lbfgs` or `natural-gradient`"
            } else {
                ""
            }
        )));
    }
    match optimizer {
        OptimizerKind::Rtr
        | OptimizerKind::Bfgs
        | OptimizerKind::Lbfgs
        | OptimizerKind::Rbfgs
        | OptimizerKind::NaturalGradient
        | OptimizerKind::Fisher
        | OptimizerKind::Euclidean
        | OptimizerKind::JointSimultaneous
        | OptimizerKind::Gage
        | OptimizerKind::CmaEs
        | OptimizerKind::Multistart
        | OptimizerKind::FullFisherRaoTrustRegion
        | OptimizerKind::IterativeTwoStage => {}
    }
    match config.marginal_approximation.kind() {
        ApproximationKind::Laplace
        | ApproximationKind::ExpectedCurvature
        | ApproximationKind::AdaptiveGaussHermite(_) => {}
    }
    match config.population_objective {
        PopulationObjective::MarginalIntegral
        | PopulationObjective::FirstOrderGaussianContinuous { .. }
        | PopulationObjective::FirstOrderConditionalGaussianContinuous { .. }
        | PopulationObjective::PriorMomentGaussianContinuous { .. }
        | PopulationObjective::IterativeTwoStageGaussian => {}
    }
    // A population search, a population prior and the saddle audit read the objective and its
    // derivatives as any fit does.
    Ok(())
}

/// [`check_model_events_fit`] for a caller that has the structure at hand only through the plan.
pub fn check_model_events_fit_on(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    config: &FitConfig,
    entry_point: &str,
) -> Result<()> {
    if plan.model_events.is_empty() {
        return Ok(());
    }
    let structure = mantra_engine::latent_structure(plan, entry_point)?;
    check_model_events_fit(optimizer, plan, structure, config)
}
