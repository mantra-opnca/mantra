//! Which fits of a plan with `model_events` rules are verified (issues #194, #326).
//!
//! One table, read by every fit entry point (`fit_with_optimizer`, the first-order and iterative
//! two-stage stages, the fit pipeline and `AnyFitConfig::resolve`) and by the CLI, so no entry
//! can skip it. Since issue #326 every optimizer, marginal approximation and population objective
//! is verified with generated events on a single-level plan (`validation/model_events/objectives`),
//! and on every structure `rtr`, `bfgs` and `lbfgs`, with `rbfgs` where the structure's fitter lists
//! it (`validation/model_events/structured`, issue #331); the table's matches are exhaustive, so
//! what is added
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
    // On an occasion- or group-level plan the verified optimizers are `rtr` and the line searches
    // each structure's fitter lists, each fitted to `rtr`'s objective in
    // `validation/model_events/structured`. On group plans they were refused until issue #331
    // scaled the quasi-Newton first step: from the unscaled negative gradient (245 chart units at
    // that study's start), a halved trial 31 units out was solved rather than refused and did not
    // return in 7 minutes. `natural-gradient`, which the occasion fitter lists, creeps there with
    // events: about 0.3 nats per 60 iterations, 4.1 nats above `rtr`'s objective after 600 on the
    // study's occasion plan (and 12.5 after 300 on its period plan). The population searches are
    // not measured with events on a structured plan.
    let structured_verified = match structure {
        LatentStructure::SingleLevel => true,
        // Compilation refuses model events beside an inferred occasion process (issue #293).
        LatentStructure::SegmentedOccasion => false,
        LatentStructure::Occasion => matches!(
            optimizer,
            OptimizerKind::Rtr | OptimizerKind::Bfgs | OptimizerKind::Lbfgs
        ),
        LatentStructure::Group | LatentStructure::GroupChain => matches!(
            optimizer,
            OptimizerKind::Rtr | OptimizerKind::Bfgs | OptimizerKind::Lbfgs | OptimizerKind::Rbfgs
        ),
        LatentStructure::GroupOccasion => matches!(
            optimizer,
            OptimizerKind::Rtr | OptimizerKind::Bfgs | OptimizerKind::Lbfgs
        ),
    };
    if !structured_verified {
        return Err(MantraError::Unsupported(format!(
            "the `{}` optimizer on a {} plan is not verified with model-triggered events (issue \
             #326): such a plan is fitted with events by {} (docs/model-events.md)",
            optimizer.name(),
            structure.name(),
            match structure {
                LatentStructure::Group | LatentStructure::GroupChain =>
                    "`rtr`, `bfgs`, `lbfgs` or `rbfgs`",
                LatentStructure::Occasion
                | LatentStructure::GroupOccasion
                | LatentStructure::SingleLevel => "`rtr`, `bfgs` or `lbfgs`",
                LatentStructure::SegmentedOccasion => "no optimizer (issue #293)",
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
        | OptimizerKind::Ess
        | OptimizerKind::FullFisherRaoTrustRegion
        | OptimizerKind::IterativeTwoStage => {}
        // Not verified with events (issue #54): every proposal of every chain would decide the
        // model's events again, and no study has held the stage to another fitter's objective.
        // Nor is the importance-sampling evaluation: every draw would decide the events again.
        // Not verified with events (issue #368): no study has held a penalized fit of such a
        // plan to the objective another fitter reaches.
        OptimizerKind::GroupLasso => {
            return Err(MantraError::Unsupported(
                "the `group-lasso` optimizer is not verified with model-triggered events \
                 (issue #368): fit such a plan with `rtr`, `bfgs` or `lbfgs` \
                 (docs/model-events.md)"
                    .into(),
            ))
        }
        OptimizerKind::ImportanceSampling => {
            return Err(MantraError::Unsupported(
                "the `importance-sampling` evaluation is not verified with model-triggered \
                 events (issue #54): evaluate such a plan with `evaluate-population` \
                 (docs/model-events.md)"
                    .into(),
            ))
        }
        OptimizerKind::ImportanceEm => {
            return Err(MantraError::Unsupported(
                "the `importance-em` stage is not verified with model-triggered events (issue \
                 #304): every draw would decide the model's events again; fit such a plan with a \
                 marginal optimizer or the iterative two-stage stage (docs/model-events.md)"
                    .into(),
            ))
        }
        OptimizerKind::Variational => {
            return Err(MantraError::Unsupported(
                "the `variational` stage is not verified with model-triggered events (issue \
                 #55): every draw would decide the model's events again, and the bound jumps \
                 where a decision changes (docs/model-events.md)"
                    .into(),
            ))
        }
        OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs => {
            return Err(MantraError::Unsupported(format!(
                "the `{}` posterior sampler is not defined with model-triggered events (issue \
                 #304): every state would decide the model's events again, and the posterior \
                 jumps where a decision changes (docs/model-events.md)",
                optimizer.name()
            )))
        }
        OptimizerKind::Npag => {
            return Err(MantraError::Unsupported(
                "the `npag` stage is not defined with model-triggered events (issue #304): every \
                 support point would decide the model's events again (docs/model-events.md)"
                    .into(),
            ))
        }
        OptimizerKind::Saem => {
            return Err(MantraError::Unsupported(
                "the `saem` reference stage is not verified with model-triggered events (issue \
                 #54): fit such a plan with a marginal optimizer or the iterative two-stage stage \
                 (docs/model-events.md)"
                    .into(),
            ))
        }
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
        | PopulationObjective::IterativeTwoStageGaussian
        | PopulationObjective::StochasticApproximationEm
        | PopulationObjective::ImportanceSamplingContinuous
        | PopulationObjective::ImportanceSamplingEm
        | PopulationObjective::GaussianVariationalBound
        | PopulationObjective::BayesianJointContinuous
        | PopulationObjective::DiscreteMixingContinuous => {}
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
