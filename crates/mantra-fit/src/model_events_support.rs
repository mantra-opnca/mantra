//! Which fits of a plan with `model_events` rules are verified (issues #194, #326).
//!
//! One table, read by every fit entry point (`fit_with_optimizer`, the first-order and iterative
//! two-stage stages, the fit pipeline and `AnyFitConfig::resolve`) and by the CLI, so no entry
//! can skip it. Since issue #326 every optimizer, marginal approximation and population objective
//! is verified with generated events on a single-level plan (`validation/model_events/objectives`),
//! and on every structure `rtr`, `bfgs` and `lbfgs`, with `rbfgs` where the structure's fitter lists
//! it (`validation/model_events/structured`, issue #331). Issue #308 added the stages that read
//! the likelihood's values and gave the others the reason they cannot. The table's matches are
//! exhaustive, so what is added later is placed here with its evidence before it compiles.

use mantra_engine::LatentStructure;
use mantra_model::quadrature::ApproximationKind;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::expectation_maximization::m_step::moved_effects;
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
    // study's occasion plan (and 12.5 after 300 on its period plan). A population search scores
    // candidates by that same objective and reads no derivative, and the stages that run an
    // occasion plan in its single-level form check the form, events included, subject by subject.
    if structure == LatentStructure::Occasion && optimizer == OptimizerKind::NaturalGradient {
        return Err(MantraError::Unsupported(
            "the `natural-gradient` optimizer on an occasion-level plan makes no useful progress \
             with model-triggered events: about 0.3 nats per 60 iterations, 4.1 nats above `rtr`'s \
             objective after 600 (validation/model_events/structured); fit such a plan with `rtr`, \
             `bfgs` or `lbfgs` (docs/model-events.md)"
                .into(),
        ));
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
        | OptimizerKind::IterativeTwoStage
        // The group LASSO's likelihood part is `rtr`'s objective.
        | OptimizerKind::GroupLasso
        // Values alone, at draws, states or a fixed support: a likelihood that jumps where an
        // event decision changes is integrated and sampled as any other, and `npag`'s EM step is
        // exact at a support that does not move. `nuts` accepts on the target itself; a jump its
        // gradient does not see costs it rejected trajectories, not its target
        // (`tests/model_event_stages.rs`).
        | OptimizerKind::ImportanceSampling
        | OptimizerKind::Nuts
        | OptimizerKind::MetropolisGibbs
        | OptimizerKind::Npag => {}
        OptimizerKind::Saem | OptimizerKind::ImportanceEm => refuse_unreferenced(optimizer, plan)?,
        OptimizerKind::Variational => {
            return Err(MantraError::Unsupported(
                "the `variational` stage moves each posterior along the derivative of the \
                 likelihood at its draws, and with model-triggered events that derivative is not \
                 the bound's: it leaves out what the bound gains or loses where an event decision \
                 changes between draws (docs/model-events.md); evaluate or sample such a plan with \
                 `importance-sampling`, `nuts` or `metropolis-gibbs`"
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

/// An EM stage over draws follows the average, over a subject's conditional distribution, of the
/// derivative of its likelihood given the latent variable. That is the marginal likelihood's score
/// (Fisher's identity) only where the likelihood has no jump that moves with the parameter: where
/// an event decision changes, the average leaves the jump's own term out, and the stage would
/// settle away from the maximum. A mu-referenced parameter moves no jump, because the latent
/// variable is the individual parameter and its likelihood does not read the population value; the
/// closed form moves it. Any other structural parameter is refused by name.
fn refuse_unreferenced(optimizer: OptimizerKind, plan: &ExecutableModelPlan) -> Result<()> {
    // Under a population mixture, what each class references (every other class that reads it
    // references it too).
    let by_class = mantra_model::mu_reference::by_mixture_class(&plan.model)?;
    let analyses = if by_class.is_empty() {
        std::slice::from_ref(&plan.mu_reference)
    } else {
        &by_class[..]
    };
    let referenced: Vec<_> = analyses
        .iter()
        .flat_map(|analysis| moved_effects(plan, analysis))
        .collect();
    let left: Vec<String> = plan
        .free_fixed_parameter_ids()
        .into_iter()
        .filter(|id| !referenced.iter().any(|(_, r)| r.population == *id))
        .map(|id| id.0)
        .collect();
    if left.is_empty() {
        return Ok(());
    }
    Err(MantraError::Unsupported(format!(
        "the `{}` stage has no exact step for {} on a plan with model-triggered events: the \
         likelihood given the random effects jumps where an event decision changes, and the \
         stage's average over draws leaves out the jumps that move with a parameter that is not \
         mu-referenced (docs/model-events.md). Hold it, give it a random effect, or fit with a \
         marginal optimizer",
        optimizer.name(),
        left.join(", ")
    )))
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
