//! A population mixture in the EM stages (issue #308). A subject's class is a second latent
//! variable beside its random effects, and no label is drawn: a latent point is of one class and
//! has the weight `P(k | y_i) w`, with `w` its weight within the class, so a subject's weights
//! still sum to one. The closed form's regression has a unit per subject and class, so a typical
//! value that one class alone reads is mu-referenced within that class
//! ([`mantra_model::mu_reference::by_mixture_class`]); Omega reads every point, because the classes
//! share one distribution of the effects; the surrogate evaluates each point under its class; and
//! the class weights are the mean over subjects of `P(k | y_i)`, the complete-data maximizer.
//!
//! A FREM plan's categorical covariates are such a mixture over the cells of its cell table (issue
//! #494): a subject has points of the cells its observed categories allow and no other, a cell's
//! level shifts are columns of the same regression ([`super::m_step::MuDesign::shifts`]), and a
//! point's covariate coordinates are lifted under its own cell ([`super::frem`]).

use mantra_data::SegmentedPopulation;
use mantra_engine::{PopulationEvaluation, SubjectEvaluation};
use mantra_exec::reduce::Accumulator;
use mantra_model::{ExecutableModelPlan, MixtureWeights};
use mantra_types::{math, MantraError, ReductionOrder, Result};

/// Refuses, by name, a mixture the shared M-step has no closed form for.
pub(crate) fn refuse_unsupported_mixture(plan: &ExecutableModelPlan, what: &str) -> Result<()> {
    let Some(mixture) = &plan.population_mixture else {
        return Ok(());
    };
    if let Some(class) = mixture
        .classes
        .iter()
        .find(|class| !class.random_effect_covariance_overrides.is_empty())
    {
        return Err(MantraError::Unsupported(format!(
            "{what}: mixture class {} has a covariance of its own, and the Omega update takes \
             every subject's effects to have one covariance; `rtr` fits it",
            class.id.0
        )));
    }
    Ok(())
}

/// The position of the class `id` in the plan's mixture. An evaluation lists the classes a subject
/// can be of, which for a categorical FREM plan are not all of them.
pub(crate) fn class_position(
    plan: &ExecutableModelPlan,
    id: &mantra_types::SemanticId,
) -> Option<usize> {
    let mixture = plan.population_mixture.as_ref()?;
    mixture.classes.iter().position(|class| class.id == *id)
}

/// `plan` bound to each class, in the classes' order; empty without a mixture.
pub(crate) fn class_plans(plan: &ExecutableModelPlan) -> Result<Vec<ExecutableModelPlan>> {
    match &plan.population_mixture {
        None => Ok(Vec::new()),
        Some(mixture) => mixture
            .classes
            .iter()
            .map(|class| mantra_engine::bind_mixture_class(plan, class))
            .collect(),
    }
}

/// The classes a subject's points can be of: `[None]` without a mixture.
pub(crate) fn class_indices(plan: &ExecutableModelPlan) -> Vec<Option<usize>> {
    match &plan.population_mixture {
        None => vec![None],
        Some(mixture) => (0..mixture.classes.len()).map(Some).collect(),
    }
}

/// Each point's class as the statistics take it, `of_subject` holding one entry per point; none
/// without a mixture.
pub(crate) fn point_classes(
    plan: &ExecutableModelPlan,
    of_subject: &[Vec<Option<usize>>],
) -> Option<super::PointClasses> {
    let mixture = plan.population_mixture.as_ref()?;
    Some(super::PointClasses {
        count: mixture.classes.len(),
        of_subject: of_subject
            .iter()
            .map(|points| points.iter().flatten().copied().collect())
            .collect(),
    })
}

/// `ln w_k`, in the classes' order; empty without a mixture.
pub(crate) fn log_weights(plan: &ExecutableModelPlan) -> Vec<f64> {
    plan.population_mixture
        .as_ref()
        .map_or_else(Vec::new, |mixture| {
            mixture
                .weights
                .values()
                .iter()
                .map(|w| math::ln(*w))
                .collect()
        })
}

/// The mean over subjects of each class's posterior probability.
pub(crate) fn mean_probabilities(subjects: &[Vec<f64>], order: ReductionOrder) -> Vec<f64> {
    let mut sum = Accumulator::vector(order, subjects.first().map_or(0, Vec::len));
    for subject in subjects {
        sum.add(subject);
    }
    let count = subjects.len() as f64;
    sum.finish().into_iter().map(|p| p / count).collect()
}

/// `plan` with its fitted class weights at `weights`. Declared (`fixed`) weights are never moved,
/// and a plan with no mixture is returned as it is.
pub(crate) fn with_weights(
    plan: ExecutableModelPlan,
    weights: &[f64],
) -> Result<ExecutableModelPlan> {
    let Some(mixture) = &plan.population_mixture else {
        return Ok(plan);
    };
    match mixture.weights {
        MixtureWeights::Fixed { .. } => Ok(plan),
        MixtureWeights::Fit { .. } => {
            if let Some(k) = weights.iter().position(|w| !(w.is_finite() && *w > 0.0)) {
                return Err(MantraError::Numerical(format!(
                    "no subject has a posterior probability of mixture class {}, so its weight \
                     has no positive update",
                    mixture.classes[k].id.0
                )));
            }
            plan.with_mixture_weights(weights.to_vec())
        }
    }
}

/// A subject's whitened mode as an evaluation reports it: its own, or on a mixture that of its
/// most probable class, whose Omega is every class's here.
pub(crate) fn whitened_mode(found: &SubjectEvaluation) -> Option<Vec<f64>> {
    match &found.mixture {
        None => found.eta_whitened.clone(),
        Some(mixture) => mixture
            .classes
            .iter()
            .find(|class| class.class == mixture.map_class)
            .and_then(|class| class.evaluation.eta_whitened.clone()),
    }
}

/// The whitened mode of every subject of `population` in `evaluation`, in the population's order.
pub(crate) fn whitened_modes(
    evaluation: &PopulationEvaluation,
    population: &SegmentedPopulation,
) -> Vec<Option<Vec<f64>>> {
    population
        .subjects
        .iter()
        .map(|subject| {
            evaluation
                .subjects
                .iter()
                .find(|found| found.subject == subject.subject)
                .and_then(whitened_mode)
        })
        .collect()
}
