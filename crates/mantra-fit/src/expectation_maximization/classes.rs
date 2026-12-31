//! A population mixture in the EM stages (issue #308). A subject's class is a second latent
//! variable beside its random effects, and no label is drawn: a latent point is of one class and
//! has the weight `P(k | y_i) w`, with `w` its weight within the class, so a subject's weights
//! still sum to one. The closed form's regression has a unit per subject and class, so a typical
//! value that one class alone reads is mu-referenced within that class
//! ([`mantra_model::mu_reference::by_mixture_class`]); Omega reads every point, because the classes
//! share one distribution of the effects; the surrogate evaluates each point under its class; and
//! the class weights are the mean over subjects of `P(k | y_i)`, the complete-data maximizer, or
//! under a population prior on them the maximizer of that term and the prior's together.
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

use crate::population_prior::dirichlet::weighted as multinomial_term;
use crate::population_prior::resolve::ResolvedFactor;
use crate::population_prior::BoundPopulationPrior;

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

/// `plan` with its fitted class weights at the maximizer of `n sum_k p_k ln w_k`, less the
/// population prior's term in them, for the mean posterior probabilities `p` of `n` subjects:
/// without a prior on them, `w = p`. Declared (`fixed`) weights are never moved, and a plan with no
/// mixture is returned as it is.
pub(crate) fn with_weights(
    plan: ExecutableModelPlan,
    probabilities: &[f64],
    subjects: usize,
    prior: Option<&BoundPopulationPrior>,
) -> Result<ExecutableModelPlan> {
    let Some(mixture) = &plan.population_mixture else {
        return Ok(plan);
    };
    match mixture.weights {
        MixtureWeights::Fixed { .. } => Ok(plan),
        MixtureWeights::Fit { .. } => {
            let penalized = match prior {
                Some(prior) => penalized_weights(&plan, probabilities, subjects, prior)?,
                None => None,
            };
            let weights = penalized.as_deref().unwrap_or(probabilities);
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

/// The class weights a prior on them moves away from `probabilities`: Newton on
/// `-n sum_k p_k ln w_k - ln pi` over their chart, `a_j = ln(w_j / w_K)`, on which the first part is
/// convex. A Dirichlet's answer is `(n p_k + alpha_k - 1) / (n + sum_k (alpha_k - 1))`. None where no
/// factor of the prior reads a weight.
fn penalized_weights(
    plan: &ExecutableModelPlan,
    probabilities: &[f64],
    subjects: usize,
    prior: &BoundPopulationPrior,
) -> Result<Option<Vec<f64>>> {
    let point = crate::read_coordinates(plan)?;
    let range = point
        .layout()
        .range(crate::ParameterBlockKind::MixtureWeights);
    let factors = prior.resolved_factors();
    if !(0..factors.len()).any(|f| prior.factor_indices(f).iter().any(|i| range.contains(i))) {
        return Ok(None);
    }
    let counts: Vec<f64> = probabilities.iter().map(|p| subjects as f64 * p).collect();
    for factor in &factors {
        let ResolvedFactor::Dirichlet { density, .. } = factor else {
            continue;
        };
        if let Some(k) = (counts.iter().zip(&density.alpha)).position(|(n, a)| n + a <= 1.0) {
            return Err(MantraError::Numerical(format!(
                "mixture class {}: its expected count of subjects, {:.3e}, and its Dirichlet \
                 concentration, {}, add to no more than one, so its weight has no positive update",
                plan.population_mixture
                    .as_ref()
                    .map_or("", |m| &m.classes[k].id.0),
                counts[k],
                density.alpha[k]
            )));
        }
    }
    let x0 = point.to_vec();
    let at = |delta: &[f64]| {
        let mut x = x0.clone();
        for (i, d) in range.clone().zip(delta) {
            x[i] += d;
        }
        x
    };
    let k = range.len();
    let delta = super::m_step::damped_newton(
        k,
        |delta| {
            let x = at(delta);
            Ok(multinomial_term(&counts, &x[range.clone()]).0 + prior.value(&x)?)
        },
        |delta| {
            let x = at(delta);
            let (_, mut gradient, curvature) = multinomial_term(&counts, &x[range.clone()]);
            let term = prior.term(&x)?;
            for (g, i) in gradient.iter_mut().zip(range.clone()) {
                *g += term.gradient[i];
            }
            let with = |matrix: &[Vec<f64>]| -> Vec<Vec<f64>> {
                (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| curvature[i][j] + matrix[range.start + i][range.start + j])
                            .collect()
                    })
                    .collect()
            };
            let factor = match mantra_model::cholesky(&with(&term.hessian)) {
                Ok(factor) => factor,
                Err(_) => {
                    let mut metric = vec![vec![0.0; x.len()]; x.len()];
                    prior.add_metric(&x, &mut metric)?;
                    mantra_model::cholesky(&with(&metric))?
                }
            };
            Ok((gradient, factor))
        },
    )?;
    let moved = at(&delta);
    let logs = crate::population_prior::dirichlet::log_weights(&moved[range]);
    Ok(Some(logs.into_iter().map(math::exp).collect()))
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
