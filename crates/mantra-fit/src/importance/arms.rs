//! The integrals behind one subject's likelihood: one over its random effects, or on a population
//! mixture (issue #308) one per class the subject can be in, `L = sum_k w_k L_k`.
//!
//! A class is a plan of its own (its bindings and, where it overrides one, its Omega), so each is
//! sampled in its own whitened coordinates, by a proposal at its own conditional mode, on its own
//! stream. Conditioning on the class and summing is exact; no label is ever drawn.

use mantra_data::SubjectEvents;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    ImportanceKey, ImportanceSettings, ProposalSampler, SubjectImportanceDraws,
    SubjectImportanceEstimate,
};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::SubjectEvaluation;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, SemanticId};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// One class's share of a subject's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceClassEstimate {
    pub class: SemanticId,
    /// The class's mixing weight.
    pub weight: f64,
    /// The estimated posterior probability of the class, `w_k L_k / L`.
    pub posterior_probability: f64,
    pub estimate: SubjectImportanceEstimate,
}

/// Where the Laplace evaluation places one integral's proposal.
pub(super) struct Placement<'a> {
    pub(super) centre: &'a [f64],
    covariance: &'a [Vec<f64>],
    /// The class and its weight, on a mixture.
    class: Option<(&'a SemanticId, f64)>,
}

/// One integral.
pub(super) struct Arm<'a> {
    plan: Cow<'a, ExecutableModelPlan>,
    whitening: Cow<'a, PriorWhitening>,
    covariance: &'a [Vec<f64>],
    class: Option<(&'a SemanticId, f64)>,
}

/// The placements of a subject's integrals, or `None` where one has no whitened mode or
/// conditional covariance.
pub(super) fn placements(found: &SubjectEvaluation) -> Option<Vec<Placement<'_>>> {
    match &found.mixture {
        None => Some(vec![Placement {
            centre: found.eta_whitened.as_ref()?,
            covariance: found.conditional_covariance_whitened.as_ref()?,
            class: None,
        }]),
        Some(mixture) => mixture
            .classes
            .iter()
            .map(|class| {
                Some(Placement {
                    centre: class.evaluation.eta_whitened.as_ref()?,
                    covariance: class.evaluation.conditional_covariance_whitened.as_ref()?,
                    class: Some((&class.class, class.weight)),
                })
            })
            .collect(),
    }
}

/// The placement by the prior ([`super::prior_proposal`]).
pub(super) fn prior_placement((centre, covariance): &(Vec<f64>, Vec<Vec<f64>>)) -> Placement<'_> {
    Placement {
        centre,
        covariance,
        class: None,
    }
}

/// The integrals of a subject whose covariates `plan` is bound to.
pub(super) fn arms<'a>(
    plan: &'a ExecutableModelPlan,
    whitening: &'a PriorWhitening,
    placed: &[Placement<'a>],
) -> Result<Vec<Arm<'a>>> {
    placed
        .iter()
        .map(|place| {
            let (plan, whitening) = match place.class {
                None => (Cow::Borrowed(plan), Cow::Borrowed(whitening)),
                Some((id, _)) => {
                    let class = plan
                        .population_mixture
                        .as_ref()
                        .and_then(|m| m.classes.iter().find(|c| c.id == *id))
                        .ok_or_else(|| {
                            MantraError::Validation(format!("the plan has no class {}", id.0))
                        })?;
                    let bound = mantra_engine::bind_mixture_class(plan, class)?;
                    let whitening = subject_whitening(&bound)?;
                    (Cow::Owned(bound), Cow::Owned(whitening))
                }
            };
            Ok(Arm {
                plan,
                whitening,
                covariance: place.covariance,
                class: place.class,
            })
        })
        .collect()
}

/// `settings.draws` draws of every integral.
pub(super) fn draw(
    arms: &[Arm<'_>],
    centres: &[&[f64]],
    subject: &SubjectEvents,
    key: ImportanceKey<'_>,
    solver: GenericOdeSolverPolicy,
    settings: &ImportanceSettings,
) -> Result<Vec<SubjectImportanceDraws>> {
    arms.iter()
        .zip(centres)
        .map(|(arm, centre)| {
            let run = match arm.class {
                None => key.run.to_string(),
                Some((class, _)) => format!("{}/class:{}", key.run, class.0),
            };
            let key = ImportanceKey { run: &run, ..key };
            let mut sampler = ProposalSampler::new(
                arm.whitening.dimension(),
                centre,
                arm.covariance,
                key,
                settings,
                subject.subject.0.as_str(),
            )?;
            let mut draws = SubjectImportanceDraws::default();
            sampler.draw(
                &arm.plan,
                subject,
                &arm.whitening,
                solver,
                settings.draws,
                &mut draws,
            );
            Ok(draws)
        })
        .collect()
}

/// The subject's estimate, and on a mixture each class's. With `p_k` the classes' estimated
/// posterior probabilities and independent draws, `ln L` has the variance `sum_k (p_k s_k)^2`
/// and the pooled weights the effective sample size `1 / sum_k p_k^2 / n_k`.
pub(super) fn estimate(
    arms: &[Arm<'_>],
    draws: &[SubjectImportanceDraws],
    subject: &str,
) -> Result<(SubjectImportanceEstimate, Vec<ImportanceClassEstimate>)> {
    let estimates = draws
        .iter()
        .map(|d| d.estimate(subject))
        .collect::<Result<Vec<_>>>()?;
    let weighted: Vec<(&SemanticId, f64)> = arms.iter().filter_map(|arm| arm.class).collect();
    if weighted.is_empty() {
        let [only]: [SubjectImportanceEstimate; 1] = estimates.try_into().map_err(|_| {
            MantraError::Validation("one integral per subject without a mixture".into())
        })?;
        return Ok((only, Vec::new()));
    }
    let terms: Vec<f64> = weighted
        .iter()
        .zip(&estimates)
        .map(|((_, weight), e)| math::ln(*weight) + e.log_likelihood)
        .collect();
    let log_likelihood = math::log_sum_exp(&terms);
    let classes: Vec<ImportanceClassEstimate> = weighted
        .into_iter()
        .zip(estimates)
        .zip(terms)
        .map(
            |(((class, weight), estimate), term)| ImportanceClassEstimate {
                class: class.clone(),
                weight,
                posterior_probability: math::exp(term - log_likelihood),
                estimate,
            },
        )
        .collect();
    let over = |of: &dyn Fn(&ImportanceClassEstimate) -> f64| classes.iter().map(of).sum::<f64>();
    let count = |of: &dyn Fn(&SubjectImportanceEstimate) -> usize| {
        classes.iter().map(|c| of(&c.estimate)).sum::<usize>()
    };
    let combined = SubjectImportanceEstimate {
        log_likelihood,
        standard_error: over(&|c| (c.posterior_probability * c.estimate.standard_error).powi(2))
            .sqrt(),
        effective_sample_size: 1.0
            / over(&|c| c.posterior_probability.powi(2) / c.estimate.effective_sample_size),
        largest_normalized_weight: classes
            .iter()
            .map(|c| c.posterior_probability * c.estimate.largest_normalized_weight)
            .fold(0.0, f64::max),
        draws: count(&|e| e.draws),
        zero_weight_draws: count(&|e| e.zero_weight_draws),
        failed_draws: count(&|e| e.failed_draws),
        first_failure: classes
            .iter()
            .find_map(|c| c.estimate.first_failure.clone()),
    };
    Ok((combined, classes))
}

/// Every draw's log weight in the subject's own estimate, up to one constant.
pub(super) fn log_weights(arms: &[Arm<'_>], draws: &[SubjectImportanceDraws]) -> Vec<f64> {
    arms.iter()
        .zip(draws)
        .flat_map(|(arm, draws)| {
            let class = arm.class.map(|(_, weight)| math::ln(weight));
            draws.draws.iter().map(move |d| match class {
                None => d.log_weight,
                Some(class) => class + d.log_weight,
            })
        })
        .collect()
}

/// The weighted mean of each integral's draws, or its own centre where no draw has a weight.
pub(super) fn weighted_means(
    centres: &[&[f64]],
    draws: &[SubjectImportanceDraws],
) -> Vec<Vec<f64>> {
    centres
        .iter()
        .zip(draws)
        .map(|(centre, draws)| match draws.normalized_weights() {
            None => centre.to_vec(),
            Some(weights) => (0..centre.len())
                .map(|j| {
                    draws
                        .draws
                        .iter()
                        .zip(&weights)
                        .filter(|(_, w)| **w > 0.0)
                        .map(|(d, w)| w * d.z[j])
                        .sum()
                })
                .collect(),
        })
        .collect()
}
