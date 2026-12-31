//! What a baseline FREM model changes in the report (issue #512): a subject's random effects have
//! their prior given its recorded covariates, not the marginal one, so everything taken against the
//! prior is taken against that.

use mantra_model::ExecutableModelPlan;
use mantra_types::{Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::residuals::LatentPriorLaw;
use super::single_level::individual_shrinkage;
use crate::frem::ConditionalEffects;
use crate::prior_whitening::PriorWhitening;

/// The prior each subject's rows were taken against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremDiagnostics {
    pub conditioning: String,
    pub subjects: Vec<FremSubjectDiagnostic>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremSubjectDiagnostic {
    pub subject: SubjectId,
    /// The modelled covariates the subject's prior is conditional on.
    pub observed_covariates: Vec<SemanticId>,
    /// The ones it has no value of, which condition nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_covariates: Vec<SemanticId>,
    /// Absent where an ordinal covariate is observed: the prior given its level is not Gaussian.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_prior: Option<FremConditionalPrior>,
}

/// The Gaussian law of the subject's random effects given its recorded covariates, in the order of
/// `subjects[].eta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremConditionalPrior {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    /// What the response records left of this prior's variance, `1 - Var(eta | data) / Var(eta |
    /// covariates)`, in percent. `subjects[].individual_shrinkage_percent` is against Omega.
    pub individual_shrinkage_percent: Vec<f64>,
}

pub(super) const CONDITIONING: &str = "each subject's random effects given its recorded \
covariates: PRED is the prediction at the conditional prior mean, and CWRES, CPRED, the leverage \
and the information distance take the effects' distance from that mean and their covariance about \
it; NPDE is simulated from the same conditional law; eta_shrinkage is against the marginal Omega";

pub(super) const ORDINAL: &str =
    "the subject has a recorded ordinal covariate, and the law of its \
random effects given a level is not Gaussian, so it has no closed-form mean to predict at and no \
linearized covariance; NPDE, which is simulated from that law, is defined";

/// The mean and Gaussian law of a bound subject's effects given its recorded covariates.
pub(super) struct ConditionalPrior {
    pub mean: Vec<f64>,
    pub law: LatentPriorLaw,
}

/// The law `model`, bound to one subject, puts on its effects. `None` where an ordinal covariate
/// is observed.
pub(super) fn conditional_prior(model: &ExecutableModelPlan) -> Result<Option<ConditionalPrior>> {
    let q = model.eta_dimension();
    let term = model
        .frem_subject_term()?
        .expect("a FREM plan bound to a subject has its term");
    if term.ordinal.is_some() {
        return Ok(None);
    }
    let conditional = ConditionalEffects::of(&term, q)?;
    let omega = model.omega_lower()?;
    let times_omega = |column: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..q)
            .map(|i| (0..=i).map(|j| omega[i][j] * column(j)).sum())
            .collect()
    };
    let factor = conditional.covariance_lower()?;
    let columns: Vec<Vec<f64>> = (0..q).map(|k| times_omega(&|j| factor[j][k])).collect();
    let lower: Vec<Vec<f64>> = (0..q)
        .map(|i| (0..q).map(|k| columns[k][i]).collect())
        .collect();
    let covariance = (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (0..q).map(|k| lower[i][k] * lower[j][k]).sum())
                .collect()
        })
        .collect();
    Ok(Some(ConditionalPrior {
        mean: times_omega(&|j| conditional.mean[j]),
        law: LatentPriorLaw {
            covariance,
            whitening: PriorWhitening::single(lower)?,
        },
    }))
}

/// The subject's row of the FREM section.
pub(super) fn subject_diagnostic(
    model: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    prior: Option<&ConditionalPrior>,
    posterior_variances: &[f64],
) -> Result<FremSubjectDiagnostic> {
    let block = model.frem().expect("a FREM plan");
    let binding = model
        .frem_binding()
        .expect("a FREM plan bound to a subject");
    let (mut observed_covariates, mut missing_covariates) = (Vec::new(), Vec::new());
    for (k, covariate) in block.covariates.iter().enumerate() {
        let observed =
            binding.observed.contains(&k) || binding.ordinal.iter().any(|&(at, _)| at == k);
        if observed {
            observed_covariates.push(covariate.covariate.clone());
        } else {
            missing_covariates.push(covariate.covariate.clone());
        }
    }
    if let Some(categories) = &block.categories {
        let levels = crate::frem::subject_categories(categories, subject)?;
        for (covariate, level) in categories.covariates.iter().zip(levels) {
            if level.is_some() {
                observed_covariates.push(covariate.covariate.clone());
            } else {
                missing_covariates.push(covariate.covariate.clone());
            }
        }
    }
    Ok(FremSubjectDiagnostic {
        subject: subject.subject.clone(),
        observed_covariates,
        missing_covariates,
        conditional_prior: prior.map(|prior| {
            let variances: Vec<f64> = (0..prior.mean.len())
                .map(|k| prior.law.covariance[k][k])
                .collect();
            FremConditionalPrior {
                mean: prior.mean.clone(),
                sd: variances.iter().map(|v| v.sqrt()).collect(),
                individual_shrinkage_percent: individual_shrinkage(&variances, posterior_variances),
            }
        }),
    })
}
