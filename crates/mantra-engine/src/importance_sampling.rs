//! An importance-sampling estimate of one subject's marginal likelihood
//! `L_i = int p(y_i | eta) p(eta) d eta` (issue #54; the evaluation-only mode issue #304 scopes).
//!
//! In the whitened coordinates `eta = L z`, `L L^T = Omega`, the integrand is
//! `f(z) = exp(-obs(L z)) phi(z)` with `phi` the standard normal density: the observation term of
//! the conditional objective, and a prior with no parameter (issue #280). With draws `z_s` of a
//! normalized proposal `q`,
//!
//! ```text
//! w_s = f(z_s) / q(z_s),      L_hat = (1 / S) sum_s w_s
//! ```
//!
//! is unbiased for `L_i`; its logarithm, which a population objective sums, is not: `ln L_hat`
//! is biased down by about half its squared relative standard error. Both are reported.
//!
//! The proposal is centred at a declared point with a declared covariance (a caller passes the
//! conditional mode and the inverse conditional Hessian at it), as a multivariate normal or a
//! multivariate Student's t, whose heavier tails bound the weights where the integrand's tails
//! are heavier than the Gaussian approximation at the mode. Its covariance is used as given:
//! a matrix with no Cholesky factor is an error that names it, never a repaired proposal.
//!
//! A draw whose integrand is exactly zero (an infinite observation term) contributes a zero weight
//! and stays in the denominator. A draw whose evaluation fails numerically is not a known zero: it
//! is counted in `failed_draws`, its first message kept, it also stays in the denominator with no
//! weight, and the caller unqualifies an estimate that has one. Nothing is renormalized over the
//! draws that happened to succeed.
//!
//! Every draw comes from one stream keyed by `(seed, run, subject)`, so an estimate is a function
//! of its key alone: no thread count or order of evaluation reaches it.

use crate::prior_whitening::PriorWhitening;
use crate::rng::KeyedRng;
use crate::SubjectEvents;
use mantra_model::special::ln_gamma;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The proposal's family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImportanceProposal {
    /// A multivariate Student's t with this many degrees of freedom (more than two, so that it
    /// has a covariance to be scaled by).
    StudentT { degrees_of_freedom: f64 },
    /// A multivariate normal.
    Normal,
}

/// How one subject's integral is sampled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceSettings {
    pub draws: usize,
    pub proposal: ImportanceProposal,
    /// A multiplier on the proposal's scale (the Cholesky factor of the covariance it is given).
    pub proposal_scale: f64,
}

impl ImportanceSettings {
    pub fn validate(&self) -> Result<()> {
        if self.draws < 2 {
            return Err(MantraError::Validation(
                "importance sampling needs at least two draws per subject".into(),
            ));
        }
        if !(self.proposal_scale.is_finite() && self.proposal_scale > 0.0) {
            return Err(MantraError::Validation(format!(
                "importance sampling: proposal_scale must be a positive finite number, got {}",
                self.proposal_scale
            )));
        }
        if let ImportanceProposal::StudentT { degrees_of_freedom } = self.proposal {
            if !(degrees_of_freedom.is_finite() && degrees_of_freedom > 2.0) {
                return Err(MantraError::Validation(format!(
                    "importance sampling: a Student's t proposal needs more than two degrees of \
                     freedom, got {degrees_of_freedom}"
                )));
            }
        }
        Ok(())
    }
}

/// The streams of one evaluation; the subject completes the key.
#[derive(Debug, Clone, Copy)]
pub struct ImportanceKey<'a> {
    pub seed: u64,
    pub run: &'a str,
}

/// One subject's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectImportanceEstimate {
    /// `ln L_hat`.
    pub log_likelihood: f64,
    /// The standard error of `ln L_hat` by the delta method: the weights' standard deviation over
    /// their mean, over `sqrt(draws)`. It assumes the weights have a variance, which a proposal
    /// with lighter tails than the integrand does not give.
    pub standard_error: f64,
    /// `(sum w)^2 / sum w^2`: between one and the number of draws. A small value says the
    /// estimate rests on a few draws; a large one does not show that the proposal covers the
    /// integrand.
    pub effective_sample_size: f64,
    /// The largest weight over the sum of the weights.
    pub largest_normalized_weight: f64,
    pub draws: usize,
    /// Draws whose integrand is exactly zero.
    pub zero_weight_draws: usize,
    /// Draws whose evaluation failed numerically.
    pub failed_draws: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

fn lower_cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    mantra_model::cholesky(matrix).map_err(|error| {
        MantraError::Numerical(format!(
            "importance sampling: the proposal covariance has no Cholesky factor ({error})"
        ))
    })
}

/// The importance-sampling estimate of one subject's marginal likelihood (see the module doc).
///
/// `model` is the plan bound to this subject's covariates; `centre` and `covariance` are the
/// proposal's, in the whitened coordinates of `whitening`. An estimate with every weight zero has
/// no logarithm and is an error that says so.
#[allow(clippy::too_many_arguments)]
pub fn subject_importance_estimate(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    centre: &[f64],
    covariance: &[Vec<f64>],
    key: ImportanceKey<'_>,
    settings: &ImportanceSettings,
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectImportanceEstimate> {
    settings.validate()?;
    let q = whitening.dimension();
    if centre.len() != q || covariance.len() != q {
        return Err(MantraError::Validation(format!(
            "importance sampling: a proposal of dimension {} for {q} random effects",
            centre.len()
        )));
    }
    let factor = lower_cholesky(covariance)?;
    let scale = settings.proposal_scale;
    // ln |s A|, the Jacobian of `z = centre + s A t`.
    let log_jacobian: f64 =
        q as f64 * math::ln(scale) + (0..q).map(|i| math::ln(factor[i][i])).sum::<f64>();
    let half_log_two_pi = 0.5 * math::ln(2.0 * std::f64::consts::PI);
    let log_proposal_constant = match settings.proposal {
        ImportanceProposal::Normal => -(q as f64) * half_log_two_pi,
        ImportanceProposal::StudentT { degrees_of_freedom } => {
            ln_gamma(0.5 * (degrees_of_freedom + q as f64))
                - ln_gamma(0.5 * degrees_of_freedom)
                - 0.5 * q as f64 * math::ln(degrees_of_freedom * std::f64::consts::PI)
        }
    } - log_jacobian;
    let mut rng = KeyedRng::new(
        key.seed,
        Some(key.run),
        0,
        subject.subject.0.as_str(),
        "importance_sampling/draws",
    );
    let mut log_weights = Vec::with_capacity(settings.draws);
    let (mut zero_weight_draws, mut failed_draws) = (0usize, 0usize);
    let mut first_failure = None;
    for _ in 0..settings.draws {
        let mut t = rng.sample_standard_normal_vector(q);
        if let ImportanceProposal::StudentT { degrees_of_freedom } = settings.proposal {
            // A chi-square with `nu` degrees of freedom is twice a Gamma(nu / 2).
            let chi_square = 2.0 * rng.sample_gamma(0.5 * degrees_of_freedom);
            let shrink = (degrees_of_freedom / chi_square).sqrt();
            for value in &mut t {
                *value *= shrink;
            }
        }
        let radius2: f64 = t.iter().map(|v| v * v).sum();
        let z: Vec<f64> = (0..q)
            .map(|i| centre[i] + scale * (0..=i).map(|j| factor[i][j] * t[j]).sum::<f64>())
            .collect();
        let log_proposal = log_proposal_constant
            + match settings.proposal {
                ImportanceProposal::Normal => -0.5 * radius2,
                ImportanceProposal::StudentT { degrees_of_freedom } => {
                    -0.5 * (degrees_of_freedom + q as f64)
                        * math::ln(1.0 + radius2 / degrees_of_freedom)
                }
            };
        match crate::observation_nll_at_eta(model, subject, &whitening.latent(&z), solver) {
            Ok(observation) if observation.is_nan() => {
                failed_draws += 1;
                first_failure
                    .get_or_insert_with(|| "the observation term is not a number".to_string());
                log_weights.push(f64::NEG_INFINITY);
            }
            Ok(observation) if observation == f64::INFINITY => {
                zero_weight_draws += 1;
                log_weights.push(f64::NEG_INFINITY);
            }
            Ok(observation) => {
                let log_integrand = -observation
                    - 0.5 * z.iter().map(|v| v * v).sum::<f64>()
                    - q as f64 * half_log_two_pi;
                log_weights.push(log_integrand - log_proposal);
            }
            Err(error) => {
                failed_draws += 1;
                first_failure.get_or_insert_with(|| error.to_string());
                log_weights.push(f64::NEG_INFINITY);
            }
        }
    }
    let largest = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if largest == f64::NEG_INFINITY {
        return Err(MantraError::Numerical(format!(
            "importance sampling: every one of subject {}'s {} draws has no weight ({zero_weight_draws} \
             with a zero integrand, {failed_draws} failed{})",
            subject.subject.0,
            settings.draws,
            first_failure
                .as_ref()
                .map(|message| format!(": {message}"))
                .unwrap_or_default()
        )));
    }
    // Weights relative to the largest: sums that neither overflow nor lose the small ones.
    let relative: Vec<f64> = log_weights
        .iter()
        .map(|lw| math::exp(lw - largest))
        .collect();
    let draws = settings.draws as f64;
    let sum: f64 = relative.iter().sum();
    let sum_of_squares: f64 = relative.iter().map(|w| w * w).sum();
    let mean = sum / draws;
    let variance = relative.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / (draws - 1.0);
    Ok(SubjectImportanceEstimate {
        log_likelihood: largest + math::ln(mean),
        standard_error: (variance / draws).sqrt() / mean,
        effective_sample_size: sum * sum / sum_of_squares,
        largest_normalized_weight: 1.0 / sum,
        draws: settings.draws,
        zero_weight_draws,
        failed_draws,
        first_failure,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_are_validated() {
        let settings = ImportanceSettings {
            draws: 100,
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 4.0,
            },
            proposal_scale: 1.0,
        };
        assert!(settings.validate().is_ok());
        assert!(ImportanceSettings {
            draws: 1,
            ..settings
        }
        .validate()
        .is_err());
        assert!(ImportanceSettings {
            proposal_scale: 0.0,
            ..settings
        }
        .validate()
        .is_err());
        assert!(ImportanceSettings {
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 2.0
            },
            ..settings
        }
        .validate()
        .is_err());
        assert!(lower_cholesky(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_err());
    }
}
