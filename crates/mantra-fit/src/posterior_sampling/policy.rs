//! The declared rules of a posterior-sampling stage (issue #304, `docs/posterior-sampling.md`):
//! `FitConfig::posterior_sampling`, `mantra fit --sampling-request`.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::gibbs::GibbsSettings;
use super::nuts::NutsSettings;

/// The stage's name, as a result and a stage header report it: the joint posterior of the
/// population parameters and every subject's random effects under a declared population prior.
pub const POSTERIOR_SAMPLING_OBJECTIVE: &str = "BayesianJointContinuous";

/// Where each chain starts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StartPolicy {
    /// The package's point, every subject's random effects at its conditional mode there (one
    /// production Laplace evaluation), each chain's population coordinates moved by a uniform
    /// draw in `[-jitter, jitter]` chart units on a stream keyed by the chain. A subject with no
    /// mode starts at its prior mean and is named.
    Package { jitter: f64 },
    /// A draw of the population prior per chain (the prior-predictive draws, keyed by the chain),
    /// every subject's random effects at the prior mean. The prior must be proper.
    Prior,
}

/// What the stage reports as its model, the point a following pipeline stage starts from. A
/// posterior sample has no point estimate: a summary enters a later stage only where it is
/// declared here, and the result names it as one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputModel {
    /// The stage's own starting point.
    Start,
    /// Each chart coordinate's posterior mean over the retained draws of every chain.
    PosteriorMean,
    /// Each chart coordinate's posterior median over the retained draws of every chain.
    PosteriorMedian,
}

impl OutputModel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::PosteriorMean => "posterior_mean",
            Self::PosteriorMedian => "posterior_median",
        }
    }
}

/// When a run is qualified (Vehtari et al. 2021; `docs/extended-inference.md` section 5,
/// "Diagnostics and qualification"). A failed gradient or proposal always unqualifies it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct QualificationRule {
    /// The largest rank-normalized R-hat of a population coordinate.
    pub maximum_r_hat: f64,
    /// The smallest bulk and tail effective sample size of a population coordinate, per chain.
    pub minimum_ess_per_chain: f64,
    /// The most divergent transitions after warm-up (NUTS).
    pub maximum_divergences: usize,
}

impl Default for QualificationRule {
    fn default() -> Self {
        Self {
            maximum_r_hat: 1.01,
            minimum_ess_per_chain: 100.0,
            maximum_divergences: 0,
        }
    }
}

/// The declared rules of a posterior-sampling stage. Every field has a default, so a request may
/// name only what it changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PosteriorSamplingPolicy {
    /// The master seed of every chain's streams.
    pub seed: u64,
    pub chains: usize,
    /// Warm-up transitions per chain: adapted, identified, and kept out of every summary.
    pub warmup: usize,
    /// Retained transitions per chain.
    pub draws: usize,
    pub start: StartPolicy,
    /// Whether every retained draw keeps each subject's random effects (in the draws artifact).
    pub retain_latent: bool,
    pub output_model: OutputModel,
    pub qualification: QualificationRule,
    /// `nuts`'s settings; refused for `metropolis-gibbs`. Absent, Stan's defaults.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nuts: Option<NutsSettings>,
    /// `metropolis-gibbs`'s settings; refused for `nuts`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metropolis_gibbs: Option<GibbsSettings>,
}

impl Default for PosteriorSamplingPolicy {
    fn default() -> Self {
        Self {
            seed: 20_261_304,
            chains: 4,
            warmup: 1000,
            draws: 1000,
            start: StartPolicy::Package { jitter: 0.2 },
            retain_latent: false,
            output_model: OutputModel::Start,
            qualification: QualificationRule::default(),
            nuts: None,
            metropolis_gibbs: None,
        }
    }
}

impl PosteriorSamplingPolicy {
    /// Checks the rules for the sampler `kernel` (`nuts` or `metropolis-gibbs`).
    pub(crate) fn validate_for(&self, kernel: &str) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if self.chains == 0 {
            return refuse("posterior_sampling.chains must be at least one".into());
        }
        if self.draws < 4 {
            return refuse(format!(
                "posterior_sampling.draws must be at least 4 per chain (split R-hat halves each \
                 chain), got {}",
                self.draws
            ));
        }
        if let StartPolicy::Package { jitter } = self.start {
            if !(jitter.is_finite() && jitter >= 0.0) {
                return refuse(format!(
                    "posterior_sampling.start.jitter must be a nonnegative finite number of \
                     chart units, got {jitter}"
                ));
            }
        }
        let rule = &self.qualification;
        if !(rule.maximum_r_hat.is_finite() && rule.maximum_r_hat >= 1.0) {
            return refuse(format!(
                "posterior_sampling.qualification.maximum_r_hat must be at least one, got {}",
                rule.maximum_r_hat
            ));
        }
        if !(rule.minimum_ess_per_chain.is_finite() && rule.minimum_ess_per_chain >= 0.0) {
            return refuse(format!(
                "posterior_sampling.qualification.minimum_ess_per_chain must be a nonnegative \
                 finite number, got {}",
                rule.minimum_ess_per_chain
            ));
        }
        match kernel {
            "nuts" => {
                if self.metropolis_gibbs.is_some() {
                    return refuse(
                        "posterior_sampling.metropolis_gibbs is read only by the \
                         metropolis-gibbs sampler, not nuts"
                            .into(),
                    );
                }
                self.nuts_settings().validate()
            }
            _ => {
                if self.nuts.is_some() {
                    return refuse(
                        "posterior_sampling.nuts is read only by the nuts sampler, not \
                         metropolis-gibbs"
                            .into(),
                    );
                }
                self.gibbs_settings().validate()
            }
        }
    }

    pub(crate) fn nuts_settings(&self) -> NutsSettings {
        self.nuts.clone().unwrap_or_default()
    }

    pub(crate) fn gibbs_settings(&self) -> GibbsSettings {
        self.metropolis_gibbs.clone().unwrap_or_default()
    }
}
