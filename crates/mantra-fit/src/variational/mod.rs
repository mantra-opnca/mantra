//! Variational EM (issues #55 and #177, `docs/variational.md`), research: the shared parameters
//! and one Gaussian posterior per subject minimize the negative evidence lower bound
//! [`GAUSSIAN_VARIATIONAL_BOUND`], by a declared schedule.
//!
//! Five choices are kept apart. The *target* is the bound of [`objective`], never
//! `LaplaceContinuous` and never a marginal likelihood. The *posterior family* is
//! [`PosteriorFamily`]. The *schedule* says when each block moves ([`VariationalSchedule`]). The
//! *optimizer* of each block, and the geometry the posterior's steps are taken in, are declared
//! with it. The *gradient route* is runtime policy: it is recorded in the result and changes no
//! declared choice.
//!
//! It is a research stage: opt-in, never the production estimator, never authoritative in a
//! pipeline and with no uncertainty of its own. A result's bound is compared with another method's
//! only after both points are scored by one evaluation (`importance-sampling`).

pub mod family;
mod fit;
pub mod objective;
mod posterior_search;
mod result;

pub use family::PosteriorFamily;
pub use fit::fit_variational;
pub use result::{SubjectPosterior, VariationalFitResult, VariationalIteration, VariationalStop};

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The objective's name, as a result and a stage header report it: the negative evidence lower
/// bound under a Gaussian posterior per subject.
pub const GAUSSIAN_VARIATIONAL_BOUND: &str = "GaussianVariationalBound";

/// How the blocks of a joint schedule are stepped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JointOptimizer {
    /// One limited-memory quasi-Newton state over the shared and variational parameters.
    Lbfgs,
    /// One Adam state over both.
    Adam,
    /// Adam on the shared parameters and a natural-gradient step on each subject's posterior.
    NaturalGradientAdam,
}

/// How each subject's posterior is refreshed at fixed shared parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorOptimizer {
    /// Steps along the natural gradient under the Gaussian's exact Fisher metric, each accepted on
    /// a decrease of the subject's own term. `mean_field` and `structured` only.
    NaturalGradient,
    Lbfgs,
}

/// How the shared parameters are stepped at fixed posteriors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopulationOptimizer {
    Lbfgs,
    Adam,
}

/// When each block moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VariationalSchedule {
    /// Every parameter moves at once.
    Joint { optimizer: JointOptimizer },
    /// Each iteration refreshes every posterior by at most `posterior_steps` steps at fixed
    /// shared parameters, then takes `population_steps` steps of the shared parameters at fixed
    /// posteriors. With `closed_form` the shared M-step first moves Omega and the mu-referenced
    /// parameters to their exact conditional optimum.
    Alternating {
        posterior_steps: usize,
        population_steps: usize,
        population_optimizer: PopulationOptimizer,
        #[serde(default)]
        closed_form: bool,
    },
    /// The shared parameters descend `min_q F(theta, q)` by L-BFGS: every trial point's posteriors
    /// are optimized to the inner tolerance (at most `posterior_steps` steps each), so the
    /// gradient is the profile's by the envelope theorem.
    Profiled { posterior_steps: usize },
}

impl VariationalSchedule {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Joint { .. } => "joint",
            Self::Alternating { .. } => "alternating",
            Self::Profiled { .. } => "profiled",
        }
    }

    /// Whether the shared parameters move by Adam, which alone may read fresh draws.
    pub(crate) fn steps_by_adam(&self) -> bool {
        matches!(
            self,
            Self::Joint {
                optimizer: JointOptimizer::Adam | JointOptimizer::NaturalGradientAdam,
            } | Self::Alternating {
                population_optimizer: PopulationOptimizer::Adam,
                ..
            }
        )
    }
}

/// Which draws an iteration's expectation reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DrawRule {
    /// The same noise at every iteration, in antithetic pairs whose second moment is the identity
    /// exactly: the bound is a smooth deterministic function with a gradient test.
    Fixed,
    /// New antithetic noise at every iteration (Adam only). Such a run stops on its budget and is
    /// never `converged`.
    Fresh,
}

/// Adam's settings (Kingma and Ba 2015); the rate moves geometrically from the first to the last.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdamSettings {
    pub learning_rate: f64,
    pub final_learning_rate: f64,
}

impl Default for AdamSettings {
    fn default() -> Self {
        Self {
            learning_rate: 0.02,
            final_learning_rate: 0.002,
        }
    }
}

/// Where every posterior starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorStart {
    /// The Gaussian at the subject's conditional mode with the inverse of its conditional Hessian,
    /// projected on the family. A subject with no such Gaussian starts at the prior and is named.
    Laplace,
    /// `N(0, I)`.
    Prior,
}

/// The declared rules of the stage: a `mantra fit --variational-request`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VariationalPolicy {
    /// The master seed of every draw.
    pub seed: u64,
    pub family: PosteriorFamily,
    /// Reparameterized draws per subject and iteration, even: they come in antithetic pairs.
    pub draws: usize,
    pub draw_rule: DrawRule,
    pub schedule: VariationalSchedule,
    /// The posterior steps of the alternating and profiled schedules; a joint one reads its own.
    pub posterior_optimizer: PosteriorOptimizer,
    #[serde(default)]
    pub adam: AdamSettings,
    pub posterior_start: PosteriorStart,
    pub iterations: usize,
    /// The run is `stationary` where the shared parameters' gradient and the posteriors' gradient
    /// (in the Fisher norm for a family that has one) are both below this.
    pub gradient_tolerance: f64,
    /// A subject's posterior search stops below this norm of its gradient.
    pub posterior_tolerance: f64,
    /// Independent draws per subject of the closing estimate, the stage's reported objective.
    pub evaluation_draws: usize,
}

impl Default for VariationalPolicy {
    fn default() -> Self {
        Self {
            seed: 20_261_222,
            family: PosteriorFamily::Structured,
            draws: 16,
            draw_rule: DrawRule::Fixed,
            schedule: VariationalSchedule::Profiled {
                posterior_steps: 30,
            },
            posterior_optimizer: PosteriorOptimizer::NaturalGradient,
            adam: AdamSettings::default(),
            posterior_start: PosteriorStart::Laplace,
            iterations: 100,
            gradient_tolerance: 1e-3,
            posterior_tolerance: 1e-5,
            evaluation_draws: 1000,
        }
    }
}

impl VariationalPolicy {
    /// Refuses a request that says two things at once, before anything runs.
    pub(crate) fn validate(&self, k: usize) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        self.family.validate(k)?;
        if self.draws < 2 || !self.draws.is_multiple_of(2) {
            return refuse(format!(
                "variational.draws must be an even number, at least two (antithetic pairs), got {}",
                self.draws
            ));
        }
        let noise = self.family.noise(k);
        if self.draw_rule == DrawRule::Fixed && self.draws < 2 * noise {
            return refuse(format!(
                "variational.draws is {}: fixed draws are matched to the identity's second moment, \
                 which takes at least {} for a {} posterior of {k} latent coordinates; raise it or \
                 declare `fresh` draws",
                self.draws,
                2 * noise,
                self.family.name()
            ));
        }
        if self.draw_rule == DrawRule::Fresh && !self.schedule.steps_by_adam() {
            return refuse(
                "variational.draw_rule `fresh` changes the objective at every iteration, which a \
                 line search cannot compare: only a schedule whose shared parameters step by Adam \
                 reads it"
                    .into(),
            );
        }
        let natural = match self.schedule {
            VariationalSchedule::Joint { optimizer } => {
                optimizer == JointOptimizer::NaturalGradientAdam
            }
            VariationalSchedule::Alternating {
                posterior_steps,
                population_steps,
                ..
            } => {
                if posterior_steps == 0 || population_steps == 0 {
                    return refuse(
                        "variational.schedule: an alternating schedule takes at least one posterior \
                         and one population step"
                            .into(),
                    );
                }
                self.posterior_optimizer == PosteriorOptimizer::NaturalGradient
            }
            VariationalSchedule::Profiled { posterior_steps } => {
                if posterior_steps == 0 {
                    return refuse(
                        "variational.schedule: a profiled schedule takes at least one posterior step"
                            .into(),
                    );
                }
                self.posterior_optimizer == PosteriorOptimizer::NaturalGradient
            }
        };
        if natural && !self.family.has_natural_gradient() {
            return refuse(format!(
                "variational: the {} family has no closed-form Fisher metric here, so a \
                 natural-gradient step is not defined for it; declare the posterior optimizer \
                 `lbfgs`",
                self.family.name()
            ));
        }
        for (name, value) in [
            ("adam.learning_rate", self.adam.learning_rate),
            ("adam.final_learning_rate", self.adam.final_learning_rate),
            ("gradient_tolerance", self.gradient_tolerance),
            ("posterior_tolerance", self.posterior_tolerance),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return refuse(format!(
                    "variational.{name} must be a positive finite number, got {value}"
                ));
            }
        }
        if self.iterations == 0 || self.evaluation_draws < 2 {
            return refuse(
                "variational.iterations must be at least one and variational.evaluation_draws at \
                 least two"
                    .into(),
            );
        }
        Ok(())
    }
}
