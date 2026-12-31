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

mod amortized;
mod basis;
mod encoder;
mod encoder_tape;
pub mod family;
mod fit;
pub mod global_field;
pub mod objective;
mod posterior_search;
pub mod read;
mod result;

pub use encoder::{
    AmortizedEncoder, EncoderBinding, EncoderScales, EncoderShape, ENCODER_BINDING_SCHEMA,
};
pub use family::PosteriorFamily;
pub use fit::fit_variational;
pub use read::{
    ForecastReport, ForecastRequest, FrozenRead, ReadVerification, ReadVerificationReport,
};
pub use result::{
    AmortizationGap, SubjectPosterior, VariationalFitResult, VariationalIteration, VariationalStop,
};

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The objective's name, as a result and a stage header report it: the negative evidence lower
/// bound under a Gaussian posterior per subject.
pub const GAUSSIAN_VARIATIONAL_BOUND: &str = "GaussianVariationalBound";

/// The bound where every posterior is one encoder's function of the subject's records: a looser
/// bound of the same likelihood, named apart because the encoder is part of what is minimized.
pub const AMORTIZED_GAUSSIAN_VARIATIONAL_BOUND: &str = "AmortizedGaussianVariationalBound";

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

/// Where a step without a decrease test is found to be one that can be evaluated (issue #484).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepCheck {
    /// The new point is evaluated on the draws the step was taken from, and again on the next
    /// iteration's for that iteration's gradient.
    #[default]
    SameDraws,
    /// The new point is evaluated on the next iteration's draws alone, which gives that iteration's
    /// gradient too: one evaluation an iteration. Joint Adam on fresh draws without an encoder.
    /// Every value of the trace after the first is then read on draws its step did not see.
    NextDraws,
}

impl StepCheck {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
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

/// What the encoder reads of a record's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ObservationInput {
    /// The value over its endpoint's mean absolute value.
    Raw,
    /// The value over the subject's typical prediction there, the article's normalization. Where
    /// that prediction is zero the subject is refused by name, never clipped.
    TypicalRatio,
    /// The value less the typical prediction, over the root mean square of the endpoint's
    /// differences: defined where the prediction is zero.
    TypicalDifference,
    /// `(y - mu) / sqrt(R_jj)` (issue #488): the record's residual at the typical prediction over
    /// the standard deviation of its own law there, from the one observation-moment reader the
    /// weighted residuals use. A log-normal record is read on the log scale. A record whose law
    /// gives no variance, a censored record and a zero variance are refused by subject and row;
    /// no working weight stands in. Its scale is one, fixed, and not read from the training set.
    TypicalStandardized,
    /// The record's residuals whitened by the first-order marginal law of its subject (issue #488):
    /// `L r = y - mu` with `L L^T = J Omega J^T + R`, `J` the latent Jacobian at zero, in record
    /// order, through the one linearized-covariance builder. Defined for the built-in Gaussian
    /// families; a custom likelihood, a censored record and a law with no Cholesky factor are
    /// refused by name. Its scale is one, fixed. Never called a conditional weighted residual.
    PopulationWhitened,
}

impl ObservationInput {
    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::TypicalRatio => "typical_ratio",
            Self::TypicalDifference => "typical_difference",
            Self::TypicalStandardized => "typical_standardized",
            Self::PopulationWhitened => "population_whitened",
        }
    }

    /// Whether the input is a residual on a unit scale of its own, so that no scale is read from
    /// the training subjects.
    pub fn is_standardized(self) -> bool {
        matches!(self, Self::TypicalStandardized | Self::PopulationWhitened)
    }
}

/// The amortized schedule (issue #55): one encoder reads each subject's records and gives its
/// posterior, and Adam moves its weights and the shared parameters together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Amortization {
    #[serde(default)]
    pub encoder: EncoderShape,
    pub observation_input: ObservationInput,
    /// Whether each dose is a token too.
    pub reads_doses: bool,
    /// Numeric baseline covariates the two output heads read, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<String>,
    /// The standard deviation every latent coordinate's posterior starts near, in prior units.
    pub initial_sd: f64,
    /// The rate of the encoder's weights; the shared parameters read the policy's own `adam`.
    pub adam: AdamSettings,
    /// Subjects per step, every subject when absent. The bound of a batch is scaled to the
    /// population.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_subjects: Option<usize>,
    /// Adam steps of the fixed effects on the observation term at the prior mean, before the
    /// encoder starts. The typical predictions the encoder reads are frozen after them.
    pub pretraining_iterations: usize,
    /// The first steps of the encoder, which hold every residual parameter and Omega where they
    /// are. Free before the encoder has learned to read an effect, the residual scale takes that
    /// effect's variance and Omega gives it up, and neither comes back.
    pub warmup_iterations: usize,
    /// At most this many posterior steps per subject measure the amortization gap; zero for none.
    pub gap_steps: usize,
    /// An encoder to start from. With no iterations it is only read: new subjects' posteriors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<AmortizedEncoder>,
    /// The frozen read (issue #488): `start`'s encoder pass alone over the subjects, no bound
    /// evaluated, no posterior searched and no parameter moved. The result holds each subject's
    /// posterior mean and covariance and no objective. Needs `start` and `iterations: 0`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub read_only: bool,
    /// What a frozen read is checked against, each arm named and costed (issue #488).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<read::ReadVerification>,
    /// A frozen read's forecast (issue #488): each subject's posterior from its records up to a
    /// declared time, pushed through the fitted factor and the shared simulator to its later ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast: Option<read::ForecastRequest>,
}

impl Amortization {
    fn validate(&self, rules: &VariationalPolicy) -> Result<()> {
        let refuse = |message: String| {
            Err(MantraError::Validation(format!(
                "variational.amortization: {message}"
            )))
        };
        if rules.schedule
            != (VariationalSchedule::Joint {
                optimizer: JointOptimizer::Adam,
            })
        {
            return refuse(format!(
                "an encoder's weights and the shared parameters move together by Adam; declare \
                 the schedule `joint` with `adam`, not `{}`",
                rules.schedule.name()
            ));
        }
        if rules.posterior_start != PosteriorStart::Prior {
            return refuse(
                "every posterior is the encoder's, so none starts at a conditional mode; declare \
                 `posterior_start: prior`"
                    .into(),
            );
        }
        let EncoderShape {
            width,
            hidden,
            heads,
            layers,
        } = self.encoder;
        if heads == 0 || hidden == 0 || layers == 0 || width == 0 || !width.is_multiple_of(heads) {
            return refuse(format!(
                "encoder: every size must be at least one and width ({width}) a multiple of heads \
                 ({heads})"
            ));
        }
        for (name, value) in [
            ("initial_sd", self.initial_sd),
            ("adam.learning_rate", self.adam.learning_rate),
            ("adam.final_learning_rate", self.adam.final_learning_rate),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return refuse(format!(
                    "{name} must be a positive finite number, got {value}"
                ));
            }
        }
        if self.batch_subjects == Some(0) {
            return refuse("batch_subjects must be at least one".into());
        }
        if self.start.is_some() && self.pretraining_iterations > 0 {
            return refuse(
                "a declared start holds the typical predictions it was trained on, so a \
                 pretraining would move away from them; declare `pretraining_iterations: 0`"
                    .into(),
            );
        }
        if self.gap_steps > 0
            && rules.posterior_optimizer == PosteriorOptimizer::NaturalGradient
            && !rules.family.has_natural_gradient()
        {
            return refuse(format!(
                "gap_steps searches each posterior by the natural gradient, which the {} family \
                 has not; declare the posterior optimizer `lbfgs`",
                rules.family.name()
            ));
        }
        if self.read_only {
            if self.start.is_none() {
                return refuse("read_only reads a declared `start` encoder, and none is".into());
            }
            if rules.iterations > 0 {
                return refuse(format!(
                    "read_only moves nothing, so `iterations` must be 0, not {}",
                    rules.iterations
                ));
            }
            if self.gap_steps > 0 {
                return refuse(
                    "read_only evaluates no bound; a refinement from the encoder's posteriors is \
                     `verification.refinement_steps`, not `gap_steps`"
                        .into(),
                );
            }
            if let Some(verification) = &self.verification {
                verification.validate(rules)?;
            }
            if let Some(forecast) = &self.forecast {
                forecast.validate()?;
            }
        } else if self.verification.is_some() || self.forecast.is_some() {
            return refuse(
                "`verification` and `forecast` are a frozen read's; declare `read_only: true`"
                    .into(),
            );
        }
        Ok(())
    }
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
    /// How a step is found to land on a point that can be evaluated; absent where it is the
    /// default, `same_draws`.
    #[serde(default, skip_serializing_if = "StepCheck::is_default")]
    pub step_check: StepCheck,
    /// Posteriors by an encoder in place of free ones per subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amortization: Option<Amortization>,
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
            step_check: StepCheck::SameDraws,
            amortization: None,
        }
    }
}

impl VariationalPolicy {
    /// The name of what these rules minimize.
    pub fn objective_name(&self) -> &'static str {
        match self.amortization {
            Some(_) => AMORTIZED_GAUSSIAN_VARIATIONAL_BOUND,
            None => GAUSSIAN_VARIATIONAL_BOUND,
        }
    }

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
        if self.step_check == StepCheck::NextDraws {
            let joint_adam = VariationalSchedule::Joint {
                optimizer: JointOptimizer::Adam,
            };
            let other = if self.amortization.is_some() {
                Some("an encoder gives the posteriors (`amortization`)")
            } else if self.schedule != joint_adam {
                Some("the schedule is not `joint` with `adam`")
            } else if self.draw_rule != DrawRule::Fresh {
                Some("the draws are `fixed`, so the next iteration's are the step's own")
            } else {
                None
            };
            if let Some(other) = other {
                return refuse(format!(
                    "variational.step_check `next_draws` is defined for the `joint` schedule with \
                     `adam` on `fresh` draws and no encoder: {other}; declare `same_draws`"
                ));
            }
        }
        if let Some(amortization) = &self.amortization {
            amortization.validate(self)?;
        }
        let read_only = self.amortization.as_ref().is_some_and(|a| a.read_only);
        if self.iterations == 0 && !read_only {
            return refuse(
                "variational.iterations must be at least one; a declared encoder is read without \
                 moving anything under `amortization.read_only: true` (issue #488)"
                    .into(),
            );
        }
        if self.evaluation_draws < 2 {
            return refuse("variational.evaluation_draws must be at least two".into());
        }
        Ok(())
    }
}
