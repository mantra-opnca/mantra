//! What a variational stage reports (issue #55).

use super::VariationalPolicy;
use crate::expectation_maximization::SubjectUpdateFailure;
use mantra_information::subject_gradient::SubjectGradientRoute;
use mantra_model::ScientificModel;
use mantra_types::SubjectId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Why the stage stopped. Only `stationary` is convergence, and only of the bound on the run's
/// own fixed draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VariationalStop {
    /// Both gradients of the bound met the tolerance, on fixed draws.
    Stationary,
    Budget,
    /// No trial step lowered the bound while a gradient was above the tolerance.
    NoDecrease,
    /// Every shortened step landed on a point that could not be evaluated.
    FailedEvaluation,
}

impl VariationalStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::Budget => "budget",
            Self::NoDecrease => "no_decrease",
            Self::FailedEvaluation => "failed_evaluation",
        }
    }

    pub fn converged(self) -> bool {
        self == Self::Stationary
    }
}

/// One iteration: the bound on the iteration's draws at the point it ended on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VariationalIteration {
    pub iteration: usize,
    /// The expected observation term.
    pub observation: f64,
    /// The summed divergence of the posteriors from the prior.
    pub divergence: f64,
    /// `-ln pi` of the fit's population prior there; absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<f64>,
    pub population_gradient_norm: f64,
    pub posterior_gradient_norm: f64,
    /// Subject gradient evaluations, each over every draw.
    pub subject_evaluations: usize,
    /// Trial points refused because a draw could not be evaluated, or a covariance reached the
    /// fit's pivot floor. Each stays counted here; none is averaged away.
    #[serde(default)]
    pub failed_trials: usize,
    /// Sets of fresh draws with one that could not be evaluated at the accepted point, each
    /// replaced whole by a new set. Absent where there was none.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub failed_draw_sets: usize,
    /// Under `step_check: next_draws`: the values are read at the new point on the next iteration's
    /// draws, not on those its step was taken from. Never compared with a trace that has none.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub on_next_draws: bool,
    /// Of an amortized run's pretraining, whose `observation` is the observation term at the
    /// prior mean. An amortized run's terms are its batch's, scaled to the population, and its
    /// `posterior_gradient_norm` is the encoder's weights'.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pretraining: bool,
}

/// What each subject's bound gains, on a matched set of draws of its own, when its posterior is searched
/// on its own from the encoder's at the reported shared parameters: the price of reading every
/// posterior from one function. A lower bound of it where a search ends on its steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmortizationGap {
    /// The most steps each search took.
    pub steps: usize,
    /// Over `subjects`.
    pub total: f64,
    pub subjects: Vec<(SubjectId, f64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// A subject's Gaussian posterior on the whitened effects `z = L^-1 eta`, `L` the lower Cholesky
/// factor of the fitted Omega (`latent_seed.covariance_factor`), with prior `N(0, I)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPosterior {
    pub subject: SubjectId,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    /// The subject's term of the closing estimate, and its standard error; absent for a subject
    /// in `closing_failures`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_standard_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VariationalFitResult {
    pub objective_name: String,
    pub optimizer: String,
    pub metric: String,
    pub rules: VariationalPolicy,
    /// How every subject's gradient was taken.
    pub gradient_route: SubjectGradientRoute,
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// The bound at the reported point, estimated on draws no step read: a Monte Carlo estimate of
    /// a bound on the marginal negative log-likelihood, not that likelihood. Under a population
    /// prior it is `map(GaussianVariationalBound)`, the prior's negative log density added.
    /// Absent, with its standard error and `expected_observation`, where a closing draw could not
    /// be evaluated: the fit is kept and `closing_failures` names the subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_standard_error: Option<f64>,
    /// The bound's two parts, the divergence exact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_observation: Option<f64>,
    pub divergence: f64,
    /// Subjects with a closing draw that could not be evaluated, each with how many and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub closing_failures: Vec<SubjectUpdateFailure>,
    /// The bound at the reported point on the run's own draws; absent for a frozen read, which
    /// evaluates none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_objective: Option<f64>,
    /// The population prior and its parts of `objective` (issue #202).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    pub converged: bool,
    pub stop: VariationalStop,
    pub finite_accepted_point: bool,
    pub total_subjects: usize,
    /// Subjects whose posterior started at the prior because their conditional mode or curvature
    /// was not available, each with why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_started_subjects: Vec<SubjectUpdateFailure>,
    /// The population chart coordinates, by name, and their values at the reported point.
    pub parameters: Vec<String>,
    pub coordinates: Vec<f64>,
    pub iterations: Vec<VariationalIteration>,
    pub posteriors: Vec<SubjectPosterior>,
    /// The trained encoder of an amortized run, and its gap where `gap_steps` asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amortized_encoder: Option<super::AmortizedEncoder>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amortization_gap: Option<AmortizationGap>,
    pub subject_evaluations: usize,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed: Option<crate::iterative_two_stage::IterativeTwoStageLatentSeed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// What a frozen read of a declared encoder reports (issue #488): its binding, the subjects it
    /// could not read, and the verification and forecast blocks it was asked for. Present only
    /// under `amortization.read_only`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_read: Option<super::read::FrozenRead>,
    /// Where random effects are held at zero (issue #494), that the stage ran on the model
    /// without them: `model`, `posteriors` and `latent_seed` are in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
    /// Where the plan has occasion effects (issue #494), the single-level form the stage ran on:
    /// `model`, `parameters` and `coordinates` are the package's own; `posteriors` and
    /// `latent_seed` name an effect per occasion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_level_form: Option<String>,
}
