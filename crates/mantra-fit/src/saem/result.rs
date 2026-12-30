//! What a SAEM stage reports (issue #54).

use mantra_engine::conditional_sampler::KernelCounts;
use mantra_model::mu_reference::MuReferenceAnalysis;
use mantra_model::ScientificModel;
use mantra_types::SubjectId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::SaemPolicy;
use crate::expectation_maximization::{PopulationMove, SubjectUpdateFailure};

/// Why the stage stopped. Only `stationary` is convergence: a completed schedule is a budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SaemStop {
    /// The schedule completed and the declared stationarity test passed.
    Stationary,
    /// The schedule completed; the stationarity test was not applied, could not be decided, or
    /// did not pass (`stationarity` says which).
    ScheduleComplete,
    /// A subject's chains could not be started or continued at an iterate.
    FailedSubjectUpdate,
    /// The M-step's Omega was at or below the fit's covariance pivot floor.
    CovariancePivotFloor,
    /// The M-step could not be formed.
    MStepFailed,
}

impl SaemStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::ScheduleComplete => "schedule_complete",
            Self::FailedSubjectUpdate => "failed_subject_update",
            Self::CovariancePivotFloor => "covariance_pivot_floor",
            Self::MStepFailed => "m_step_failed",
        }
    }

    pub fn converged(self) -> bool {
        self == Self::Stationary
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SaemPhase {
    BurnIn,
    Accumulation,
}

/// One iteration: the chains' sweeps at the iterate and the M-step from the averaged statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemIteration {
    pub iteration: usize,
    pub phase: SaemPhase,
    /// The stochastic-approximation step size of this iteration.
    pub step_size: f64,
    /// Whether the random-walk scales adapted in this iteration.
    pub adapting: bool,
    /// The chart coordinates the iteration started from, in `SaemFitResult::parameters`' order.
    pub coordinates: Vec<f64>,
    /// What every chain of every subject proposed in this iteration, per kernel
    /// (`prior_independence`, `random_walk`, `coordinate_walk`).
    pub proposals: [KernelCounts; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<SubjectUpdateFailure>,
    /// The closed form's moves of the mu-referenced population parameters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub population_moves: Vec<PopulationMove>,
    /// Iterations whose states the surrogate averaged over.
    pub retained_iterations: usize,
    /// The averaging weight of the iterations dropped at the retention cap in this iteration.
    pub dropped_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_before: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_after: Option<f64>,
    pub surrogate_iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_stop: Option<String>,
    /// The variances the declared annealing kept from falling faster than its rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annealed_variances: Option<usize>,
    /// The largest change from the iterate to the next, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_change: Option<f64>,
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// The chains over the whole run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemChainSummary {
    pub chains_per_subject: usize,
    /// Per kernel, over every chain, subject and iteration.
    pub proposals: [KernelCounts; 3],
    /// The smallest, median and largest full-vector random-walk scale the adaptation left, in
    /// prior standard deviations.
    pub random_walk_scale: [f64; 3],
    /// Subjects with a proposal whose evaluation failed numerically, with the first message:
    /// such a proposal is counted in its kernel's `failed` and never accepted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_proposals: Vec<(SubjectId, String)>,
}

/// The stage's stationarity statistic: the stochastic-approximation averages, over the averaging
/// phase, of the complete-data score and of Louis' pieces, in the closures' chart
/// (`parameters`). It is the stage's own stop statistic at varying iterates, not an information
/// matrix of the estimate: `mantra information` computes that at a fixed point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemStationarity {
    pub parameters: Vec<String>,
    /// The averaged estimate of the marginal negative log-likelihood's gradient (Fisher's
    /// identity: the conditional expectation of the complete-data one).
    pub score: Vec<f64>,
    /// Whether the averaged information (expected complete-data Hessian less the score's
    /// conditional covariance) has a Cholesky factor.
    pub information_positive_definite: bool,
    /// `0.5 score' information^-1 score`: the decrease a Newton step would predict. None where
    /// the information has no factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newton_decrement: Option<f64>,
    pub tolerance: f64,
    pub passed: bool,
    /// Why the test was not decided, where it was not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undecided: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemFitResult {
    pub objective_name: String,
    /// The evaluator whose value `objective` reports at the final iterate, or `none`.
    pub evaluator: String,
    pub surrogate: String,
    pub optimizer: String,
    pub metric: String,
    pub rules: SaemPolicy,
    /// The fitted model: the last iterate.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// The evaluator's value at the reported point: one evaluation, made after the schedule. The
    /// stage itself computes no marginal likelihood. Absent where the rules asked for no
    /// evaluation (`marginal_evaluation: false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub converged: bool,
    pub stop: SaemStop,
    /// The reported point is a complete finite evaluation, every subject included; without an
    /// evaluation, one at which every chain has a density.
    pub finite_accepted_point: bool,
    pub total_subjects: usize,
    /// The subjects the final evaluation has no mode for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    /// The chart coordinates of every iteration's `coordinates`, by name.
    pub parameters: Vec<String>,
    pub iterations: Vec<SaemIteration>,
    pub chains: SaemChainSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stationarity: Option<SaemStationarity>,
    /// Which population parameters the closed form moved and why the others were not.
    pub mu_reference: MuReferenceAnalysis,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regressed_coefficients: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unregressed_coefficients: Vec<(String, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<crate::BlockEvaluationReport>,
    pub boundary_diagnostics: Vec<String>,
    pub laplace_evaluations: usize,
    pub surrogate_evaluations: usize,
    /// The final evaluation's conditional modes, in the whitened basis of the reported Omega.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed: Option<crate::iterative_two_stage::IterativeTwoStageLatentSeed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// The declared population prior the stage maximized the posterior under (issue #202).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// That prior where the rules asked for no marginal evaluation: its own terms, with no
    /// objective beside them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior_alone: Option<Box<crate::population_prior::PopulationPriorAlone>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
    /// The single-level form the stage ran on, where the plan has occasion effects (issue #308):
    /// `model` is in the package's own form, the stage's trace and effects are in this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_level_form: Option<String>,
    /// Where random effects are held at zero (issue #494), that the stage ran on the model
    /// without them: `model` and `latent_seed` are in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
}
