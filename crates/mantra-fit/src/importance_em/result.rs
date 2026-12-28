//! What an importance-sampling EM stage reports (issue #304).

use mantra_model::mu_reference::MuReferenceAnalysis;
use mantra_model::ScientificModel;
use mantra_types::SubjectId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::ImportanceEmPolicy;
use crate::expectation_maximization::{PopulationMove, SubjectUpdateFailure};
use crate::importance::ImportanceEvaluationResult;

/// Why the stage stopped. Only `stationary` is convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImportanceEmStop {
    /// An accepted step's upper bound on the change in `Q` fell below the tolerance, at an
    /// iterate with no failed draw.
    Stationary,
    /// The declared number of accepted iterates ran.
    Budget,
    /// A step's ascent could not be resolved within the declared largest sample.
    DrawBudget,
    /// A subject had no draw with a weight (or no proposal) and the failed-subject policy
    /// refused the iteration.
    FailedSubjectUpdate,
    /// The Laplace evaluation that places the proposals failed.
    FailedEvaluation,
    /// The M-step's Omega was at or below the fit's covariance pivot floor.
    CovariancePivotFloor,
    /// The M-step could not be formed, or its candidate could not be scored at the draws.
    MStepFailed,
}

impl ImportanceEmStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::Budget => "budget",
            Self::DrawBudget => "draw_budget",
            Self::FailedSubjectUpdate => "failed_subject_update",
            Self::FailedEvaluation => "failed_evaluation",
            Self::CovariancePivotFloor => "covariance_pivot_floor",
            Self::MStepFailed => "m_step_failed",
        }
    }

    pub fn converged(self) -> bool {
        self == Self::Stationary
    }
}

/// One evaluation of the ascent rule: the change in `Q` the M-step makes at the iterate's draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEmAscent {
    /// Draws per subject the M-step was taken from.
    pub draws_per_subject: usize,
    /// `sum_i sum_s w_is [l_c(psi_new; x_is) - l_c(psi; x_is)]`, plus the population prior's
    /// change where one is declared.
    pub delta_q: f64,
    /// Its asymptotic standard error (the ratio estimator's, per subject, in quadrature).
    pub standard_error: f64,
    /// `delta_q - z_alpha ASE`.
    pub lower_bound: f64,
    /// `delta_q + z_gamma ASE`.
    pub upper_bound: f64,
    pub accepted: bool,
}

/// One iterate: the E-step's draws, every M-step taken from them, and the outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEmIteration {
    pub iteration: usize,
    /// The chart coordinates the iterate started from, in `ImportanceEmFitResult::parameters`'
    /// order.
    pub coordinates: Vec<f64>,
    /// Subjects whose proposal was placed by a Laplace evaluation at this iterate.
    pub mode_placed_subjects: usize,
    /// Of those, the subjects refreshed because their moment-adapted proposal fell below the
    /// floor (`moment_adaptation`, `hybrid`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refreshed_subjects: Vec<SubjectId>,
    /// Subjects the Laplace evaluation has no mode for, whose proposal is the prior's own location
    /// and scale (a plan with `model_events` only, whose rules make a density jump).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_placed_subjects: Vec<SubjectId>,
    /// Draws whose integrand is exactly zero, over every subject, at the iterate's final sample.
    pub zero_weight_draws: usize,
    /// Draws whose evaluation failed numerically: an iterate with one is not stationary.
    pub failed_draws: usize,
    /// The smallest effective sample size of a subject's weights at the final sample.
    pub smallest_effective_sample_size: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<SubjectUpdateFailure>,
    /// Subjects whose previous points stood in for them (`carry_previous`), with the iterate the
    /// points came from.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub carried_subjects: Vec<(SubjectId, usize)>,
    /// Every evaluation of the ascent rule at this iterate, the sample growing between them.
    pub ascents: Vec<ImportanceEmAscent>,
    /// The closed form's moves at the last M-step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub population_moves: Vec<PopulationMove>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_before: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_after: Option<f64>,
    pub surrogate_iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_stop: Option<String>,
    /// The largest change from the iterate to the next, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_change: Option<f64>,
    pub accepted: bool,
    /// The draws per subject the next iterate starts from (their equation 15).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_draws: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEmFitResult {
    pub objective_name: String,
    /// The evaluator whose value `objective` is at the final iterate.
    pub evaluator: String,
    pub surrogate: String,
    pub optimizer: String,
    pub metric: String,
    pub rules: ImportanceEmPolicy,
    /// The fitted model: the last accepted iterate.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// The final evaluation's objective: the evaluation-only importance estimate at the reported
    /// point, on its own streams (plus a declared population prior).
    pub objective: f64,
    /// Its standard error.
    pub objective_standard_error: f64,
    pub converged: bool,
    pub stop: ImportanceEmStop,
    /// The reported point's final evaluation is complete, every subject included.
    pub finite_accepted_point: bool,
    pub total_subjects: usize,
    /// The subjects the final Laplace evaluation has no mode for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    /// The chart coordinates of every iteration's `coordinates`, by name.
    pub parameters: Vec<String>,
    pub iterations: Vec<ImportanceEmIteration>,
    /// The evaluation at the reported point, whole.
    pub final_evaluation: Box<ImportanceEvaluationResult>,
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
    /// Every draw the E-steps evaluated, appended ones included.
    pub draws_evaluated: u64,
    /// The final Laplace evaluation's conditional modes, in the whitened basis of the reported
    /// Omega.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed: Option<crate::iterative_two_stage::IterativeTwoStageLatentSeed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// The declared population prior the stage maximized the posterior under (issue #202).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// The single-level form the stage ran on, where the plan has occasion effects (issue #308):
    /// `model` is in the package's own form, the stage's trace and effects are in this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_level_form: Option<String>,
    /// Where random effects are held at zero (issue #494), that the stage ran on the model
    /// without them: `model` and `latent_seed` are in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
}
