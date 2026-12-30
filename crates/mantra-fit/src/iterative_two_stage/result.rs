//! What an iterative two-stage stage reports (issue #307). Two traces, never one sequence: the
//! `LaplaceContinuous` value of every iterate, as that evaluator's, and the surrogate's own value
//! before and after each conditional maximization.

use mantra_model::mu_reference::MuReferenceAnalysis;
use mantra_model::ScientificModel;
use mantra_types::SubjectId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::IterativeTwoStagePolicy;
use crate::expectation_maximization::{PopulationMove, SubjectUpdateFailure};

/// Why the stage stopped. Only `fixed_point` and `laplace_resolved` are convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IterativeTwoStageStop {
    /// The largest chart-unit change of an iterate was below `fixed_point_tolerance`.
    FixedPoint,
    /// The Laplace value changed by no more than its resolution on two consecutive iterates.
    LaplaceResolved,
    /// The Laplace value rose by more than its resolution: the last accepted iterate is kept.
    LaplaceIncrease,
    /// The iteration budget ran out.
    Budget,
    /// A subject had no Gaussian under the `refuse_iteration` policy (or under `carry_previous`
    /// with nothing to carry).
    FailedSubjectUpdate,
    /// The Laplace evaluation of a candidate failed.
    FailedEvaluation,
    /// The M-step's Omega was at or below the fit's covariance pivot floor.
    CovariancePivotFloor,
    /// The M-step could not be formed (a moment matrix with no factor, a population value off
    /// its chart).
    MStepFailed,
}

impl IterativeTwoStageStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::FixedPoint => "fixed_point",
            Self::LaplaceResolved => "laplace_resolved",
            Self::LaplaceIncrease => "laplace_increase",
            Self::Budget => "budget",
            Self::FailedSubjectUpdate => "failed_subject_update",
            Self::FailedEvaluation => "failed_evaluation",
            Self::CovariancePivotFloor => "covariance_pivot_floor",
            Self::MStepFailed => "m_step_failed",
        }
    }

    pub fn converged(self) -> bool {
        matches!(self, Self::FixedPoint | Self::LaplaceResolved)
    }
}

/// One iteration: the E-step at the iterate, the M-step's candidate and whether it was taken.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterativeTwoStageIteration {
    pub iteration: usize,
    /// `LaplaceContinuous` at the iterate (its E-step evaluation).
    pub laplace_objective: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<SubjectUpdateFailure>,
    /// Subjects whose last good Gaussian stood in, with the iteration it is from.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub carried_subjects: Vec<(SubjectId, usize)>,
    /// The closed form's moves of the mu-referenced population parameters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub population_moves: Vec<PopulationMove>,
    /// The surrogate at the start and the end of its conditional maximization (absent when no
    /// coordinate is left to it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_before: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_after: Option<f64>,
    pub surrogate_iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_stop: Option<String>,
    /// The largest change from the iterate to the candidate, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_change: Option<f64>,
    /// `LaplaceContinuous` at the candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_laplace_objective: Option<f64>,
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// The modes the stage ends with, in the whitened basis of its reported Omega.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterativeTwoStageLatentSeed {
    /// The effects, in the order of every vector below.
    pub effects: Vec<String>,
    /// The lower factor `L` of the reported Omega; `eta = L z`.
    pub covariance_factor: Vec<Vec<f64>>,
    pub subjects: Vec<(SubjectId, Vec<f64>)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterativeTwoStageFitResult {
    pub objective_name: String,
    /// The evaluator whose value the trace and `objective` report.
    pub evaluator: String,
    pub surrogate: String,
    pub optimizer: String,
    pub metric: String,
    pub rules: IterativeTwoStagePolicy,
    /// The fitted model: the last iterate the E-step evaluated.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// `LaplaceContinuous` at the reported point.
    pub objective: f64,
    pub converged: bool,
    pub stop: IterativeTwoStageStop,
    /// The reported point is a complete finite Laplace evaluation, every subject included.
    pub finite_accepted_point: bool,
    pub total_subjects: usize,
    /// The subjects with no Gaussian at the reported point.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    pub iterations: Vec<IterativeTwoStageIteration>,
    /// Which population parameters the closed form moved and why the others were not.
    pub mu_reference: MuReferenceAnalysis,
    /// The mu-referenced covariate coefficients the closed form's regression moved.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regressed_coefficients: Vec<String>,
    /// The covariate coefficients of mu-referenced parameters left to the surrogate, with why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unregressed_coefficients: Vec<(String, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<crate::BlockEvaluationReport>,
    pub boundary_diagnostics: Vec<String>,
    pub laplace_evaluations: usize,
    pub surrogate_evaluations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed: Option<IterativeTwoStageLatentSeed>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// The declared population prior the stage maximized the posterior under (issue #202): its
    /// M-step is the conjugate MAP update, its acceptance compares LaplaceContinuous plus the
    /// prior, and `objective` is that sum. Omitted for every stage without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// The declared objective decomposed at the start, at every iterate the stage adopted and at
    /// its last (issue #225). Absent on a result written before it existed.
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
