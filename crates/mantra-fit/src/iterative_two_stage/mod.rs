//! The iterative two-stage recovery stage (issue #307, `docs/iterative-two-stage.md`): an EM
//! iteration whose E-step is the production `LaplaceContinuous` evaluation read as a Gaussian at
//! each subject's conditional mode, and whose M-step is the shared one
//! (`crate::expectation_maximization`). Its result is a stage result, an initializer for a
//! following `LaplaceContinuous` stage; it carries no uncertainty and is never a final estimate.

mod fit;
mod result;

pub use fit::fit_iterative_two_stage;
pub use result::{
    IterativeTwoStageFitResult, IterativeTwoStageIteration, IterativeTwoStageLatentSeed,
    IterativeTwoStageStop,
};

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The stage's name, as a result and a stage header report it.
pub const ITERATIVE_TWO_STAGE_OBJECTIVE: &str = "IterativeTwoStageGaussian";

/// What the M-step does for a subject with no Gaussian at an iterate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailedSubjectPolicy {
    /// The iteration is refused and the stage stops at its last accepted iterate.
    #[default]
    RefuseIteration,
    /// The subject's last good Gaussian stands in for it, its age traced; a subject that never had
    /// one refuses the iteration.
    CarryPrevious,
}

impl FailedSubjectPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::RefuseIteration => "refuse_iteration",
            Self::CarryPrevious => "carry_previous",
        }
    }
}

/// Which conditional curvature the E-step's covariance is the inverse of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalCurvature {
    /// The exact observed conditional Hessian, whose factor the Laplace term reads.
    #[default]
    Observed,
}

/// The declared rules of the stage. The iteration budget is `FitConfig::max_iterations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IterativeTwoStagePolicy {
    /// Trust-region iterations of the surrogate's conditional maximization per M-step.
    pub conditional_maximization_steps: usize,
    /// The fixed-point stop: the largest change of a coordinate in chart units.
    pub fixed_point_tolerance: f64,
    #[serde(default)]
    pub failed_subject: FailedSubjectPolicy,
    #[serde(default)]
    pub conditional_curvature: ConditionalCurvature,
}

impl Default for IterativeTwoStagePolicy {
    fn default() -> Self {
        Self {
            conditional_maximization_steps: 3,
            fixed_point_tolerance: 1e-4,
            failed_subject: FailedSubjectPolicy::RefuseIteration,
            conditional_curvature: ConditionalCurvature::Observed,
        }
    }
}

impl IterativeTwoStagePolicy {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.conditional_maximization_steps == 0 {
            return Err(MantraError::Validation(
                "iterative_two_stage.conditional_maximization_steps must be at least one".into(),
            ));
        }
        if !(self.fixed_point_tolerance.is_finite() && self.fixed_point_tolerance > 0.0) {
            return Err(MantraError::Validation(format!(
                "iterative_two_stage.fixed_point_tolerance must be a positive finite number, got {}",
                self.fixed_point_tolerance
            )));
        }
        Ok(())
    }
}
