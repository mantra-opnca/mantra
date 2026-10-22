//! The stable failure taxonomy of a screening (issue #50): every failure names the candidate,
//! the stage, the objective or operator it was evaluating, a stable code, the fallback that was
//! attempted and whether any partial quantity remains scientifically usable. A failure is a
//! candidate outcome kept in the denominators, never a reason to drop the candidate.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The classes the issue requires at least.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    DataGeneration,
    CompileRejection,
    Initialization,
    ConditionalModeOrObjectiveEvaluation,
    OptimizationNonconvergence,
    BoundaryIdentifiability,
    UncertaintyEstimation,
    PredictiveSimulation,
    PolicyEligibility,
}

impl FailureClass {
    pub const ALL: [FailureClass; 9] = [
        FailureClass::DataGeneration,
        FailureClass::CompileRejection,
        FailureClass::Initialization,
        FailureClass::ConditionalModeOrObjectiveEvaluation,
        FailureClass::OptimizationNonconvergence,
        FailureClass::BoundaryIdentifiability,
        FailureClass::UncertaintyEstimation,
        FailureClass::PredictiveSimulation,
        FailureClass::PolicyEligibility,
    ];

    /// The class of an error a fit returned instead of a result: a numerical or solver failure
    /// is of a conditional-mode search or an objective evaluation; a refusal of the request or
    /// the start (validation, an unsupported treatment) is of the initialization; anything else
    /// of the optimization. A fit that returns a result without converging is not an error and
    /// is gated by the policy, not classed here.
    pub fn of_fit_error(error: &mantra_types::MantraError) -> Self {
        use mantra_types::MantraError;
        match error {
            MantraError::Numerical(_) | MantraError::OdeSolverFailure { .. } => {
                Self::ConditionalModeOrObjectiveEvaluation
            }
            MantraError::Validation(_) | MantraError::Unsupported(_) => Self::Initialization,
            _ => Self::OptimizationNonconvergence,
        }
    }

    pub fn word(&self) -> &'static str {
        match self {
            Self::DataGeneration => "data_generation",
            Self::CompileRejection => "compile_rejection",
            Self::Initialization => "initialization",
            Self::ConditionalModeOrObjectiveEvaluation => {
                "conditional_mode_or_objective_evaluation"
            }
            Self::OptimizationNonconvergence => "optimization_nonconvergence",
            Self::BoundaryIdentifiability => "boundary_identifiability",
            Self::UncertaintyEstimation => "uncertainty_estimation",
            Self::PredictiveSimulation => "predictive_simulation",
            Self::PolicyEligibility => "policy_eligibility",
        }
    }
}

/// The six evidence stages of the issue's contract, numbered as it numbers them.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Feasibility,
    LocalGeometry,
    PopulationGeometry,
    Objective,
    Stability,
    Policy,
}

impl Stage {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Feasibility => "feasibility",
            Self::LocalGeometry => "local_geometry",
            Self::PopulationGeometry => "population_geometry",
            Self::Objective => "objective",
            Self::Stability => "stability",
            Self::Policy => "policy",
        }
    }
}

/// One failure, as the report keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailureRecord {
    pub candidate: String,
    pub stage: Stage,
    pub class: FailureClass,
    /// The objective or information operator being evaluated, by its own name.
    pub operator_or_objective: String,
    /// A stable identifier (`not_converged`, `metric_not_qualified`, ...), never prose.
    pub code: String,
    /// The error's own message.
    pub message: String,
    /// What was tried instead, where anything was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempted_fallback: Option<String>,
    /// Whether a partial quantity of this stage is still scientifically usable.
    pub partial_usable: bool,
}
