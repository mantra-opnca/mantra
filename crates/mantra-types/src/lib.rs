//! Engine-independent identifiers, statuses, and provenance.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct SubjectId(pub String);

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct SemanticId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    pub symbol: String,
}

impl Unit {
    pub fn new(symbol: impl Into<String>) -> Result<Self> {
        let symbol = symbol.into();
        if symbol.trim().is_empty() {
            return Err(MantraError::Validation(
                "unit symbol cannot be empty".into(),
            ));
        }
        Ok(Self { symbol })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Warning,
    Failed,
    Unsupported,
    NotIdentifiable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    pub code: String,
    pub status: Status,
    pub message: String,
    #[serde(default)]
    pub context: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub engine: String,
    pub engine_version: String,
    pub model_hash: String,
    pub objective: Option<String>,
    pub information_kind: Option<String>,
    pub coordinate_chart: String,
    pub deterministic: bool,
}

/// Distinguishes the family of ODE-solver-level failure behind a [`MantraError::OdeSolverFailure`]
/// (issue #137 phase 3), sourced from the underlying diffsol error's own type rather than by
/// substring-matching a stringified message. `SingularStageMatrix` and `MinimumStepSizeReached`
/// are the two the issue calls out explicitly (diffsol's `LinearSolverError::LuSolveFailed`/
/// `LuNotInitialized`/`KluFailedToAnalyze`/`KluFailedToFactorize` and
/// `OdeSolverError::StepSizeTooSmall` respectively); `StepBudgetExceeded` is MANTRA's own
/// deterministic step-count safety valve (`GENERIC_ODE_STEP_BUDGET`, not a diffsol error at all);
/// `NonlinearSolverDiverged` covers diffsol's own Newton/error-test failure-count exhaustion;
/// `Other` is any further diffsol failure that doesn't fit the above but is still known to
/// originate from the ODE solver layer specifically, distinct from every other kind of numerical
/// failure `MantraError::Numerical` still covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverFailureKind {
    SingularStageMatrix,
    MinimumStepSizeReached,
    StepBudgetExceeded,
    NonlinearSolverDiverged,
    Other,
}

#[derive(Debug, Error)]
pub enum MantraError {
    #[error("validation error: {0}")]
    Validation(String),
    #[error("unsupported feature: {0}")]
    Unsupported(String),
    #[error("numerical failure: {0}")]
    Numerical(String),
    #[error("ode solver failure ({kind:?}): {message}")]
    OdeSolverFailure {
        kind: OdeSolverFailureKind,
        message: String,
    },
    #[error("serialization failure: {0}")]
    Serialization(String),
    #[error("I/O failure: {0}")]
    Io(String),
}

pub type Result<T> = std::result::Result<T, MantraError>;
