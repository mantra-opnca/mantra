//! What a report says of the quantities it does not hold (issue #512): a section the model does
//! not define, and a subject whose evaluation failed. The two are kept apart, because one is a
//! property of the model and the other is a numerical failure that stays in the denominator.

use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::EvaluationStage;

/// A part of the diagnostics report that a model may not define.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticsSection {
    /// `eta_shrinkage`: the subject-level random effects' spread against the prior.
    EtaShrinkage,
    /// `epsilon_shrinkage`: the spread of the individually weighted residuals.
    EpsilonShrinkage,
    /// `subjects[].individual_parameters`.
    IndividualParameters,
    /// `subjects[].information_distance`.
    InformationDistance,
    /// `residuals[].geometric_leverage` and `subjects[].mean_leverage`.
    GeometricLeverage,
    /// `residuals[]`: PRED, IPRED and every residual taken from them.
    Residuals,
    /// `residuals[].npde`.
    Npde,
}

impl DiagnosticsSection {
    /// The section's name as the report writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::EtaShrinkage => "eta_shrinkage",
            Self::EpsilonShrinkage => "epsilon_shrinkage",
            Self::IndividualParameters => "individual_parameters",
            Self::InformationDistance => "information_distance",
            Self::GeometricLeverage => "geometric_leverage",
            Self::Residuals => "residuals",
            Self::Npde => "npde",
        }
    }
}

/// A section the model does not define, or that has nothing to compute it from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnavailableSection {
    pub section: DiagnosticsSection,
    /// The endpoint it is unavailable for. Absent where it is unavailable for the whole model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    pub reason: String,
    /// A command that reports this quantity, or what stands in its place for such a model, with
    /// `MODEL` and `EVENTS` for the two files. Absent where there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supported_command: Option<String>,
}

impl UnavailableSection {
    pub(super) fn new(section: DiagnosticsSection, reason: impl Into<String>) -> Self {
        Self {
            section,
            endpoint: None,
            reason: reason.into(),
            supported_command: None,
        }
    }
}

/// The subjects no section of the report covers, because their evaluation failed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluationFailures {
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub subjects: Vec<SubjectEvaluationFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEvaluationFailure {
    pub subject: SubjectId,
    /// The group whose joint evaluation failed, for a plan with a group-level random effect: every
    /// member of it is lost together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Where the evaluation failed, where the evaluation says. Absent where the subject was
    /// evaluated and this report's own computation failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<EvaluationStage>,
    pub reason: String,
}

impl EvaluationFailures {
    /// The record of `subjects` out of `total_subjects`, in subject order, or `None` where there
    /// are none.
    pub(super) fn of(
        total_subjects: usize,
        mut subjects: Vec<SubjectEvaluationFailure>,
    ) -> Option<Self> {
        if subjects.is_empty() {
            return None;
        }
        subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
        Some(Self {
            total_subjects,
            evaluated_subjects: total_subjects - subjects.len(),
            failed_subjects: subjects.len(),
            subjects,
        })
    }
}
