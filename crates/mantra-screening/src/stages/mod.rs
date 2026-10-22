//! The evidence stages (issue #50). Every stage of every candidate is a [`StageRecord`]: a typed
//! status, a stable reason, the point it was evaluated at, its warnings, its output where it has
//! one and its failure where it has one. A stage that did not run says so; nothing is dropped.

pub mod feasibility;
pub mod local_geometry;
pub mod objective;
pub mod population_geometry;
pub mod stability;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::failure::{FailureClass, FailureRecord, Stage};
use crate::request::PopulationPoint;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    NotRun,
    Completed,
    Failed,
    Unsupported,
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageRecord<T> {
    pub status: StageStatus,
    /// A stable code where the stage did not complete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_point: Option<PopulationPoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<T>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureRecord>,
}

impl<T> StageRecord<T> {
    pub fn not_run(reason: &str) -> Self {
        Self {
            status: StageStatus::NotRun,
            reason: Some(reason.into()),
            evaluation_point: None,
            warnings: Vec::new(),
            output: None,
            failure: None,
        }
    }

    pub fn completed(output: T) -> Self {
        Self {
            status: StageStatus::Completed,
            reason: None,
            evaluation_point: None,
            warnings: Vec::new(),
            output: Some(output),
            failure: None,
        }
    }

    pub fn at(mut self, point: PopulationPoint) -> Self {
        self.evaluation_point = Some(point);
        self
    }

    pub fn unsupported(
        candidate: &str,
        stage: Stage,
        operator: &str,
        code: &str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status: StageStatus::Unsupported,
            reason: Some(code.into()),
            evaluation_point: None,
            warnings: Vec::new(),
            output: None,
            failure: Some(FailureRecord {
                candidate: candidate.into(),
                stage,
                class: FailureClass::CompileRejection,
                operator_or_objective: operator.into(),
                code: code.into(),
                message: message.into(),
                attempted_fallback: None,
                partial_usable: false,
            }),
        }
    }

    pub fn failed(
        candidate: &str,
        stage: Stage,
        class: FailureClass,
        operator: &str,
        code: &str,
        message: impl Into<String>,
        partial: Option<T>,
    ) -> Self {
        Self {
            status: StageStatus::Failed,
            reason: Some(code.into()),
            evaluation_point: None,
            warnings: Vec::new(),
            failure: Some(FailureRecord {
                candidate: candidate.into(),
                stage,
                class,
                operator_or_objective: operator.into(),
                code: code.into(),
                message: message.into(),
                attempted_fallback: None,
                partial_usable: partial.is_some(),
            }),
            output: partial,
        }
    }

    /// A stage that ran to the end and kept its output, whose evaluation the operator itself
    /// calls indeterminate (numerical failure, incomplete contributions, Monte Carlo uncertainty
    /// overlapping a threshold): the output is kept, the status says it supports no stronger
    /// claim, and `reason` names why.
    pub fn indeterminate(output: T, reason: &str) -> Self {
        Self {
            status: StageStatus::Indeterminate,
            reason: Some(reason.into()),
            evaluation_point: None,
            warnings: Vec::new(),
            output: Some(output),
            failure: None,
        }
    }

    /// `completed`, or `indeterminate` by `reason` where `indeterminate` holds.
    pub fn completed_unless(output: T, indeterminate: bool, reason: &str) -> Self {
        if indeterminate {
            Self::indeterminate(output, reason)
        } else {
            Self::completed(output)
        }
    }

    pub fn is_completed(&self) -> bool {
        self.status == StageStatus::Completed
    }
}
