//! The covariate screening report (issue #85).

use std::collections::BTreeMap;

use mantra_authoring::EffectEntry;
use mantra_fit::{ConditionalHessianAudit, MetricSpectrum};
use mantra_information::score_calibration::WeightedReference;
use mantra_information::score_test::{FlaggedInformation, ScoreTestResult};
use mantra_information::BlockEvaluationReport;
use mantra_model::held::HeldParameterRequest;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::attribution::Attribution;
use super::candidates::{Refusal, ResolvedForm};
use super::request::CovariateScreeningRequest;

pub const COVARIATE_SCREENING_REPORT_SCHEMA: &str = "mantra.covariate-screening-report/v1alpha1";

/// The fitted null every candidate is scored at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NullRecord {
    /// The objective the null fit reports.
    pub fit_objective: f64,
    pub fit_converged: bool,
    pub optimizer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    /// The null's free chart coordinates: every candidate's nuisance coordinates.
    pub coordinates: Vec<String>,
    /// `s^T H^-1 s` of the null's own score against its observed Hessian: how far the null point
    /// is from stationarity, in the information's units (zero at an exact fit). Absent where the
    /// Hessian does not factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stationarity: Option<f64>,
    /// The observed Hessian of the objective at the null, before any ridge (issue #106): the
    /// nuisance block of every candidate's information under the default form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_spectrum: Option<MetricSpectrum>,
    /// The null fit's own audit, repeated (issue #271).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<ConditionalHessianAudit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<BlockEvaluationReport>,
    /// The flagged virtual subjects the information kept (issue #366); absent where it kept none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flagged_information: Option<FlaggedInformation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<String>,
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
}

/// What became of a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CandidateOutcome {
    /// Refused before evaluation, by name.
    Refused,
    /// Its evaluation failed (named subjects, or an error): no statistic, never a survivor sum.
    EvaluationFailed,
    /// It has a score test.
    Evaluated,
}

/// A candidate's gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateDecision {
    Passed,
    NotPassed,
    /// Refused, failed or unqualified: the gate reads nothing it cannot stand behind.
    NotDecided,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateGate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjusted_p_value: Option<f64>,
    pub decision: GateDecision,
}

/// What a confirmation fit became.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmOutcome {
    Converged,
    NotConverged,
    /// The fit failed with an error.
    Failed,
    /// It converged to an objective above the null's: the candidate nests the null, so this is
    /// an optimizer outcome, kept and named, never clipped to zero.
    AboveNull,
}

/// A confirmation fit of one candidate from the null (post-selection, exploratory).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfirmRecord {
    /// Always `post_selection_exploratory`: the candidate was fitted because the screen chose it.
    pub selection: String,
    pub outcome: ConfirmOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// `2 (NLL_null - NLL_candidate)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub two_delta_nll: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub estimates: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<ConditionalHessianAudit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One candidate of the screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateReport {
    pub id: String,
    pub individual_parameter: String,
    pub covariate: String,
    pub entry: EffectEntry,
    pub form: ResolvedForm,
    /// The coefficients the candidate adds, at zero in its package.
    pub coefficients: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_model_hash: Option<String>,
    pub outcome: CandidateOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<ScoreTestResult>,
    /// The weighted chi-square reference of the information statistic (issue #195), when the
    /// gate's reference is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_reference: Option<WeightedReference>,
    /// The efficient information's spectrum before any ridge (issue #106's rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efficient_information_spectrum: Option<MetricSpectrum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<BlockEvaluationReport>,
    /// The flagged virtual subjects the information kept (issue #366); absent where it kept none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flagged_information: Option<FlaggedInformation>,
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
    pub gate: CandidateGate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm: Option<ConfirmRecord>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfirmCounts {
    pub attempted: usize,
    pub converged: usize,
    pub not_converged: usize,
    pub failed: usize,
    pub above_null: usize,
}

/// The screen's denominators: `refused + evaluation_failed + evaluated = declared`,
/// `qualified + unqualified = evaluated`, `passed + not_passed + not_decided = declared`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub declared: usize,
    pub refused: usize,
    pub evaluation_failed: usize,
    pub evaluated: usize,
    pub qualified: usize,
    pub unqualified: usize,
    pub passed: usize,
    pub not_passed: usize,
    pub not_decided: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm: Option<ConfirmCounts>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateScreeningReport {
    pub schema_version: String,
    /// The objective every score is a score of.
    pub objective: String,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: CovariateScreeningRequest,
    pub null: NullRecord,
    pub reference_distribution: String,
    /// Every declared candidate: the family the multiplicity adjustment is over.
    pub family_size: usize,
    pub candidates: Vec<CandidateReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribution: Vec<Attribution>,
    pub counts: Counts,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<String>,
}
