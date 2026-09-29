//! The `mantra.decision-report/v1alpha1` report contract (issue #66): every attempted candidate
//! with its fingerprint, every criterion value with its margin and feasibility, structured
//! failures, the selection (or an explicit infeasibility), and full provenance.

use crate::request::{DecisionRequest, Relation, Role};
use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DECISION_REPORT_SCHEMA: &str = "mantra.decision-report/v1alpha1";

/// Decision id -> chosen values: one value for a shared decision, one per band for a banded one.
pub type Assignment = BTreeMap<String, Vec<f64>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionReport {
    pub schema_version: String,
    pub model_id: SemanticId,
    /// Unchanged by any decision request: a decision is never a model edit.
    pub model_hash: String,
    /// `mantra_data::scenario_fingerprint` of the *template* scenario, before any decision binds
    /// into it. Each candidate carries its own.
    pub template_fingerprint: String,
    pub request_hash: String,
    pub request: DecisionRequest,
    pub provenance: DecisionProvenance,
    pub candidates: Vec<CandidateResult>,
    pub selection: Selection,
    /// `enumerate` with `separable`: per-band value tables.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_tables: Vec<GroupTable>,
    /// `ordered_band_dp` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_dp: Option<BandDpResult>,
    /// `optimize` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization: Option<OptimizationResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptimizationResult {
    /// The named trust-region metric (never "the FIM").
    pub metric: String,
    pub metric_description: String,
    pub hessian_model: String,
    pub coordinates: Vec<crate::sensitivity::Coordinate>,
    pub starts: Vec<StartResult>,
    /// Index into `starts` of the start whose final point was selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scan_check: Option<ScanCheck>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartResult {
    pub index: usize,
    pub start: Assignment,
    pub final_point: Assignment,
    /// Index into `candidates` of the final point, re-evaluated by the ordinary value-only
    /// candidate evaluator (an independent check of the optimizer's own arithmetic).
    pub candidate: usize,
    /// The optimizer's cost at the final point and the value-only evaluator's.
    pub cost: Option<f64>,
    pub recheck_cost: Option<f64>,
    pub converged: bool,
    pub reason: mantra_fit::rtr_core::RtrCoreReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub gradient_norm: f64,
    pub evaluations: usize,
    pub hessian_model_used: String,
    /// Bounds of the declared domain the final point sits on, with the natural-gradient KKT sign.
    pub active_bounds: Vec<ActiveDecisionBound>,
    /// Hard constraints within 1e-6 (relative) of their bound at the final point.
    pub active_constraints: Vec<String>,
    /// The run stopped because trial steps left the feasible set.
    pub constraint_limited: bool,
    pub iterations: Vec<mantra_fit::rtr_core::RtrCoreIteration>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ActiveDecisionBound {
    pub decision: String,
    pub component: String,
    pub bound: String,
    pub value: f64,
    pub gradient: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScanCheck {
    pub points: usize,
    pub best_scan_point: Assignment,
    pub best_scan_cost: Option<f64>,
    pub optimum_cost: Option<f64>,
    /// The optimum is no worse than the best scan point (within 1e-9 relative).
    pub optimum_at_least_as_good: bool,
    /// Scan points that were feasible and evaluable.
    pub feasible_points: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionProvenance {
    pub strategy: String,
    pub parameter_treatment: String,
    pub combination: String,
    /// The #64 population layer every criterion read.
    pub population: String,
    pub candidates_attempted: usize,
    pub candidates_failed: usize,
    pub threads: usize,
    /// Plain statement of what this run is and is not.
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    /// Every criterion could be evaluated.
    Evaluated,
    /// The candidate could not be materialized or run, or some criterion was not evaluable
    /// (`failure` says which). It stays in the report and in the attempted count.
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateResult {
    pub index: usize,
    pub assignment: Assignment,
    /// `scenario_fingerprint` of the materialized candidate scenario.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    pub status: CandidateStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub bindings: Vec<BindingSummary>,
    pub criteria: Vec<CriterionResult>,
    /// Every hard constraint holds (and every criterion was evaluable).
    pub feasible: bool,
    /// Combined objective cost (lower is better): `constrained_objective`/`weighted`, including
    /// soft penalties. Absent when not evaluable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Lexicographic combination: the cost of each objective in priority order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cost_vector: Vec<f64>,
    /// Sum over hard constraints of `violation / max(|bound|, 1e-12)`; 0 when feasible. Ranks
    /// infeasible candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_violation: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindingSummary {
    pub decision: String,
    pub records_rewritten: usize,
    pub subjects: usize,
    /// Original source rows of the rewritten records (lineage); capped, see `truncated`.
    pub source_rows: Vec<usize>,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    /// Every planned realisation in the criterion's scope.
    pub requested: usize,
    /// Realisations that produced a typed result.
    pub evaluated: usize,
    /// Realisations whose evaluation errored.
    pub failed: usize,
    /// Evaluated realisations whose metric status was not `ok` (no value).
    pub not_ok: usize,
    /// Realisations that entered the statistic (`requested` for an attainment fraction).
    pub summarised: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriterionResult {
    pub id: String,
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
    /// Signed distance to the bound; positive when satisfied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// Constraints only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub satisfied: Option<bool>,
    /// Soft constraints: the penalty added to the objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penalty: Option<f64>,
    pub denominators: Denominators,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_evaluable: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SelectionStatus {
    Selected,
    /// No candidate satisfies every hard constraint. Nothing is silently relaxed: the
    /// least-infeasible candidates and every constraint's violation are reported.
    Infeasible,
    /// No candidate could be evaluated.
    NoEvaluableCandidate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    pub status: SelectionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<usize>,
    /// Other feasible candidates with exactly the selected cost (the first in enumeration order
    /// is selected).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ties: Vec<usize>,
    /// Infeasible only: candidates ordered by increasing `relative_violation`, at most 5.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub least_infeasible: Vec<usize>,
    /// Constraints of the selected candidate whose margin is within 1e-6 (relative) of zero.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_constraints: Vec<String>,
    /// The constraint with the smallest relative margin at the selected candidate, whether or not
    /// it is active in the sense above (a discrete grid rarely lands exactly on a bound).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tightest_constraint: Option<String>,
    pub rule: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupTable {
    pub decision: String,
    pub band: usize,
    pub subjects: usize,
    pub values: Vec<f64>,
    /// The objective's reduction over the band's realisations for each value; `None` when some
    /// realisation of the band was not evaluable at that value.
    pub loss: Vec<Option<f64>>,
    pub selected_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BandDpResult {
    pub decision: String,
    pub bands: usize,
    pub cutpoints: Vec<f64>,
    pub values: Vec<f64>,
    pub band_sizes: Vec<usize>,
    /// The additive objective the DP minimised: the sum over all realisations of the per-
    /// realisation loss (squared error, or absolute error), then reduced as the criterion says.
    pub reduced_loss: f64,
    pub additive_total: f64,
    /// Index into `candidates` of the assembled candidate, fully re-evaluated by the ordinary
    /// candidate evaluator (an independent check of the DP's own arithmetic).
    pub assembled_candidate: usize,
    pub cutpoint_candidates: usize,
    pub note: String,
}

/// Convenience for reports that name subjects.
pub type SubjectList = Vec<SubjectId>;
