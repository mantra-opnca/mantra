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
    /// `robustness.reoptimize_per_world` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reoptimization: Option<ReoptimizationResult>,
    /// `robustness.decision_covariance` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_covariance: Option<DecisionCovariance>,
    /// `pareto` combination only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto: Option<ParetoFront>,
    /// `pareto_optimize` only (issue #350): the traversal behind the archive in `pareto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_search: Option<ParetoSearchResult>,
    /// `enumerate` (issue #361) or a tensor-grid `scan` (issue #372) with `declare_grid` only:
    /// the axes the candidates span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<DecisionGrid>,
    /// The prevalence-weighted virtual population every candidate was evaluated over (issue
    /// #452). Absent for a decision over the request's `population` layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_population: Option<crate::virtual_population::VirtualPopulationReport>,
}

/// The order of a declared grid's candidates: row-major, the last axis fastest, so candidate
/// `index` sits at the mixed-radix digits of `index` over the axes' value counts.
pub const DECISION_GRID_ORDER: &str = "row_major_last_axis_fastest";

/// The grid an `enumerate` request's candidates span (issue #361): one axis per decision slot (a
/// banded decision has a slot per band), each with every value its domain declares. A tensor-grid
/// `scan`'s (issue #372): the discrete decisions' slots, then each continuous slot at its
/// `points_per_axis` nodes over its box, endpoints included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionGrid {
    /// Always [`DECISION_GRID_ORDER`].
    pub order: String,
    pub axes: Vec<DecisionGridAxis>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionGridAxis {
    pub decision: String,
    /// The slot of the decision (its band; 0 for a shared decision).
    pub slot: usize,
    pub kind: crate::request::DecisionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub values: Vec<f64>,
}

impl DecisionGrid {
    /// The value index on each axis of candidate `index`.
    pub fn coordinates(&self, index: usize) -> Vec<usize> {
        let mut rest = index;
        let mut out = vec![0; self.axes.len()];
        for (k, axis) in self.axes.iter().enumerate().rev() {
            out[k] = rest % axis.values.len();
            rest /= axis.values.len();
        }
        out
    }
}

/// The non-dominated set of a `pareto` combination. Costs are the objectives with their declared
/// direction folded in (lower is better for every one).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoFront {
    pub objectives: Vec<ParetoObjective>,
    /// Indices into `candidates` of the feasible, non-dominated candidates, ordered by the first
    /// objective.
    pub front: Vec<usize>,
    /// Every feasible candidate that is dominated, with how many candidates dominate it and one
    /// dominator.
    pub dominated: Vec<DominatedCandidate>,
    pub feasible_candidates: usize,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoObjective {
    pub criterion: String,
    pub direction: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DominatedCandidate {
    pub candidate: usize,
    pub dominated_by: usize,
    pub example_dominator: usize,
}

/// How a `pareto_optimize` archive was reached, counted and checked (issue #350).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoSearchResult {
    pub algorithm: String,
    pub primary_objective: String,
    /// The objectives, in the order of every cost vector here.
    pub objectives: Vec<String>,
    /// The continuous coordinates, in the order of every traversal point.
    pub coordinates: Vec<crate::sensitivity::Coordinate>,
    /// SHA-256 over the model hash, the template scenario, the population layer with its seed and
    /// the numerics: the same digest is the same frozen population.
    pub population_digest: String,
    pub branches: Vec<ParetoBranch>,
    pub origins: Vec<CandidateOrigin>,
    pub counts: ParetoCounts,
    pub normalization: ArchiveNormalization,
    pub duplicates: Vec<ArchiveDuplicate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice: Option<ArchiveChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<FreshDrawReport>,
    /// Every anchor and subproblem of every branch has a converged solve.
    pub every_subproblem_converged: bool,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoBranch {
    /// The discrete decisions this branch holds.
    pub discrete: Assignment,
    pub traversal: mantra_fit::pareto::Traversal,
}

/// Which solve a candidate is the last point of; `subproblem` counts the anchors first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateOrigin {
    pub candidate: usize,
    pub branch: usize,
    pub subproblem: usize,
    pub solve: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoCounts {
    pub subproblems: usize,
    pub subproblems_converged: usize,
    pub attempted: usize,
    pub evaluated: usize,
    pub failed: usize,
    pub feasible: usize,
    pub duplicate: usize,
    pub dominated: usize,
    pub nondominated: usize,
}

/// Each objective's best and worst cost over the distinct feasible candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveNormalization {
    pub ideal: Vec<f64>,
    pub nadir: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveDuplicate {
    pub candidate: usize,
    pub same_as: usize,
}

/// One member chosen from the archive by the declared rule: a choice, never part of the front.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveChoice {
    pub rule: String,
    /// `None` where no member qualifies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<usize>,
    /// The members the rule could choose from.
    pub qualifying: Vec<usize>,
    /// The reference regimen, scored like a candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<CandidateResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FreshDrawReport {
    pub sets: Vec<FreshDrawSet>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FreshDrawSet {
    pub seed: u64,
    pub failed: usize,
    pub infeasible: usize,
    pub dominance_reversals: usize,
    /// Every archive member, in the archive's order.
    pub members: Vec<FreshDrawMember>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FreshDrawMember {
    pub candidate: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub feasible: bool,
    /// The hard constraints it violates on these draws.
    pub violated: Vec<String>,
    pub costs: Vec<f64>,
    /// A member that dominates it on these draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominated_by: Option<usize>,
    /// Absent for a failed or infeasible member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regret: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReoptimizationResult {
    pub worlds: Vec<WorldReoptimization>,
    pub evaluated_worlds: usize,
    pub failed_worlds: usize,
    /// Discrete decisions: how often each assignment was selected.
    pub selection_frequencies: Vec<SelectionFrequency>,
    /// Continuous decisions: the weighted distribution of each selected coordinate.
    pub coordinate_summaries: Vec<CoordinateSummary>,
    /// Regret of the main (aggregate) selection: its cost in a world minus that world's optimum.
    pub regret: RegretSummary,
    /// Fraction of evaluated worlds in which the main selection violates a hard constraint.
    pub main_selection_infeasible_fraction: f64,
    pub note: String,
}

/// The implicit-function (delta) covariance of the selected decision under parameter uncertainty
/// (issue #66), or the reasons it was refused. Valid only for an isolated interior optimum with a
/// positive-definite decision Hessian and a stable active set; never fabricated for a tablet grid,
/// a moving active bound, tied optima or fitted bands, where the empirical distribution of
/// `reoptimize_per_world` is the uncertainty of the optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionCovariance {
    /// `computed` or `refused`.
    pub status: String,
    /// Why it was refused (empty when computed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<DeltaCovariance>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeltaCovariance {
    /// The fitted-point optimum the covariance is taken around (not the aggregated selection).
    pub optimum: Assignment,
    pub cost: f64,
    /// The free decision coordinates, in matrix order (natural units).
    pub coordinates: Vec<crate::sensitivity::Coordinate>,
    /// `J Sigma_theta J^T` in natural decision units.
    pub covariance: Vec<Vec<f64>>,
    pub standard_deviation: Vec<f64>,
    /// `d z* / d theta = -H^-1 d(grad)/d theta`, decision coordinates by parameter coordinates.
    pub jacobian: Vec<Vec<f64>>,
    /// The finite-difference Hessian of the combined cost over the free coordinates, and its
    /// condition number (`lambda_max / lambda_min`).
    pub hessian: Vec<Vec<f64>>,
    pub hessian_condition: f64,
    /// The largest absolute natural gradient component at the optimum.
    pub gradient_max_abs: f64,
    /// The parameter coordinates (each fixed effect in the chart of its own domain) and their
    /// covariance across the supplied draws (divisor = number of draws, weights as declared).
    pub parameter_coordinates: Vec<String>,
    pub parameter_covariance: Vec<Vec<f64>>,
    pub parameter_step: f64,
    pub draws: usize,
    /// Parameters the perturbation and the covariance leave at the fitted point.
    pub held_fixed: Vec<String>,
    /// The draw provider's own statement (provider, chart, covariance approximation, ...).
    pub uncertainty_source: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldReoptimization {
    pub world: String,
    pub weight: f64,
    pub status: String,
    pub selected: Option<Assignment>,
    /// The world's cost at its own selection.
    pub cost: Option<f64>,
    /// The main selection's cost in this world.
    pub main_selection_cost: Option<f64>,
    pub regret: Option<f64>,
    pub main_selection_feasible: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionFrequency {
    pub assignment: Assignment,
    pub count: usize,
    pub fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateSummary {
    pub decision: String,
    pub component: String,
    pub mean: f64,
    pub standard_deviation: f64,
    /// `(probability, value)` at 0.05, 0.25, 0.5, 0.75, 0.95 (type 7).
    pub quantiles: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegretSummary {
    pub mean: Option<f64>,
    pub maximum: Option<f64>,
    pub worst_world: Option<String>,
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
    /// Mixed decisions: the discrete choices this branch fixed (empty without discrete decisions).
    #[serde(default, skip_serializing_if = "Assignment::is_empty")]
    pub branch: Assignment,
    /// `fit_cutpoints`: the cutpoints this branch fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutpoints: Option<Vec<f64>>,
    /// Lexicographic: one entry per priority level, each optimised under the earlier levels'
    /// tolerance caps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<LevelResult>,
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
pub struct LevelResult {
    pub priority: u32,
    pub criterion: String,
    /// The level's objective (direction folded in) at its optimum.
    pub cost: Option<f64>,
    /// The cap the level was optimised under: the earlier levels' cost plus `tie_tolerance`.
    pub caps: Vec<(String, f64)>,
    pub converged: bool,
    pub reason: mantra_fit::rtr_core::RtrCoreReason,
    pub iterations: usize,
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
    /// Epistemic worlds every criterion was evaluated in (1 for `conditional_point_estimate`).
    pub worlds: usize,
    pub aggregation: String,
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
    /// Over a prevalence-weighted virtual population (issue #452): the same denominators in the
    /// VPs' prevalence weights. Absent with no virtual population.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<WeightedDenominators>,
}

/// A criterion's denominators in prevalence weight (issue #452): each realisation (one virtual
/// patient under one subject of the scenario) counts its VP's weight as the VPop report states
/// it, so over one subject they are fractions of the virtual population. A failed or not-ok VP
/// keeps its weight here, as `failed_weight` does in `qsp simulate --vpop`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedDenominators {
    pub requested: f64,
    pub failed: f64,
    pub not_ok: f64,
    pub summarised: f64,
}

/// How many of a criterion's not-ok realisations it names (issue #420); `denominators.not_ok`
/// counts them all.
pub const NOT_OK_REALISATIONS_NAMED: usize = 50;

/// One realisation a criterion counts in `denominators.not_ok` (issue #420), named with what its
/// metric's evaluation said.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotOkRealisation {
    /// The world it was evaluated in, where the criterion is aggregated over several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world: Option<String>,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_draw: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variability_draw: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_draw: Option<usize>,
    /// Over a virtual population (issue #452): the virtual patient, by its cohort candidate index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_patient: Option<usize>,
    /// The metric that has no value: its kind and what it reads (`integral of DV`).
    pub metric: String,
    /// Its status; absent where the evaluation returned no such metric. An `ok` status here is a
    /// value the statistic cannot read (an indicator left unknown, a value that is not finite).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<mantra_engine::derived_metrics::MetricStatus>,
    /// The metric's own error estimate and the tolerance it was held to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination_reason: Option<String>,
    /// Why the statistic cannot read a metric whose status is `ok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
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
    /// The first [`NOT_OK_REALISATIONS_NAMED`] realisations counted in `denominators.not_ok`, in
    /// realisation order (world by world), each with its metric's status and error estimate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_ok_realisations: Vec<NotOkRealisation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_evaluable: Option<String>,
    /// Under an epistemic treatment: the criterion in each world and how they were aggregated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_world: Vec<WorldValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregation: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldValue {
    pub world: String,
    pub weight: f64,
    pub value: Option<f64>,
    /// Why this world has no value (a failed draw stays in the denominator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The world's value entered the aggregate (relevant for a worst-case or CVaR tail).
    pub in_aggregate: bool,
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
    /// `pareto` combination: no single winner, `front` holds the non-dominated candidates.
    ParetoFront,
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
    /// `pareto` combination: the non-dominated candidates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub front: Vec<usize>,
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
