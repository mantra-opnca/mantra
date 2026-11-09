//! Tuning sweeps (issue #176): the project records of a sweep over declared modeling and analysis
//! choices. The **inventory** freezes, before any trial runs, every tuple of declared values in
//! canonical order with what it resolved to: an effective candidate (an exact revision and an
//! exact analysis, keyed by the analysis's fingerprint), a duplicate of an earlier tuple's
//! candidate, or an infeasibility with its named reason. The **report** (`report.rs` of
//! `mantra-tuning` computes it) records what each candidate's trials gave and what was selected.
//! A sweep's trials are ordinary attempts, each linked to the inventory by its request's project
//! activity; nothing here is a second identity for a run.

use crate::identity::{content_id, Digest, IdKind};
use crate::manifests::Agent;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const TUNING_INVENTORY_SCHEMA: &str = "mantra.tuning-inventory/v1alpha1";

/// The project activity kind a tuning sweep's trials carry.
pub const TUNING_ACTIVITY: &str = "tuning";

/// What an axis's values change, which decides what may be ranked across them.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AxisClass {
    /// The scientific model or the objective it is fitted under: a structural transformation,
    /// the marginal approximation.
    Scientific,
    /// How the same objective is searched: the optimizer, the latent coordinates. Objectives
    /// ranked across these values are values of one function.
    Search,
    /// How accurately the objective is computed or how far it is minimized: tolerances, iteration
    /// budgets, inner searches, solver settings, the numerical mode. A candidate differing on
    /// such an axis is part of an accuracy/cost study; its objective is never ranked against
    /// another value's.
    NumericalAccuracy,
}

impl AxisClass {
    pub fn word(self) -> &'static str {
        match self {
            Self::Scientific => "scientific",
            Self::Search => "search",
            Self::NumericalAccuracy => "numerical_accuracy",
        }
    }
}

/// One axis as frozen: its declared values' ids in their declared order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningAxis {
    pub id: String,
    /// `model`, `fit.<field>` or `runtime.<flag>`.
    pub target: String,
    pub class: AxisClass,
    pub values: Vec<String>,
}

/// Why a tuple is never fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InfeasibleReason {
    /// A declared cross-axis exclusion matches it.
    ConstraintExcluded,
    /// An authoring operation of its model axes refused.
    TransformRefused,
    /// Its transformed package loads but does not compile.
    DoesNotCompile,
    /// The fitter refuses its configuration (an optimizer and a setting it does not read, a
    /// structure the optimizer does not fit).
    RefusedByFitter,
}

impl InfeasibleReason {
    pub fn word(self) -> &'static str {
        match self {
            Self::ConstraintExcluded => "constraint_excluded",
            Self::TransformRefused => "transform_refused",
            Self::DoesNotCompile => "does_not_compile",
            Self::RefusedByFitter => "refused_by_fitter",
        }
    }
}

/// What one tuple resolved to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TupleDisposition {
    /// The first tuple of an effective candidate, by its key.
    Candidate { candidate: String },
    /// A later tuple that resolves to the same revision and analysis fingerprint as an earlier
    /// one: shown, evaluated once, under the earlier one's candidate.
    Duplicate { candidate: String },
    /// Never fitted, with why.
    Infeasible {
        reason: InfeasibleReason,
        detail: String,
    },
}

/// One combination of declared values, in canonical (enumeration) order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningTuple {
    /// Its position in the odometer order, the last axis varying fastest, from zero.
    pub index: u64,
    /// The value id of each axis, in axis order.
    pub values: Vec<String>,
    pub disposition: TupleDisposition,
}

/// A fold's training analysis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoldAnalysis {
    pub fold: u32,
    pub analysis_id: String,
    /// `afp1:<64 hex>`.
    pub fingerprint: String,
}

/// An effective candidate: an exact revision and an exact resolved analysis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningCandidate {
    /// The full-data analysis's fingerprint (`afp1:<64 hex>`): every resolved input moves it
    /// (`docs/project-contract.md` section 6), so it is the candidate's identity.
    pub key: String,
    /// `c1`, `c2`, ... in canonical order: a name for tables, never an identity.
    pub label: String,
    /// Every tuple that resolves to it, the first one first.
    pub tuples: Vec<u64>,
    pub revision_id: String,
    pub model_semantic_hash: String,
    pub analysis_id: String,
    /// The training analysis of each held-out fold, where the protocol declares folds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folds: Vec<FoldAnalysis>,
}

/// One held-out fold's two views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoldViews {
    pub fold: u32,
    /// The base view without the fold's subjects.
    pub training_view: String,
    /// The base view restricted to the fold's subjects.
    pub held_out_view: String,
    pub held_out_subjects: u64,
}

/// The held-out folds every candidate is trained and scored on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutFolds {
    pub folds: u32,
    pub seed: u64,
    /// The keyed draw's stream name.
    pub stream: String,
    /// The base view's events' semantic fingerprint, which keys the draw.
    pub event_fingerprint: String,
    pub views: Vec<FoldViews>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InventoryCounts {
    pub tuples: u64,
    pub candidates: u64,
    pub duplicates: u64,
    pub infeasible: u64,
}

/// What running every candidate would take.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CostEstimate {
    pub candidates: u64,
    /// One full-data fit, and per fold a training fit and a scoring evaluation.
    pub attempts_per_candidate: u64,
    pub attempts: u64,
    /// The revisions trained estimates are transferred to before a fold is scored.
    pub transferred_revisions: u64,
}

/// What every candidate starts from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningBase {
    pub revision_id: String,
    pub view_id: String,
    /// The base analysis's command (`fit`).
    pub command: String,
}

/// `manifests/tuning-inventories/<id>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra tuning inventory")]
pub struct TuningInventory {
    /// Always `mantra.tuning-inventory/v1alpha1`.
    pub schema_version: String,
    /// `tinv:<64 hex>`, the content id of this manifest without this field.
    pub inventory_id: String,
    /// The tuning request as given, an object in the store.
    pub request: Digest,
    /// The canonical SHA-256 of the request without its runtime part: what every execution of
    /// the same sweep shares, whatever its concurrency.
    pub request_hash: String,
    pub base: TuningBase,
    /// The engine every candidate's analysis was resolved under.
    pub engine_version: String,
    pub axes: Vec<TuningAxis>,
    pub tuples: Vec<TuningTuple>,
    pub candidates: Vec<TuningCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<HeldOutFolds>,
    pub counts: InventoryCounts,
    pub estimate: CostEstimate,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl TuningInventory {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::TuningInventory, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.inventory_id = self.computed_id()?;
        Ok(self)
    }

    pub fn candidate(&self, key: &str) -> Option<&TuningCandidate> {
        self.candidates.iter().find(|c| c.key == key)
    }

    /// The candidate of `label` or `key`.
    pub fn candidate_named(&self, name: &str) -> Option<&TuningCandidate> {
        self.candidates
            .iter()
            .find(|c| c.key == name || c.label == name)
    }

    /// The schema, the id, and that the tuples, candidates, folds and counts agree with one
    /// another.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TUNING_INVENTORY_SCHEMA {
            return Err(format!("tuning inventory schema `{}`", self.schema_version));
        }
        IdKind::TuningInventory.validate(&self.inventory_id)?;
        if self.computed_id()? != self.inventory_id {
            return Err(format!(
                "tuning inventory id {} is not its content's id",
                self.inventory_id
            ));
        }
        IdKind::Revision.validate(&self.base.revision_id)?;
        IdKind::View.validate(&self.base.view_id)?;
        let axis_ids: BTreeSet<&str> = self.axes.iter().map(|a| a.id.as_str()).collect();
        if axis_ids.len() != self.axes.len() {
            return Err("an axis is declared twice".into());
        }
        let mut keys = BTreeMap::new();
        for (index, candidate) in self.candidates.iter().enumerate() {
            if !candidate.key.starts_with("afp1:") {
                return Err(format!(
                    "candidate {} is not keyed by an analysis fingerprint",
                    candidate.label
                ));
            }
            if candidate.label != format!("c{}", index + 1) {
                return Err(format!(
                    "candidate {} is labeled out of canonical order",
                    candidate.label
                ));
            }
            if keys.insert(candidate.key.as_str(), candidate).is_some() {
                return Err(format!("candidate {} is listed twice", candidate.key));
            }
            IdKind::Revision.validate(&candidate.revision_id)?;
            IdKind::Analysis.validate(&candidate.analysis_id)?;
            if candidate.tuples.is_empty() {
                return Err(format!("candidate {} has no tuple", candidate.label));
            }
            let expected_folds = self.held_out.as_ref().map_or(0, |h| h.folds) as usize;
            if candidate.folds.len() != expected_folds
                || candidate
                    .folds
                    .iter()
                    .enumerate()
                    .any(|(k, f)| f.fold as usize != k)
            {
                return Err(format!(
                    "candidate {} has {} fold analyses for {expected_folds} folds",
                    candidate.label,
                    candidate.folds.len()
                ));
            }
        }
        let mut counts = InventoryCounts {
            tuples: 0,
            candidates: self.candidates.len() as u64,
            duplicates: 0,
            infeasible: 0,
        };
        let mut seen_first: BTreeSet<&str> = BTreeSet::new();
        for (position, tuple) in self.tuples.iter().enumerate() {
            counts.tuples += 1;
            if tuple.index != position as u64 {
                return Err(format!("tuple {} is out of canonical order", tuple.index));
            }
            if tuple.values.len() != self.axes.len()
                || tuple
                    .values
                    .iter()
                    .zip(&self.axes)
                    .any(|(value, axis)| !axis.values.contains(value))
            {
                return Err(format!(
                    "tuple {} does not name one declared value per axis",
                    tuple.index
                ));
            }
            match &tuple.disposition {
                TupleDisposition::Candidate { candidate } => {
                    let found = keys
                        .get(candidate.as_str())
                        .ok_or_else(|| format!("tuple {} names no candidate", tuple.index))?;
                    if found.tuples.first() != Some(&tuple.index)
                        || !seen_first.insert(candidate.as_str())
                    {
                        return Err(format!(
                            "tuple {} is not its candidate's first tuple",
                            tuple.index
                        ));
                    }
                }
                TupleDisposition::Duplicate { candidate } => {
                    counts.duplicates += 1;
                    let found = keys
                        .get(candidate.as_str())
                        .ok_or_else(|| format!("tuple {} names no candidate", tuple.index))?;
                    if !found.tuples.contains(&tuple.index)
                        || found.tuples.first() == Some(&tuple.index)
                    {
                        return Err(format!(
                            "duplicate tuple {} is not listed by its candidate",
                            tuple.index
                        ));
                    }
                }
                TupleDisposition::Infeasible { detail, .. } => {
                    counts.infeasible += 1;
                    if detail.trim().is_empty() {
                        return Err(format!("infeasible tuple {} has no detail", tuple.index));
                    }
                }
            }
        }
        if seen_first.len() != self.candidates.len() {
            return Err("a candidate has no first tuple".into());
        }
        let listed: usize = self.candidates.iter().map(|c| c.tuples.len()).sum();
        if listed as u64 != counts.candidates + counts.duplicates {
            return Err("the candidates' tuples are not the candidate and duplicate tuples".into());
        }
        if counts != self.counts {
            return Err(format!(
                "the counts {:?} are not the tuples' ({counts:?})",
                self.counts
            ));
        }
        if let Some(held) = &self.held_out {
            if held.folds < 2 || held.views.len() != held.folds as usize {
                return Err(format!(
                    "{} held-out folds with {} fold views",
                    held.folds,
                    held.views.len()
                ));
            }
            for (k, views) in held.views.iter().enumerate() {
                if views.fold as usize != k {
                    return Err(format!("fold {} is out of order", views.fold));
                }
                IdKind::View.validate(&views.training_view)?;
                IdKind::View.validate(&views.held_out_view)?;
            }
        }
        Ok(())
    }
}

pub const TUNING_REPORT_SCHEMA: &str = "mantra.tuning-report/v1alpha1";

/// What a sweep is, by the classes of the axes its candidates differ on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StudyKind {
    /// Candidates differ on scientific or search axes: a selection among models and analyses.
    Selection,
    /// Candidates differ on a numerical-accuracy axis: an accuracy/cost study, whose objective
    /// shifts are never evidence for a model.
    AccuracyCost,
}

/// Where a candidate stands at the end of the sweep. Every status is its own; none is merged
/// into another.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    Selected,
    /// Passed every gate and constraint; the rule chose another.
    EligibleNotSelected,
    /// Scored, and failed a declared gate or constraint (named in its reason).
    Ineligible,
    /// A trial failed, or the candidate could not be scored: no score is invented.
    Failed,
    /// A trial was cancelled before the sweep stopped.
    Cancelled,
    /// Never run: the declared stopping rule stopped the sweep before it.
    NotRunStopped,
    /// Never run: the declared budget was spent before it.
    NotRunBudget,
    /// Launched before the stopping rule fired, at a position past the stop point: cancelled, or
    /// ended before the rule fired. Execution metadata, outside the scientific outcome, never
    /// compared or selected.
    PastStopPoint,
}

impl CandidateStatus {
    pub fn word(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::EligibleNotSelected => "eligible_not_selected",
            Self::Ineligible => "ineligible",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::NotRunStopped => "not_run_stopped",
            Self::NotRunBudget => "not_run_budget",
            Self::PastStopPoint => "past_stop_point",
        }
    }

    /// The word the scientific outcome digest takes: a candidate past the stop point hashes the
    /// same whether it was never launched or launched and cancelled.
    pub fn outcome_word(self) -> &'static str {
        match self {
            Self::NotRunStopped | Self::PastStopPoint => "not_considered_after_stop",
            other => other.word(),
        }
    }
}

/// One trial of a candidate: an attempt, by its role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrialAttempt {
    pub attempt_id: String,
    /// `full`, `train` or `score`.
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<u32>,
    pub state: mantra_jobs::JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// An earlier attempt of the same role this one runs again; both are kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerun_of: Option<String>,
}

/// A metric's value with its name and unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricValue {
    /// The quantity by its own name: `LaplaceContinuous`, `aic(LaplaceContinuous)`,
    /// `held_out(LaplaceContinuous, 3 folds)`, `iterations`.
    pub name: String,
    pub value: f64,
    pub unit: String,
}

/// One declared gate or constraint, evaluated as the value it read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GateCheck {
    pub gate: String,
    pub holds: bool,
    pub value: String,
}

/// What a candidate's trials gave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateOutcome {
    pub key: String,
    pub label: String,
    pub status: CandidateStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Every attempt, failed, cancelled and rerun ones included, in the order they were launched.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<TrialAttempt>,
    /// The full-data fit's objective name, as the result names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    /// By the request's metric name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, MetricValue>,
    /// The declared metrics that could not be computed, each with why (a held-out fold whose
    /// training fit failed, an information criterion of a posterior mode): never a value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unscored: BTreeMap<String, String>,
    /// The estimated coordinates an information criterion counted, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub counted_coordinates: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eligibility: Vec<GateCheck>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutcomeCounts {
    /// The inventory's effective candidates.
    pub candidates: u64,
    /// By status word; sums to `candidates`.
    pub by_status: BTreeMap<String, u64>,
    /// The inventory's duplicate and infeasible tuples, never fitted.
    pub duplicate_tuples: u64,
    pub infeasible_tuples: u64,
    pub attempts: u64,
}

/// Why the sweep stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StopCondition {
    /// Every candidate ran.
    Completed,
    /// The declared stopping rule fired.
    StoppingRule,
    /// The declared budget was spent.
    Budget,
    /// The sweep was cancelled.
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StopRecord {
    pub condition: StopCondition,
    /// The number of candidates, in canonical order, whose evidence the selection read.
    pub considered: u64,
    pub detail: String,
}

/// Why nothing was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IndeterminateReason {
    /// No candidate passed every gate and constraint.
    NoEligibleCandidate,
    /// Fewer than two full-data attempts, or none the project comparison could compare.
    NoComparableAttempt,
    /// An objective-based order over candidates whose objectives may not be ranked together.
    IncompatibleObjectives,
    /// Candidates tied within the declared tolerance under a tie rule that does not resolve ties.
    Tie,
}

/// What was selected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TuningOutcome {
    Selected {
        candidate: String,
        attempt_id: String,
    },
    Indeterminate {
        reason: IndeterminateReason,
    },
}

/// `manifests/tuning-reports/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra tuning report")]
pub struct TuningReport {
    /// Always `mantra.tuning-report/v1alpha1`.
    pub schema_version: String,
    /// `tun:<64 hex>`, the content id of this manifest without this field.
    pub report_id: String,
    pub inventory: String,
    pub request_hash: String,
    pub study: StudyKind,
    /// Post-selection evidence on the data the selection read is exploratory; always `true` in
    /// this version, which declares no independent confirmation.
    pub exploratory: bool,
    /// Every effective candidate of the inventory, in canonical order.
    pub candidates: Vec<CandidateOutcome>,
    pub counts: OutcomeCounts,
    pub stop: StopRecord,
    /// The comparison over every full-data attempt the selection read, where one could be made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<String>,
    /// The decision recorded over that comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
    pub outcome: TuningOutcome,
    /// The rule, in words, and what it found. Never empty.
    pub rationale: String,
    /// The canonical SHA-256 of the request's hash, candidate keys, statuses
    /// (`CandidateStatus::outcome_word`),
    /// metrics, eligibility, the stop condition and position and the selected candidate's key:
    /// never an attempt id, a time, a thread count or the concurrency, so two executions of one
    /// pinned request agree on it exactly when their scientific outcome agrees.
    pub scientific_outcome_digest: String,
    /// An earlier report of the same inventory this one supersedes (a resume); both stay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl TuningReport {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::TuningReport, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.report_id = self.computed_id()?;
        Ok(self)
    }

    pub fn candidate(&self, name: &str) -> Option<&CandidateOutcome> {
        self.candidates
            .iter()
            .find(|c| c.key == name || c.label == name)
    }

    /// The schema, the id, and that the counts are the candidates'.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != TUNING_REPORT_SCHEMA {
            return Err(format!("tuning report schema `{}`", self.schema_version));
        }
        IdKind::TuningReport.validate(&self.report_id)?;
        if self.computed_id()? != self.report_id {
            return Err(format!(
                "tuning report id {} is not its content's id",
                self.report_id
            ));
        }
        IdKind::TuningInventory.validate(&self.inventory)?;
        if let Some(id) = &self.comparison {
            IdKind::Comparison.validate(id)?;
        }
        if let Some(id) = &self.decision {
            IdKind::Decision.validate(id)?;
        }
        if let Some(earlier) = &self.supersedes {
            IdKind::TuningReport.validate(earlier)?;
        }
        if self.rationale.trim().is_empty() {
            return Err("a tuning report carries a rationale".into());
        }
        let mut by_status: BTreeMap<String, u64> = BTreeMap::new();
        let mut attempts = 0u64;
        let mut selected = Vec::new();
        for candidate in &self.candidates {
            *by_status
                .entry(candidate.status.word().to_string())
                .or_default() += 1;
            attempts += candidate.attempts.len() as u64;
            if candidate.status == CandidateStatus::Selected {
                selected.push(candidate);
            }
        }
        if self.counts.candidates != self.candidates.len() as u64
            || self.counts.by_status != by_status
            || self.counts.attempts != attempts
        {
            return Err("the counts are not the candidates'".into());
        }
        match &self.outcome {
            TuningOutcome::Selected {
                candidate,
                attempt_id,
            } => {
                let [chosen] = selected.as_slice() else {
                    return Err(format!(
                        "{} candidates are marked selected for one selection",
                        selected.len()
                    ));
                };
                if &chosen.key != candidate
                    || !chosen
                        .attempts
                        .iter()
                        .any(|a| &a.attempt_id == attempt_id && a.role == "full")
                {
                    return Err(format!(
                        "the selected attempt {attempt_id} is not candidate {candidate}'s full-data attempt"
                    ));
                }
                if self.decision.is_none() {
                    return Err("a selection rests on a recorded decision".into());
                }
            }
            TuningOutcome::Indeterminate { .. } => {
                if !selected.is_empty() {
                    return Err("an indeterminate sweep marks a candidate selected".into());
                }
            }
        }
        Ok(())
    }
}
