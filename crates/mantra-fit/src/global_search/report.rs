//! What a population search reports (issue #306). A search never certifies stationarity: its
//! stop is one of the named tests below, and none of them reads a gradient.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::candidate::{Candidate, Origin};

/// The schema of the archive's stream header.
pub const GLOBAL_SEARCH_STREAM_SCHEMA: &str = "mantra.global-search-stream/v1alpha1";
/// The schema of one archive row.
pub const GLOBAL_SEARCH_CANDIDATE_SCHEMA: &str = "mantra.global-search-candidate/v1alpha1";

/// Why a run of a search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchStop {
    /// The evaluation budget is spent (never renewed).
    BudgetExhausted,
    /// The last allowed restart ended on its own stop test.
    RestartBudgetExhausted,
    /// The search's step fell below the declared tolerance, in chart units.
    SigmaCollapsed,
    /// The generations' best values stayed within the declared resolution over the window.
    ObjectiveFlat,
    /// Too many generations in a row had too few finite candidates for an update.
    InsufficientFiniteCandidates,
    /// No candidate of the whole search had a value.
    EvaluationFailure,
}

impl SearchStop {
    pub fn label(self) -> &'static str {
        match self {
            Self::BudgetExhausted => "budget_exhausted",
            Self::RestartBudgetExhausted => "restart_budget_exhausted",
            Self::SigmaCollapsed => "sigma_collapsed",
            Self::ObjectiveFlat => "objective_flat",
            Self::InsufficientFiniteCandidates => "insufficient_finite_candidates",
            Self::EvaluationFailure => "evaluation_failure",
        }
    }

    /// The declared stop tests a search ends on as a fit (the owner's rule, issue #306). Neither
    /// is a stationarity test.
    pub fn is_declared_stop_test(self) -> bool {
        matches!(self, Self::SigmaCollapsed | Self::ObjectiveFlat)
    }
}

/// One generation's accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerationRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot: Option<usize>,
    pub restart: usize,
    pub generation: usize,
    /// Candidates the generation proposed.
    pub requested: usize,
    /// Candidates whose objective was evaluated (charged to the budget).
    pub evaluated: usize,
    pub finite: usize,
    /// Failed candidates by reason.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failed: BTreeMap<String, usize>,
    /// Candidates the box policy moved (reflected) or redrew (each redraw counted).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reflected: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub redraws: usize,
    /// Why the update after this generation was refused, if it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_ever: Option<f64>,
    /// The step the `sigma_collapsed` test reads after the update, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    /// The mean pairwise distance of the generation's finite candidates, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diversity: Option<f64>,
    /// Each operator's count in this generation (immigrants, reinsertions by trigger, seeds,
    /// centroids, diversity samples, culled parents, duplicates, ...), and the applied mutation
    /// rate where it changed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub operators: BTreeMap<String, f64>,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// One searched coordinate as the search resolved it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedCoordinate {
    pub label: String,
    pub low: f64,
    pub high: f64,
    /// The length of one chart unit.
    pub unit: f64,
    /// The package's value.
    pub start: f64,
}

/// A candidate as the report names it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedCandidate {
    pub id: u64,
    pub origin: Origin,
    pub value: f64,
    pub point: Vec<f64>,
}

impl NamedCandidate {
    pub(crate) fn of(candidate: &Candidate) -> Option<Self> {
        Some(Self {
            id: candidate.id,
            origin: candidate.origin.clone(),
            value: candidate.value()?,
            point: candidate.point.clone(),
        })
    }
}

/// A basin of the inventory: candidates near the best within a single-linkage radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Basin {
    /// The basin's best member.
    pub representative: NamedCandidate,
    pub size: usize,
    /// The largest distance of a member from the representative, in chart units.
    pub radius: f64,
    pub worst_value: f64,
}

/// The distribution a stochastic search ended with: not information, not a Hessian, not an
/// identifiability result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSpread {
    pub label: String,
    /// In chart units, in the searched coordinates' order.
    pub covariance: Vec<Vec<f64>>,
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<Vec<f64>>,
}

/// Totals over the whole search.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchTotals {
    pub requested: usize,
    pub evaluated: usize,
    pub finite: usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failed: BTreeMap<String, usize>,
    pub refused_generations: usize,
    pub subject_evaluations: u64,
    pub mode_iterations: u64,
    /// Candidates by origin kind, and those of them with a value.
    pub by_origin: BTreeMap<String, usize>,
    pub finite_by_origin: BTreeMap<String, usize>,
}

/// What produced what.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OriginAttribution {
    pub best_ever: Origin,
    /// One per basin, in the inventory's order.
    pub representatives: Vec<Origin>,
    /// One per polished fit, in the order polished.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polished: Vec<Origin>,
}

/// The archive's location in a run bundle and its hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveRecord {
    pub filename: String,
    pub candidate_schema: String,
    pub rows: usize,
    pub sha256: String,
}

/// The archive's first line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamHeader {
    pub schema_version: String,
    /// The canonical (JCS) SHA-256 of the request.
    pub request_sha256: String,
    pub algorithm: String,
    pub objective: String,
    pub labels: Vec<String>,
}

/// The NDJSON line carrying the header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamHeaderLine {
    pub stream_header: StreamHeader,
}

/// One polished fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolishedFit {
    /// The basin's index in the inventory.
    pub basin: usize,
    pub representative: NamedCandidate,
    /// The polished point in the searched coordinates (chart coordinates), where it could be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<Vec<f64>>,
    /// The polish fit's result, or why it failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Box<crate::FitResult>>,
    /// The polish fit's result on an occasion- or group-level plan (issue #314), tagged by its
    /// structure as `mantra fit` writes it; `result` is a single-level fit's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_result: Option<Box<crate::any_fit::AnyFitResult>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The polish stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolishReport {
    pub optimizer: String,
    pub fits: Vec<PolishedFit>,
    /// The index (in `fits`) of the fit the result is, if any met its own convergence rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<usize>,
    /// Converged fits from other basins whose objective agrees with the selected one within the
    /// declared tolerance and whose point is more than the inventory's cluster radius from it, by
    /// index in `fits`: alternative optima, never merged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternative_optima: Vec<usize>,
    /// Converged fits from other basins that reached the selected point itself (within the
    /// cluster radius): two basins of the search, one optimum of the objective.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub same_optimum: Vec<usize>,
    pub alternative_optimum_tolerance: f64,
}

/// The search's whole report, carried on the fit's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlobalSearchReport {
    pub algorithm: String,
    pub objective: String,
    pub request_sha256: String,
    /// The resolved constants: the declared ones echoed and the derived ones named.
    pub constants: serde_json::Value,
    pub coordinates: Vec<ResolvedCoordinate>,
    pub held: Vec<String>,
    pub stop: SearchStop,
    /// Each run's own stop, in order (CMA-ES restarts; a single entry otherwise).
    pub run_stops: Vec<SearchStop>,
    /// What the fit's `converged` means for this search.
    pub convergence: String,
    pub totals: SearchTotals,
    pub best: NamedCandidate,
    pub inventory: Vec<Basin>,
    pub origin_attribution: OriginAttribution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_spread: Option<SearchSpread>,
    pub generations: Vec<GenerationRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polish: Option<PolishReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
    pub archive: ArchiveRecord,
    /// The archive's rows; written by the caller to `archive.filename`, never serialized here.
    #[serde(skip)]
    pub archive_rows: Vec<Candidate>,
    #[serde(skip)]
    pub archive_header: Option<StreamHeader>,
    /// Step records for the independent oracle (`validation/global_start`), only when asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<serde_json::Value>,
    /// eSS's local fits (issue #418), in the order they ran; worker by worker in a cooperative
    /// search.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_searches: Vec<super::LocalSearchRecord>,
    /// The exchanges between a cooperative `ess` search's workers (issue #453), in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exchanges: Vec<super::ExchangeRecord>,
}

impl GlobalSearchReport {
    /// The archive as NDJSON: the header line, then one candidate per line.
    pub fn archive_ndjson(&self) -> mantra_types::Result<String> {
        let header = self.archive_header.clone().ok_or_else(|| {
            mantra_types::MantraError::Validation(
                "the global search report carries no archive header".into(),
            )
        })?;
        archive_ndjson(&header, &self.archive_rows)
    }
}

/// The archive as NDJSON.
pub fn archive_ndjson(header: &StreamHeader, rows: &[Candidate]) -> mantra_types::Result<String> {
    let encode = |value: serde_json::Result<String>| {
        value.map_err(|error| mantra_types::MantraError::Validation(error.to_string()))
    };
    let mut text = encode(serde_json::to_string(&StreamHeaderLine {
        stream_header: header.clone(),
    }))?;
    text.push('\n');
    for row in rows {
        text.push_str(&encode(serde_json::to_string(row))?);
        text.push('\n');
    }
    Ok(text)
}
