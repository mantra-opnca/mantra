//! The causal exposure-response report (issue #281).
//!
//! Three things are kept apart by name: the **identifying functional** (what is estimated, under
//! which declared assumptions), its **Monte Carlo approximation** (how the functional was
//! integrated, and the error of that integration alone) and the **statistical uncertainty** (how
//! the estimate would vary over samples, by the declared method). Every failure stays in the
//! denominator of the stage it happened in.

use crate::nuisance::fit::FitMetric;
use crate::request::{CausalErRequest, IdentificationDeclarations};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The schema of a [`CausalErReport`].
pub const CAUSAL_ER_REPORT_SCHEMA: &str = "mantra.causal-er-report/v1alpha1";

/// The name of the identifying functional.
pub const FUNCTIONAL_NAME: &str = "parametric_g_formula_constant_static_cumulative_risk";
/// The name of the Monte Carlo estimator.
pub const ESTIMATOR_NAME: &str = "mediator_history_monte_carlo_analytic_survival";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CausalErReport {
    pub schema_version: String,
    pub request_digest: String,
    pub request: CausalErRequest,
    pub provenance: Provenance,
    pub identifying_functional: IdentifyingFunctional,
    pub monte_carlo_approximation: MonteCarloApproximation,
    pub statistical_uncertainty: StatisticalUncertainty,
    /// One analysis per declared grid; the first is the primary.
    pub grids: Vec<GridAnalysis>,
    /// How the curve and contrasts move across the declared grids (empty for one grid).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grid_sensitivity: Vec<GridSensitivity>,
    pub failures: FailureSummary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// The popPK package the fit is of, and the fitted package's hash.
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub events_fingerprint: String,
    pub threads: usize,
    pub reduction: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentifyingFunctional {
    pub name: String,
    /// `psi(e) = E_{L, B^e}[1 - prod_i (1 - q_i(e, B_i^e, L))]`, the mediator histories drawn from
    /// the declared transitions under the intervention.
    pub formula: String,
    /// The declared factorization: mediators with their conditioning features, and the hazard's.
    pub factorization: Vec<FactorDescription>,
    /// The declared assumptions, verbatim.
    pub declarations: IdentificationDeclarations,
    /// Always: the estimate is identified under the declared assumptions, none of which was
    /// verified from the data.
    pub status: String,
    /// The scope statement: discrete time only, never continuous-time causal validity.
    pub scope: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FactorDescription {
    pub role: String,
    pub family: String,
    pub reads: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloApproximation {
    pub estimator: String,
    pub draws_per_subject: usize,
    /// How the streams are keyed; the intervention level is not part of the key, so every level
    /// reuses the same innovations (common random numbers).
    pub key_layout: String,
    /// What the Monte Carlo standard error is conditional on.
    pub standard_error_scope: String,
    /// Simulation floors applied to draws (an approximation the fits do not make), with the count
    /// of draws each floored, per grid.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub floors: Vec<FloorUse>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FloorUse {
    pub grid: String,
    pub mediator: String,
    pub floor: f64,
    pub floored_draws: usize,
    pub total_draws: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum StatisticalUncertainty {
    /// None was requested.
    None,
    SubjectBootstrap(BootstrapSummary),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapSummary {
    pub resampling_unit: String,
    pub strata: Option<String>,
    /// The stages refit on every resample, in order.
    pub refit_stages: Vec<String>,
    /// Whether the popPK stage's uncertainty is propagated.
    pub propagates_pop_pk: bool,
    pub level: f64,
    pub interval: String,
    pub replicates: StageCount,
    /// Per failed replicate, the stage it failed in and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed: Vec<ReplicateFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplicateFailure {
    pub replicate: usize,
    pub stage: String,
    pub reason: String,
}

/// A stage's denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageCount {
    pub requested: usize,
    pub succeeded: usize,
    pub failed: usize,
}

/// The analysis on one interval grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridAnalysis {
    pub grid: String,
    pub boundaries: Vec<f64>,
    pub table: TableSummary,
    pub nuisance_fits: Vec<NuisanceFitReport>,
    pub curve: Vec<InterventionResult>,
    pub contrasts: Vec<ContrastResult>,
    pub positivity: Vec<PositivityLevel>,
    /// The person-interval table, when the request asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<PersonIntervalRow>>,
}

/// One followed interval of one subject, as the models read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PersonIntervalRow {
    pub subject: String,
    pub interval: usize,
    pub start: f64,
    pub end: f64,
    pub event: bool,
    /// The interval exposure; absent where it failed (`exposure_failure` says why).
    pub exposure: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_failure: Option<String>,
    /// Per mediator, its value (`null`: missing).
    pub mediators: BTreeMap<String, Option<f64>>,
    pub baseline: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TableSummary {
    pub subjects: StageCount,
    /// Subjects in the target population (those with a complete baseline and first interval).
    pub analysed_subjects: usize,
    pub rows: usize,
    pub events: usize,
    /// Subjects whose follow-up ended before the horizon without an event.
    pub censored_subjects: usize,
    /// Interval exposures: requested, computed and failed.
    pub exposure_imputation: StageCount,
    /// Subjects whose conditional mode search stopped short (their exposure is still computed).
    pub unconverged_modes: usize,
    /// Rows left out of each model's fit, by reason.
    pub excluded_rows: BTreeMap<String, BTreeMap<String, usize>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NuisanceFitReport {
    pub role: String,
    /// `maximum_likelihood` or `supplied`.
    pub source: String,
    pub metric: FitMetric,
    pub parameters: Vec<String>,
    pub estimates: Vec<f64>,
    pub rows: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub converged: bool,
    pub iterations: usize,
    pub stop: String,
    /// The expected information in chart units before any ridge (`mantra-fit`'s spectrum).
    pub metric_spectrum: mantra_fit::MetricSpectrum,
    pub covariance: NuisanceCovariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum NuisanceCovariance {
    Available {
        /// The inverse expected information (natural coordinates).
        model_based: Vec<Vec<f64>>,
        /// `H^-1 (sum_subjects u u^T) H^-1`, scores clustered by subject; absent where the observed
        /// Hessian does not factor.
        cluster_sandwich: Option<Vec<Vec<f64>>>,
    },
    Unavailable {
        reason: String,
    },
}

/// The interventional curve at one level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InterventionResult {
    pub level: f64,
    /// The interventional curve's discrete-time hazard by interval, `(S_{k-1} - S_k) / S_{k-1}`
    /// of the averaged survival (not an average of the draws' conditional hazards).
    pub hazard: Vec<f64>,
    /// `psi_k(e)`: the cumulative risk by the end of interval `k`.
    pub cumulative_risk: Vec<f64>,
    pub survival: Vec<f64>,
    /// `psi(e)` at the horizon.
    pub acerc: f64,
    /// The Monte Carlo standard error of `acerc`, conditional on the fitted nuisances and the
    /// target baselines; absent with one draw per subject.
    pub mc_standard_error: Option<f64>,
    /// Statistical uncertainty, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<UncertaintyInterval>,
    /// Pointwise bands of the cumulative risk by interval, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cumulative_risk_band: Option<Vec<UncertaintyInterval>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContrastResult {
    pub from: f64,
    pub to: f64,
    /// `psi(to) - psi(from)`.
    pub risk_difference: f64,
    /// From the paired per-subject differences (common random numbers).
    pub mc_standard_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<UncertaintyInterval>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyInterval {
    pub lower: f64,
    pub upper: f64,
    pub standard_error: f64,
    /// Replicates the interval was formed from (the failed ones counted in the summary).
    pub replicates: usize,
}

/// Positivity at one intervention level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PositivityLevel {
    pub level: f64,
    /// The worst verdict over the intervals.
    pub verdict: SupportVerdict,
    /// How many intervals reach each verdict: early intervals, while exposure is still
    /// accumulating, can be unsupported for every level that later ones support.
    pub interval_verdicts: BTreeMap<String, usize>,
    pub intervals: Vec<PositivityInterval>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PositivityInterval {
    pub interval: usize,
    /// Observed at-risk rows in the interval.
    pub at_risk_rows: usize,
    /// Of those, rows whose exposure lies within the bandwidth of the level.
    pub rows_within_bandwidth: usize,
    /// The observed exposure range among at-risk rows.
    pub observed_exposure_range: (f64, f64),
    /// Per quantile stratum of the first mediator as the g-formula simulates it under the level:
    /// the stratum's bounds and the observed at-risk rows in it within the bandwidth.
    pub strata: Vec<SupportStratum>,
    pub verdict: SupportVerdict,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportStratum {
    pub lower: f64,
    pub upper: f64,
    pub rows_within_bandwidth: usize,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SupportVerdict {
    /// Every stratum holds at least `min_rows` observed rows within the bandwidth.
    Supported,
    /// Some stratum holds fewer than `min_rows`, none is empty.
    Sparse,
    /// Some stratum holds no observed row within the bandwidth.
    Unsupported,
    /// The level lies outside the observed exposure range of the interval.
    ExtrapolationDominated,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridSensitivity {
    pub grid: String,
    pub horizon: f64,
    /// `psi(e)` on this grid minus on the primary grid, per level.
    pub acerc_shift: Vec<(f64, f64)>,
    pub contrast_shift: Vec<ContrastShift>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContrastShift {
    pub from: f64,
    pub to: f64,
    pub shift: f64,
}

/// Every failure, by stage.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailureSummary {
    pub subjects: Vec<SubjectFailure>,
    pub trajectories: StageCount,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trajectory_failures: Vec<SubjectFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectFailure {
    pub grid: String,
    pub subject: String,
    pub stage: String,
    pub reason: String,
}
