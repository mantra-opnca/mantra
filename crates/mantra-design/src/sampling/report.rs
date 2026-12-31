//! The `mantra.experimental-design-report/v1alpha2` contract (issues #45, #49).
//!
//! The report carries everything needed to audit a selection without re-running it: the resolved
//! request (every default echoed), the information operator's identity, the worlds, the criterion's
//! chart, treatment and terms, every branch with every start's trace, the relaxed and the exact
//! design with their allocation and grid stages, the comparators and references, the
//! time-derivative check, every evaluated design's per-world information and criterion terms, the
//! exact design's event document with its lineage, the simulation-estimation, provenance and
//! runtime.

use mantra_data::CanonicalEventDocument;
use mantra_information::{FirstOrderInformationVariant, LaplaceDraws};
use mantra_model::CoordinateTarget;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::allocation::AllocationReport;
use super::criteria::TreatmentKind;
use super::problem::WorldEvaluation;
use super::request::{
    CriterionChart, LaplaceFormSpec, LocalPoint, NamedDesign, ReferenceKind,
    SimulationEstimationSpec, SingularityPolicy, TimeDerivativeSpec,
};
use super::search::{BoundaryDiagnostics, BranchResult, GridComparison};
use super::space::{RecordLineage, RemovedRecord};
use super::worlds::WorldDescription;

pub const EXPERIMENTAL_DESIGN_REPORT_SCHEMA: &str = "mantra.experimental-design-report/v1alpha2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentalDesignReport {
    pub schema_version: String,
    pub model_hash: String,
    pub request_hash: String,
    /// Fingerprint of the compiled baseline (template) event scenario.
    pub template_fingerprint: String,
    pub information: InformationIdentity,
    pub criterion: CriterionDescription,
    pub worlds: WorldsDescription,
    pub design_space: DesignSpaceDescription,
    pub baseline: DesignEvaluation,
    /// The best design of the continuous search (relaxed sizes where the allocation is searched).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxed: Option<DesignEvaluation>,
    /// The exact design: integer sizes, grid times where a grid is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<DesignEvaluation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<SearchReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation: Option<AllocationReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridStage>,
    /// Designs evaluated as named (the `evaluate_only` mode, and the references).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evaluated: Vec<DesignEvaluation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<ReferenceComparison>,
    /// The declared criterion on each comparator operator at the baseline, selected and reference
    /// designs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operator_comparisons: Vec<OperatorComparison>,
    /// The declared limits of quantification and what they do to each reported design (issue #51);
    /// absent where the search operator reads none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reporting_limits: Option<ReportingLimitsReport>,
    /// The selected design re-evaluated on the Laplace operator's fresh draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_draws: Option<FreshDrawEvaluation>,
    pub time_derivative_check: Vec<TimeDerivativeCheck>,
    /// `exp((Phi_A - Phi_B) / p)` for D-type criteria: the baseline's efficiency relative to the
    /// selected design.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_efficiency: Option<f64>,
    /// The exact design as the event document a study would run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_events: Option<SelectedEvents>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_estimation: Option<SimulationEstimationReport>,
    /// What a declared analysis prior did to the criterion (issue #383); absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_prior: Option<AnalysisPriorReport>,
    pub provenance: ReportProvenance,
    /// Measured wall-clock cost of each stage. Not deterministic: excluded from the
    /// thread-invariance comparison.
    pub runtime: DesignRuntime,
    pub notes: Vec<String>,
}

/// Records reported under declared limits of quantification (issue #51).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReportingLimitsReport {
    /// How a record of a limited sample is reported.
    pub rule: String,
    pub samples: Vec<LimitedSample>,
    /// At the baseline, selected and reference designs, in each world.
    pub designs: Vec<LimitedDesign>,
    /// The operator that gives every record a reported value's information, on the same draws; its
    /// criterion at the same designs is in `operator_comparisons`.
    pub every_value_reported_operator: String,
    /// How far the operator's mean score moves an estimate at each of those designs, in each
    /// world. The scores of the law the records are drawn from have mean zero, so a large shift
    /// says the operator's approximation is not that law and its information is overstated or
    /// understated there.
    pub score_shifts: Vec<DesignScoreShift>,
}

/// The largest score shift of one design in one world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignScoreShift {
    pub design: String,
    pub world: String,
    /// Absent where the design's information has no inverse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest: Option<mantra_information::ScoreShift>,
    /// Whether the shift is resolved from the draws' noise and above a quarter of a standard error.
    pub material: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LimitedSample {
    pub sample: String,
    pub group: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub lloq: f64,
    pub unit: String,
}

/// What one design's records are expected to report in one world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LimitedDesign {
    pub design: String,
    pub world: String,
    pub group: String,
    /// The expected fraction below the limit by endpoint and time, then by endpoint. Its Monte
    /// Carlo error is over the operator's own virtual subjects.
    pub below_limit: Vec<mantra_information::ExpectedBelowLimit>,
    /// The loss of the criterion's value to the limits, `every value reported - reported` (both
    /// maximized), over the whole design and all worlds; absent where either is not evaluable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion_loss: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InformationIdentity {
    /// The operator the criterion reads, named (`laplace_expected_information/score_outer_product`,
    /// `first_order_fisher_rao/full`, `individual_expected_fim_at_eta_zero`).
    pub operator: String,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_form: Option<LaplaceFormSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<LaplaceDraws>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_order_variant: Option<FirstOrderInformationVariant>,
    /// The resolved method of the information's derivative in time, with its provenance.
    pub time_derivative: TimeDerivativeSpec,
    pub time_derivative_provenance: String,
    pub local_point: LocalPoint,
    /// Information evaluations (one group at one world at one set of times), all stages.
    pub evaluations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CriterionDescription {
    /// `d_optimality`, `a_optimality`, `c_optimality`, `compound`, with the aggregation's name.
    pub name: String,
    pub direction: String,
    pub chart: CriterionChart,
    pub chart_labels: Vec<String>,
    pub treatment: TreatmentKind,
    pub interest: Vec<String>,
    pub nuisance: Vec<String>,
    pub singularity: SingularityPolicy,
    pub terms: Vec<TermDescription>,
    pub aggregation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TermDescription {
    pub id: String,
    pub criterion: String,
    pub formula: String,
    pub weight: f64,
    pub treatment: TreatmentKind,
    pub interest: Vec<String>,
    /// For a compound component or a robust world: its reference value per world and what it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_kind: Option<String>,
    /// A c-criterion's contrast in the criterion chart and where it came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast_provenance: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_matrix: Option<Vec<Vec<f64>>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldsDescription {
    pub kind: String,
    pub worlds: Vec<WorldDescription>,
    /// Robust minimax references per world: computed optima (with their designs) or declared.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reference_optima: Vec<ReferenceOptimum>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceOptimum {
    /// The world (robust) or component (compound) it belongs to.
    pub of: String,
    pub world: String,
    pub value: f64,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design: Option<NamedDesign>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignSpaceDescription {
    pub horizon: [f64; 2],
    pub groups: Vec<GroupDescription>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<Vec<f64>>,
    /// The branches searched, or why they were exchanged greedily.
    pub branch_enumeration: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GroupDescription {
    pub id: String,
    pub subjects: Vec<String>,
    pub size: usize,
    pub min_spacing: f64,
    pub samples: Vec<SampleDescription>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SampleDescription {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub role: String,
    pub baseline: f64,
    pub windows: Vec<[f64; 2]>,
    pub cost: f64,
    /// The sample's declared lower limit of quantification (issue #51).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<super::request::SampleLimit>,
    /// `(subject, source_row)` of the template record each subject's sample rewrites.
    pub lineage: Vec<(String, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationStatus {
    Evaluable,
    NotEvaluable,
    Infeasible,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignEvaluation {
    pub design: NamedDesign,
    pub status: EvaluationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The criterion (the aggregate over the worlds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The search surrogate's value, where it differs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Fingerprint of the compiled event scenario the design materializes into.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    pub worlds: Vec<WorldEvaluation>,
    /// The criterion's gradient in each searched time, by `group:sample`, and in each group size.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gradient: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<BoundaryDiagnostics>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchReport {
    pub branches: Vec<BranchResult>,
    pub selected_branch: String,
    /// The Euclidean comparator on the selected branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub euclidean: Option<BranchResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_comparator: Option<GridComparison>,
    /// The exact-allocation re-search of the times (sizes held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_times: Option<BranchResult>,
    pub not_evaluable_evaluations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GridStage {
    pub continuous: NamedDesign,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous_value: Option<f64>,
    /// The nearest-grid design and the local discrete search's result.
    pub nearest: NamedDesign,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_value: Option<f64>,
    pub selected: NamedDesign,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_value: Option<f64>,
    pub evaluations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceComparison {
    pub kind: ReferenceKind,
    pub source: String,
    pub evaluation: DesignEvaluation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_value: Option<f64>,
    /// `MANTRA(reference design) - declared`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_to_declared: Option<f64>,
    /// `Phi(selected) - Phi(reference design)`: `>= 0` up to tolerance when the search found the
    /// reference optimum or better.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_minus_reference: Option<f64>,
    /// The largest difference between a selected and a reference time of the same sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs_time_difference: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperatorComparison {
    pub operator: String,
    pub at: Vec<(String, Option<f64>)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FreshDrawEvaluation {
    pub draws: LaplaceDraws,
    /// The criterion on the search's draws and on the fresh ones; the difference estimates the
    /// sample-average approximation's optimism.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_draws_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_draws_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fresh_draws_value: Option<f64>,
}

/// The criterion's time derivative by the declared method against central differences of the
/// criterion itself over moved designs, at a ladder of steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TimeDerivativeCheck {
    pub at: String,
    pub coordinate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared: Option<f64>,
    /// `(step as a fraction of the horizon, central difference)`.
    pub central_differences: Vec<(f64, Option<f64>)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectedEvents {
    pub document: CanonicalEventDocument,
    pub lineage: Vec<RecordLineage>,
    pub removed: Vec<RemovedRecord>,
}

// ---------------------------------------------------------------------------------------------
// Simulation-estimation
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulationEstimationReport {
    pub spec: SimulationEstimationSpec,
    pub parameters: Vec<String>,
    /// The truth the data were simulated from (natural scale, in `parameters` order).
    pub truth: Vec<f64>,
    /// `local point`, or the declared truth's id.
    pub truth_source: String,
    /// What each replicate's fit estimates and where its standard errors come from: the
    /// likelihood's `LaplaceContinuous` fit, or under an analysis prior the MAP estimate
    /// `map(LaplaceContinuous)` with `posterior_local`'s standard errors (issue #383).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_prior_digest: Option<String>,
    /// The generating prior each replicate's truth was drawn from, by digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generating_prior_digest: Option<String>,
    pub designs: Vec<DesignSimulation>,
    /// Each design against the baseline: the gain the information predicted and the gain the
    /// replicates realized.
    pub gains: Vec<DesignGain>,
    pub notes: Vec<String>,
}

/// `ln det Cov(baseline) - ln det Cov(design)` over the recovery parameters: what each information
/// operator predicted (its inverse information's block), and what the converged replicates
/// realized (their sample covariances). Divided by the parameter count it is the log D-efficiency
/// of the baseline relative to the design on the recovery parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignGain {
    pub design: String,
    pub predicted: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical: Option<f64>,
    /// An approximate standard error of `empirical`, `sqrt(sum_k 2 p / (n_k - 1))` over the two
    /// designs' converged counts (the log-determinant of a Gaussian sample covariance), treating
    /// the designs as independent; the shared replicate keys make the difference's error smaller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_standard_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignSimulation {
    pub label: String,
    pub design: NamedDesign,
    /// The design criterion of this design (the report's criterion).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<f64>,
    pub denominators: ReplicateDenominators,
    pub replicates: Vec<ReplicateOutcome>,
    pub summaries: Vec<ParameterRecovery>,
    /// `ln det` of each operator's predicted covariance of the recovery parameters (the block of
    /// its inverse information), the request's operator first, then its comparators.
    pub predicted_log_det_covariance: Vec<(String, f64)>,
    /// `ln det` of the converged replicates' sample covariance of the recovery parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empirical_log_det_covariance: Option<f64>,
    /// The declared posterior decision over the replicates (issue #383).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<super::decision::PosteriorDecisionSummary>,
    /// The fixed-design posterior study over the replicates (issue #383).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_study: Option<super::posterior_study::PosteriorStudySummary>,
    pub runtime: RuntimeReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeReport {
    pub wall_seconds: f64,
    pub fit_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicateDenominators {
    pub requested: usize,
    pub converged: usize,
    pub not_converged: usize,
    pub fit_errors: usize,
    pub simulation_failures: usize,
    pub covariance_succeeded: usize,
    pub covariance_failed: usize,
    /// Converged fits at a boundary: a fixed effect, a residual scale or an IIV standard deviation
    /// more than 10 nats of its log from the truth (a runaway, or a variance collapsing to zero).
    pub boundary_or_runaway: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReplicateStatus {
    Converged,
    NotConverged,
    FitError,
    SimulationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicateOutcome {
    pub replicate: usize,
    pub status: ReplicateStatus,
    pub estimates: Option<Vec<f64>>,
    pub objective: Option<f64>,
    #[serde(default)]
    pub iterations: usize,
    pub covariance: CovarianceStatus,
    /// Fit-reported standard errors on the recovery scale, in `parameters` order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_se: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub boundary: bool,
    /// The coordinates that ran away or collapsed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_coordinates: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// This replicate's own truth on the recovery scale, in `parameters` order, where a
    /// generating prior drew it (issue #383); otherwise the report's `truth`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth: Option<Vec<f64>>,
    /// The declared posterior decision on this replicate (issue #383).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<super::decision::ReplicateDecision>,
    /// The replicate's posterior sample in a fixed-design posterior study (issue #383).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_sample: Option<super::posterior_study::PosteriorSampleLedger>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovarianceStatus {
    NotAttempted,
    Succeeded,
    Failed,
}

/// Recovery of one parameter on its recovery scale: the coordinate a fit moves in (the log of a
/// positive parameter, a real one itself, an entry of Omega's log-Cholesky factor).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParameterRecovery {
    /// The coordinate's label, as display text.
    pub parameter: String,
    /// What the coordinate moves, by its declared ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<CoordinateTarget>,
    /// `log`, `log_shifted` or `log_reflected` (a log of the distance to a declared bound),
    /// `log_cholesky`, or `chart` for any other coordinate.
    pub scale: String,
    /// Statistics over the converged replicates (conditional on success).
    pub converged_only: RecoveryStatistics,
    /// Statistics over every replicate that returned an estimate (unconditional on convergence).
    pub all_returned: RecoveryStatistics,
    /// The design-predicted standard error on the recovery scale (from the declared operator).
    pub predicted_se: Option<f64>,
    pub sd_over_predicted_se: Option<f64>,
    /// The same from every operator (the request's first, then its comparators): the empirical
    /// SD over each operator's predicted SE.
    pub predicted_by_operator: Vec<OperatorPrediction>,
    /// Coverage of the design-predicted Wald interval over all requested replicates (a replicate
    /// with no converged estimate is a miss), with its Monte Carlo error.
    pub coverage_all_requested: Option<f64>,
    pub coverage_mc_error: Option<f64>,
    /// The mean over the converged replicates of `estimate / truth - 1`, both read through the
    /// parameter's own declared chart. Given for a parameter on a log, shifted-log or
    /// reflected-log scale whose truth is not zero.
    pub relative_bias: Option<f64>,
    /// The median of the same.
    pub median_relative_bias: Option<f64>,
    pub mean_fit_se: Option<f64>,
    pub sd_over_mean_fit_se: Option<f64>,
    pub mean_fit_interval_width: Option<f64>,
    pub fit_coverage_all_requested: Option<f64>,
    pub fit_coverage_given_covariance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperatorPrediction {
    pub operator: String,
    pub predicted_se: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_over_predicted_se: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryStatistics {
    pub count: usize,
    pub bias: Option<f64>,
    pub bias_mc_error: Option<f64>,
    pub rmse: Option<f64>,
    pub sd: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReportProvenance {
    pub engine_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    pub os: String,
    pub arch: String,
    pub rustc: String,
}

impl ReportProvenance {
    pub fn capture() -> Self {
        Self {
            engine_version: env!("CARGO_PKG_VERSION").into(),
            git_commit: option_env!("GIT_HASH").map(str::to_string),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            rustc: option_env!("RUSTC_VERSION_OVERRIDE")
                .unwrap_or("rustc 1.98.0")
                .into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DesignRuntime {
    pub search_wall_seconds: f64,
    pub comparator_wall_seconds: f64,
    pub simulation_estimation_wall_seconds: f64,
    pub total_wall_seconds: f64,
}

impl ExperimentalDesignReport {
    /// Trust-region trials whose design was not evaluable, every branch.
    pub fn not_evaluable_evaluations(&self) -> usize {
        self.search
            .as_ref()
            .map_or(0, |s| s.not_evaluable_evaluations)
    }

    /// Whether the selected branch's best start met its convergence certificate (an evaluation-only
    /// run has nothing to converge and counts as converged).
    pub fn selected_converged(&self) -> bool {
        let Some(search) = &self.search else {
            return true;
        };
        search
            .branches
            .iter()
            .find(|b| b.branch.id == search.selected_branch)
            .and_then(|b| b.best_start.map(|i| b.starts[i].converged))
            .unwrap_or(false)
    }

    /// Starts, every branch, that did not converge.
    pub fn not_converged_starts(&self) -> usize {
        self.search.as_ref().map_or(0, |s| {
            s.branches
                .iter()
                .flat_map(|b| &b.starts)
                .filter(|s| !s.converged)
                .count()
        })
    }
}

/// A declared analysis prior's part in a design report (issue #383, `docs/experimental-design.md`
/// "Under an analysis prior"): the criterion of the data alone beside the criterion of the
/// approximate posterior precision, and how much of that precision the prior supplies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisPriorReport {
    pub description: String,
    pub population_prior_digest: String,
    /// The operator's coordinates every matrix here is stated in.
    pub labels: Vec<String>,
    /// The prior's exact curvature at each world's point, or why it is not used there.
    pub worlds: Vec<PriorCurvatureAtWorld>,
    /// At the baseline and the selected design.
    pub designs: Vec<PriorDiagnosticsAtDesign>,
    /// Pairs of fixed effects that enter every template subject's individual parameters
    /// identically: the data identify only their sum, and the split is the prior's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_split: Vec<PriorSplitRedundancy>,
}

/// Two fixed effects the data identify only as a sum, split by the analysis prior (issue #383):
/// what the approximate posterior precision says about either alone is the prior's, never the
/// data's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorSplitRedundancy {
    pub first: String,
    pub second: String,
    /// Which of the two a curved factor of the analysis prior covers.
    pub restricted_by: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorCurvatureAtWorld {
    pub world: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorDiagnosticsAtDesign {
    pub design: String,
    /// The criterion of the likelihood information alone, the same terms and aggregation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion_data_only: Option<f64>,
    /// The criterion of the approximate posterior precision: the design's reported value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion_with_prior: Option<f64>,
    /// The subjects the design enrols: the information share's reference design.
    pub subjects: usize,
    pub worlds: Vec<PriorShareAtWorld>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorShareAtWorld {
    pub world: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information_share: Option<mantra_fit::population_prior::InformationShare>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}
