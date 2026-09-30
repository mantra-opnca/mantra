//! The `mantra.experimental-design-report/v1alpha1` contract (issue #45).
//!
//! The report carries everything needed to audit the selection without re-running it: the
//! declared information object, every start (trace, status, failure), the comparator search, the
//! independent reference, the fixed-schedule information of baseline/selected/reference, the
//! finite-difference gradient step study, and the simulation-estimation replicates with every
//! failure kept in its denominator.

use mantra_data::CanonicalEventDocument;
use mantra_fit::rtr_core::RtrCoreIteration;
use mantra_information::InformationMatrix;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{LocalPoint, ReferenceKind, SimulationEstimationSpec, SingularityPolicy};

pub const EXPERIMENTAL_DESIGN_REPORT_SCHEMA: &str = "mantra.experimental-design-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentalDesignReport {
    pub schema_version: String,
    pub model_hash: String,
    pub request_hash: String,
    /// Fingerprint of the compiled baseline (template) event scenario.
    pub template_fingerprint: String,
    pub subjects: usize,
    /// `K`: movable observations per subject.
    pub observation_count: usize,
    pub max_time: f64,
    /// The movable slots, in schedule order, with each subject's source-row lineage.
    pub slots: Vec<SlotIdentity>,
    pub criterion: CriterionDescription,
    pub baseline: ScheduleEvaluation,
    pub selected: SelectedSchedule,
    pub reference: ReferenceComparison,
    pub comparator_search: ComparatorSearch,
    pub optimization: OptimizationReport,
    pub gradient_step_study: Vec<GradientStepStudy>,
    /// `exp((Phi_A - Phi_B) / p)`: the design efficiency of A relative to B (`1` is equal).
    pub efficiencies: Efficiencies,
    /// The selected schedule as a full event document (only ordinary observation times differ from
    /// the template).
    pub selected_events: CanonicalEventDocument,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_estimation: Option<SimulationEstimationReport>,
    /// Statements a reader needs to interpret the numbers correctly.
    pub notes: Vec<String>,
}

/// One movable observation slot: a declared identity and the template records it rewrites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlotIdentity {
    pub id: String,
    /// `(subject, source_row)` of the template observation this slot moves, per subject.
    pub lineage: Vec<SlotLineage>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlotLineage {
    pub subject: String,
    pub source_row: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CriterionDescription {
    pub name: String,
    pub direction: String,
    pub formula: String,
    pub singularity: SingularityPolicy,
    /// The declared local point, verified against the compiled model before any evaluation.
    pub local_point: LocalPoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationStatus {
    Evaluable,
    NotPositiveDefinite,
    ComputationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScheduleEvaluation {
    pub times: Vec<f64>,
    pub status: EvaluationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub log_det: Option<f64>,
    /// Fingerprint of the compiled event scenario these times materialize into.
    pub fingerprint: Option<String>,
    /// The full information object, with its expectation/chart/random-effect labels.
    pub information: Option<InformationMatrix>,
    /// `sqrt(diag(G^-1))` in the information chart: the design-predicted standard errors.
    pub predicted_se: Option<Vec<f64>>,
    /// The ridge added before the log-determinant, if the singularity policy asked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge_applied: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectedSchedule {
    #[serde(flatten)]
    pub schedule: ScheduleEvaluation,
    /// Index into `optimization.starts` of the start this schedule came from.
    pub start_index: usize,
    /// Whether the selected start met its own convergence certificate. `false` is reported, not
    /// hidden: the schedule is then the best iterate found, not a certified stationary point.
    pub converged: bool,
    /// Central-difference gradient of the criterion in time at the selected schedule.
    pub gradient: Option<Vec<f64>>,
    pub gradient_step: f64,
    /// Number of starts whose final value is within `1e-6 * (1 + |Phi|)` of the selected one.
    pub agreeing_starts: usize,
    pub boundary_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceComparison {
    pub kind: ReferenceKind,
    pub source: String,
    pub declared_log_det: Option<f64>,
    /// The reference times evaluated through mantra's own information operator.
    pub schedule: ScheduleEvaluation,
    /// `mantra(reference times) - declared`, when the reference declared a value.
    pub log_det_gap_to_declared: Option<f64>,
    /// `Phi(selected) - Phi(reference times)`: `>= 0` up to tolerance when the search found the
    /// reference optimum or better.
    pub selected_minus_reference: Option<f64>,
    pub max_abs_time_difference: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComparatorSearch {
    pub grid_points: usize,
    pub grid_times: Vec<f64>,
    pub evaluations: usize,
    pub not_evaluable: usize,
    pub best_times: Vec<f64>,
    pub best_fingerprint: Option<String>,
    pub best_log_det: Option<f64>,
    /// `Phi(selected) - Phi(best grid schedule)`: `>= 0` up to tolerance.
    pub selected_minus_best: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationReport {
    pub starts: Vec<StartResult>,
    /// Criterion evaluations (each a full materialize + information solve), all starts.
    pub criterion_evaluations: usize,
    pub not_evaluable_evaluations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StartResult {
    pub index: usize,
    pub label: String,
    pub start_times: Vec<f64>,
    pub start_log_det: Option<f64>,
    /// Fingerprints of the compiled event scenarios the start and final schedules materialize into.
    pub start_fingerprint: Option<String>,
    pub final_times: Vec<f64>,
    pub final_log_det: Option<f64>,
    pub final_fingerprint: Option<String>,
    pub converged: bool,
    pub reason: String,
    pub gradient_norm: f64,
    pub optimizer_evaluations: usize,
    pub criterion_evaluations: usize,
    pub boundary_margin: f64,
    pub trace: Vec<RtrCoreIteration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GradientStepStudy {
    pub at: String,
    pub times: Vec<f64>,
    /// Each entry: the time step as a fraction of `max_time`, the step actually used after the
    /// neighbour-gap shrink, and the central-difference gradient.
    pub steps: Vec<GradientAtStep>,
    /// Largest `|g(h_i) - g(h_{i+1})|` over consecutive steps in the plateau (steps `<= 1e-3`).
    pub plateau_max_difference: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GradientAtStep {
    pub fraction: f64,
    pub step_used: f64,
    pub gradient: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Efficiencies {
    pub baseline_relative_to_selected: Option<f64>,
    pub reference_relative_to_selected: Option<f64>,
    pub parameters: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulationEstimationReport {
    pub spec: SimulationEstimationSpec,
    pub parameters: Vec<String>,
    /// The truth fixed effects the data were simulated from (natural scale, in `parameters` order).
    pub truth: Vec<f64>,
    pub schedules: Vec<ScheduleSimulation>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScheduleSimulation {
    pub label: String,
    pub times: Vec<f64>,
    pub denominators: ReplicateDenominators,
    pub replicates: Vec<ReplicateOutcome>,
    pub summaries: Vec<ParameterRecovery>,
    /// Wall-clock cost of this schedule's simulate-and-fit stage. Not deterministic: excluded
    /// from the thread-invariance comparison.
    pub runtime: RuntimeReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeReport {
    pub wall_seconds: f64,
    /// Sum of fit iterations over every replicate that returned a fit.
    pub fit_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicateDenominators {
    pub requested: usize,
    pub converged: usize,
    pub not_converged: usize,
    pub fit_errors: usize,
    pub simulation_failures: usize,
    /// Of the converged fits, how many produced a fit-reported covariance / did not.
    pub covariance_succeeded: usize,
    pub covariance_failed: usize,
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
    /// Natural-scale fixed-effect estimates in `parameters` order, when the fit returned any.
    pub estimates: Option<Vec<f64>>,
    pub objective: Option<f64>,
    /// Optimizer iterations the fit took (an evaluation count; deterministic, unlike wall time).
    #[serde(default)]
    pub iterations: usize,
    /// What the fit-reported covariance did. Only a converged fit is asked for one.
    pub covariance: CovarianceStatus,
    /// Fit-reported standard errors of the log estimates in `parameters` order (the full observed
    /// Laplace Hessian in the model-declared chart, i.e. random effects marginalized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_se_log: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovarianceStatus {
    /// The fit did not converge (or did not return), so no covariance was requested.
    NotAttempted,
    Succeeded,
    Failed,
}

/// Recovery of one parameter on the log scale (the information chart).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParameterRecovery {
    pub parameter: String,
    /// Statistics over the converged replicates.
    pub converged_only: RecoveryStatistics,
    /// Statistics over every replicate that returned an estimate, converged or not.
    pub all_returned: RecoveryStatistics,
    /// Design-predicted standard error of the log estimate (`sqrt` of `G^-1`'s diagonal).
    pub predicted_se: Option<f64>,
    /// `empirical_sd(converged_only) / predicted_se`.
    pub sd_over_predicted_se: Option<f64>,
    /// Coverage of the design-predicted Wald interval over *all requested* replicates: a replicate
    /// with no converged estimate is a miss, never dropped.
    pub coverage_all_requested: Option<f64>,
    pub coverage_mc_error: Option<f64>,
    /// Mean of `estimate / truth - 1` over the converged replicates (natural scale).
    pub relative_bias: Option<f64>,
    /// Median of `estimate / truth - 1`: robust to the runaway replicates that dominate the mean.
    pub median_relative_bias: Option<f64>,
    /// Mean fit-reported SE of the log estimate over the replicates where it succeeded.
    pub mean_fit_se: Option<f64>,
    /// `empirical_sd(converged_only) / mean_fit_se`: 1 means the reported SE is calibrated.
    pub sd_over_mean_fit_se: Option<f64>,
    /// Mean width of the fit-SE Wald interval on the log scale, `2 z mean_fit_se`.
    pub mean_fit_interval_width: Option<f64>,
    /// Coverage of the fit-SE Wald interval, denominator = every requested replicate (a replicate
    /// without a fit-reported SE is a miss).
    pub fit_coverage_all_requested: Option<f64>,
    /// The same coverage conditional on the covariance having succeeded (denominator = those).
    pub fit_coverage_given_covariance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryStatistics {
    pub count: usize,
    pub bias: Option<f64>,
    pub bias_mc_error: Option<f64>,
    pub rmse: Option<f64>,
    pub sd: Option<f64>,
}
