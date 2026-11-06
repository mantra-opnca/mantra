//! The fit benchmark report (issue #86): raw times kept, every requested slot present.

use crate::refusal::Refusal;
use crate::request::{ArmOrder, Warmup};
use crate::timer::AttemptRecord;
use mantra_engine::eval_counts::EvalCounts;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The schema of a [`FitBenchmarkReport`].
pub const FIT_BENCHMARK_REPORT_SCHEMA: &str = "mantra.fit-benchmark-report/v1alpha1";

/// What the summary is, in the words it is always labelled with.
pub const SUMMARY_LABEL: &str = "first-iteration planning estimate";

/// What the numbers are not.
pub const LIMITS: &str =
    "A planning estimate for this machine, this model, this data and this fit configuration: \
the time of the first few attempted outer iterations at each thread count. It does not predict \
convergence or total fit time, and a later iteration may cost more or less than an early one.";

/// What an attempted outer iteration's time includes and leaves out.
pub const TIMING_BOUNDARY: &str = "An attempted outer iteration runs from the start of the production fit driver's loop body to the \
point it finalizes its trace entry: conditional-mode searches, derivatives, metric assembly, \
trial evaluations, rejected trials and the step decision. Setup before the first attempt \
(binding, the initial evaluation and derivatives), the finish after the last, preparation, \
synthetic generation, the identifiability check and report serialization are timed apart. A \
trailing zero-work entry that says the fit was already converged is not an attempt.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReportStatus {
    /// At least one usable comparison exists.
    Completed,
    /// The request was refused by name before any timing.
    Refused,
    /// Timing ran, but no arm gives a usable comparison.
    NoUsableComparison,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Digests {
    pub model: String,
    pub events: String,
    pub request: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Hardware {
    pub os: String,
    pub arch: String,
    /// `std::thread::available_parallelism` of this process at the time of the run.
    pub logical_parallelism: usize,
}

impl Hardware {
    /// This machine, as the process sees it.
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_parallelism: std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        }
    }
}

/// The data the fit ran on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DataRecord {
    /// `actual` or `synthetic`.
    pub mode: String,
    pub subjects: usize,
    pub records: usize,
    /// The semantic fingerprint of the events the fit was given (the cohort itself for synthetic).
    pub events_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic: Option<crate::synthetic::SyntheticRecord>,
}

/// The declared fit and the runtime policy held across arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitRecord {
    pub optimizer: String,
    /// The objective by its own name (`LaplaceContinuous`, an AGQ objective with its grid,
    /// `map(<objective>)`), never "the likelihood".
    pub objective: String,
    /// The marginal approximation the request declared (`kind`, and its node grid when it is an
    /// adaptive Gauss-Hermite objective).
    pub marginal_approximation: mantra_model::MarginalApproximation,
    pub latent_structure: String,
    /// The `max_iterations` the request's fit configuration carried, replaced by the budget.
    pub configured_max_iterations: usize,
    pub attempted_iteration_budget: usize,
    #[schemars(with = "serde_json::Value")]
    pub config: mantra_fit::FitConfig,
    pub numerical_mode: String,
    pub lanes: Option<usize>,
    /// The runtime policy every arm ran under but for `num_threads`.
    pub runtime_policy: mantra_model::RuntimePolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScheduledArm {
    pub repeat: usize,
    pub threads: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScheduleRecord {
    pub arm_order: ArmOrder,
    pub warmup: Warmup,
    pub repeats: usize,
    pub requested_threads: Vec<usize>,
    /// The order the slots ran in.
    pub order: Vec<ScheduledArm>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArmStatus {
    /// The fit ran and returned.
    Completed,
    /// The fit ran and failed with a named error.
    Failed,
    /// The arm was refused before it ran.
    Refused,
}

/// One requested arm and repeat. A slot that did not complete keeps its place, its reason and
/// the time it took; its per-attempt measurements are null, never zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmRecord {
    pub repeat: usize,
    pub threads: usize,
    pub status: ArmStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Seconds to prepare the arm (policy, resolution, warm-up), outside the fit.
    pub preparation_seconds: f64,
    /// Seconds from the fit's start to its first attempt: initial evaluation and derivatives.
    pub setup_seconds: Option<f64>,
    /// Seconds from the last attempt to the fit's return.
    pub finish_seconds: Option<f64>,
    /// Wall-clock seconds of the whole fit call, whether or not it completed.
    pub fit_seconds: f64,
    /// Every attempted outer iteration the production driver reported, in order; null when the
    /// arm did not complete.
    pub attempts: Option<Vec<AttemptRecord>>,
    pub attempt_count: Option<usize>,
    /// Attempts a failed fit had reported before it failed; they are not measurements of a
    /// completed arm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempts_before_failure: Option<usize>,
    pub stop_reason: Option<String>,
    pub converged: Option<bool>,
    pub objective: Option<f64>,
    /// The bits of `objective`, so strict-mode agreement is checkable without a text round trip.
    pub objective_bits: Option<String>,
    /// The canonical hash of the fitted model's document.
    pub estimates_digest: Option<String>,
    pub subjects_total: usize,
    pub subjects_failed: Option<usize>,
    /// The work the attempts did, summed from the trace's evaluation counts.
    #[schemars(with = "Option<serde_json::Value>")]
    pub work: Option<EvalCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub conditional_hessian_audit: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Comparability {
    Comparable,
    /// Not compared with the one-thread arm, and why.
    NotComparable {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Spread {
    pub min: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub max: f64,
}

/// One thread count's summary over its repeats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThreadSummary {
    pub threads: usize,
    pub repeats_requested: usize,
    pub repeats_usable: usize,
    /// Median over repeats of the median per-attempt time. Null where no repeat is usable.
    pub median_attempt_seconds: Option<f64>,
    /// Spread of every included attempt's time across attempts and repeats.
    pub attempt_spread: Option<Spread>,
    /// Spread of the repeats' own medians.
    pub repeat_median_spread: Option<Spread>,
    pub speedup_vs_one_thread: Option<f64>,
    /// `speedup / threads`.
    pub parallel_efficiency: Option<f64>,
    pub comparability: Comparability,
}

/// How the arms' numerical results agree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgreementRecord {
    pub numerical_mode: String,
    /// Strict mode promises bitwise agreement across thread counts.
    pub bitwise_identical_objective_and_estimates: bool,
    pub max_relative_objective_difference: Option<f64>,
    /// The tolerance a relaxed run is held to, named; null in strict mode.
    pub declared_tolerance: Option<f64>,
    pub within_contract: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SummaryRecord {
    /// Always [`SUMMARY_LABEL`].
    pub label: String,
    pub baseline_threads: Option<usize>,
    pub per_threads: Vec<ThreadSummary>,
    pub agreement: Option<AgreementRecord>,
    pub limits: String,
}

/// `mantra.fit-benchmark-report/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitBenchmarkReport {
    pub schema_version: String,
    pub status: ReportStatus,
    pub digests: Digests,
    pub hardware: Hardware,
    pub data: Option<DataRecord>,
    pub fit: Option<FitRecord>,
    pub schedule: Option<ScheduleRecord>,
    pub timing_boundary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refusals: Vec<Refusal>,
    pub arms: Vec<ArmRecord>,
    pub summary: Option<SummaryRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preflight: Option<crate::preflight::PreflightRecord>,
    /// Seconds spent before the first arm: compilation, synthetic generation, the check.
    pub preparation_seconds: f64,
}

impl FitBenchmarkReport {
    /// Whether a usable comparison exists; the CLI exits nonzero when it does not.
    pub fn usable(&self) -> bool {
        self.status == ReportStatus::Completed
    }
}
