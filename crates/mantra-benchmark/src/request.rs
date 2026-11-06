//! The fit benchmark request (issue #86): an analysis artifact beside the model package, the data
//! binding and the runtime policy, never part of any of them.

use mantra_fit::pipeline::StageFitRequest;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The schema of a [`FitBenchmarkRequest`].
pub const FIT_BENCHMARK_REQUEST_SCHEMA: &str = "mantra.fit-benchmark-request/v1alpha1";

/// Attempted outer iterations per arm when the request names none.
pub const DEFAULT_ATTEMPTED_ITERATIONS: usize = 3;

/// The order the arms of one repeat run in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArmOrder {
    /// Thread counts in the order listed (ascending when none were listed), every repeat.
    #[default]
    AsListed,
    /// The list rotated left by the repeat's index, so no thread count always runs first.
    RotatedByRepeat,
}

/// What is done before an arm's timed attempts to keep first-use costs out of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Warmup {
    /// Nothing: the first attempt of each arm may carry first-use costs.
    None,
    /// Build the arm's worker pool before the fit starts; no fit work is done.
    #[default]
    PrewarmPool,
    /// Run the arm as usual and mark its first attempt excluded from the summary; the raw time is
    /// kept.
    DiscardFirstAttempt,
}

/// Where the fit's data come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum DataSource {
    /// The supplied events, as bound: every subject and record state kept.
    Actual,
    /// One frozen synthetic cohort generated from the supplied events as a design template.
    Synthetic(SyntheticSpec),
}

/// The cohort a synthetic benchmark generates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyntheticSpec {
    /// Target number of subjects: the template's subjects replicated round-robin under new ids.
    pub subjects: usize,
    /// Whether random effects are drawn (otherwise every subject is typical).
    pub random_effects: bool,
    /// Whether residual noise is added to the simulated observations.
    pub residual_noise: bool,
    /// Scales the generative copy's residual parameters, and only that copy. Recorded there.
    #[serde(default = "one")]
    pub residual_noise_multiplier: f64,
    /// The fit's starting estimates.
    #[serde(default)]
    pub start: StartSpec,
    /// The local identifiability check at the generating truth.
    #[serde(default)]
    pub identifiability: IdentifiabilitySpec,
    /// Time the cohort although the check could not label it identifiable (an unsupported or
    /// indeterminate operator). A rank-deficient verdict is never overridden.
    #[serde(default)]
    pub allow_unverified_identifiability: bool,
}

fn one() -> f64 {
    1.0
}

/// The starting estimates of a synthetic benchmark's fits, separate from the generating truth.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum StartSpec {
    /// The supplied model's own values (which are also the generating truth).
    #[default]
    Model,
    /// The values of a start package given on the command line (`--start-package`).
    Package,
    /// The truth displaced in fitted chart coordinates by a seeded draw, each coordinate by the
    /// magnitude declared for it, else for its class.
    Perturbation {
        seed: u64,
        /// Magnitudes in chart units, keyed by a coordinate label or by a class
        /// (`fixed`, `residual`, `omega`).
        magnitudes: BTreeMap<String, f64>,
    },
}

/// The unridged information operator checked at the truth before timing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentifiabilitySpec {
    /// Virtual subjects of the Monte Carlo expected score information.
    #[serde(default = "default_virtual_subjects")]
    pub virtual_subjects: usize,
    #[serde(default = "default_check_seed")]
    pub seed: u64,
}

fn default_virtual_subjects() -> usize {
    64
}

fn default_check_seed() -> u64 {
    20_261_105
}

impl Default for IdentifiabilitySpec {
    fn default() -> Self {
        Self {
            virtual_subjects: default_virtual_subjects(),
            seed: default_check_seed(),
        }
    }
}

/// How many outer iterations each arm attempts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub attempted_iterations: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            attempted_iterations: DEFAULT_ATTEMPTED_ITERATIONS,
        }
    }
}

/// `mantra.fit-benchmark-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitBenchmarkRequest {
    pub schema_version: String,
    /// The declared fit: optimizer and configuration exactly as a fit stage states them. Its
    /// `max_iterations` is replaced, and recorded, by the budget.
    pub fit: StageFitRequest,
    #[serde(default)]
    pub budget: Budget,
    /// Thread counts, in the order they run. Absent: every integer from 1 through the logical
    /// parallelism available to this process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<Vec<usize>>,
    #[serde(default = "one_repeat")]
    pub repeats: usize,
    #[serde(default)]
    pub arm_order: ArmOrder,
    #[serde(default)]
    pub warmup: Warmup,
    /// Seeds whatever the benchmark itself draws (the synthetic cohort).
    pub seed: u64,
    pub data: DataSource,
}

fn one_repeat() -> usize {
    1
}

impl FitBenchmarkRequest {
    /// Checks what the request itself can be checked for; the fit's own settings are checked by
    /// [`crate::refusal::refusals`] before any timing.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != FIT_BENCHMARK_REQUEST_SCHEMA {
            return Err(format!(
                "a fit benchmark request is {FIT_BENCHMARK_REQUEST_SCHEMA}, not {}",
                self.schema_version
            ));
        }
        self.fit.validate().map_err(|error| error.to_string())?;
        if self.budget.attempted_iterations == 0 {
            return Err("budget.attempted_iterations must be positive".into());
        }
        if self.repeats == 0 {
            return Err("repeats must be positive".into());
        }
        if let Some(threads) = &self.threads {
            if threads.is_empty() {
                return Err("threads, when given, must name at least one count".into());
            }
            if let Some(zero) = threads.iter().find(|count| **count == 0) {
                return Err(format!("thread counts are positive, not {zero}"));
            }
            for (position, count) in threads.iter().enumerate() {
                if threads[..position].contains(count) {
                    return Err(format!("thread count {count} is listed twice"));
                }
            }
        }
        if let DataSource::Synthetic(spec) = &self.data {
            if spec.subjects == 0 {
                return Err("data.subjects must be positive".into());
            }
            if !spec.residual_noise_multiplier.is_finite() || spec.residual_noise_multiplier < 0.0 {
                return Err("data.residual_noise_multiplier must be finite and nonnegative".into());
            }
            if spec.identifiability.virtual_subjects < 2 {
                return Err("data.identifiability.virtual_subjects must be at least 2".into());
            }
            if let StartSpec::Perturbation { magnitudes, .. } = &spec.start {
                if magnitudes.is_empty() {
                    return Err("a start perturbation declares at least one magnitude".into());
                }
                if let Some((label, value)) = magnitudes
                    .iter()
                    .find(|(_, value)| !value.is_finite() || **value < 0.0)
                {
                    return Err(format!(
                        "the start perturbation magnitude for {label} must be finite and \
                         nonnegative, not {value}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// The thread counts to run, in order, and the parallelism they are checked against.
    pub fn thread_counts(&self, available: usize) -> Vec<usize> {
        match &self.threads {
            Some(list) => list.clone(),
            None => (1..=available.max(1)).collect(),
        }
    }

    /// The canonical hash of the request document.
    pub fn digest(&self) -> Result<String, mantra_types::MantraError> {
        mantra_data::canonical_hash(self)
    }
}
