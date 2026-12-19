//! Fixed-design posterior studies (issue #383, `docs/experimental-design.md` "Under an analysis
//! prior"): each simulation-estimation replicate's posterior under the analysis prior is sampled
//! by `nuts` (`BayesianJointContinuous`), from the replicate's MAP where its fit returned one, on
//! a seed derived from the declared one and the replicate. Its ledger records the sample's own
//! qualification (R-hat, bulk and tail ESS, divergences, failed transitions); only a qualified
//! sample is scored, and a sample that failed or is not qualified stays in every denominator.

use mantra_data::SegmentedPopulation;
use mantra_fit::posterior_sampling::{fit_posterior_sampling, PosteriorSampleResult};
use mantra_fit::{FitConfig, OptimizerKind, PosteriorSamplingPolicy};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One replicate's posterior sample, as the study keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PosteriorSampleLedger {
    /// The sampler's seed for this replicate.
    pub seed: u64,
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    /// Over the population coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_r_hat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ess_bulk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ess_tail: Option<f64>,
    /// The largest Monte Carlo standard error of a coordinate's posterior mean, in chart units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mcse_mean: Option<f64>,
    pub divergences: usize,
    pub failed_transitions: usize,
    pub saturations: usize,
    pub retained_draws: usize,
    /// Why there is no sample: the sampler's own error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The posterior study over one design's replicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PosteriorStudySummary {
    pub sampler: String,
    pub objective: String,
    pub requested: usize,
    pub qualified: usize,
    pub not_qualified: usize,
    /// Replicates with no sample: the simulation failed, or the sampler returned an error.
    pub failed: usize,
    pub divergences: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_max_r_hat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_min_ess_bulk: Option<f64>,
}

/// The posterior read by a decision on a sampled study, by name.
pub const SAMPLED_POSTERIOR_APPROXIMATION: &str =
    "BayesianJointContinuous draws by nuts, qualified samples only";

/// The replicate's sampler seed: derived from the declared seed, the run and the replicate, so a
/// replicate's chains are its own in every design and at every thread count.
pub(crate) fn replicate_seed(declared: u64, run_id: Option<&str>, replicate: usize) -> u64 {
    let key = mantra_engine::derive_stream_seed(
        declared,
        run_id,
        replicate,
        "__posterior_study__",
        "nuts",
    );
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&key[..8]);
    u64::from_le_bytes(bytes)
}

/// Samples one replicate's posterior, starting from `start`.
pub(crate) fn sample_replicate(
    rules: &PosteriorSamplingPolicy,
    prior: &mantra_fit::population_prior::PopulationPriorDocument,
    start: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    run_id: Option<&str>,
    replicate: usize,
) -> (PosteriorSampleLedger, Option<PosteriorSampleResult>) {
    let seed = replicate_seed(rules.seed, run_id, replicate);
    let config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(prior.clone())),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed,
            ..rules.clone()
        }),
        ..FitConfig::default()
    };
    match fit_posterior_sampling(OptimizerKind::Nuts, start, population, policy, &config) {
        Ok(result) => (ledger_of(&result, seed), Some(result)),
        Err(error) => (
            PosteriorSampleLedger {
                seed,
                qualified: false,
                reasons: Vec::new(),
                max_r_hat: None,
                min_ess_bulk: None,
                min_ess_tail: None,
                max_mcse_mean: None,
                divergences: 0,
                failed_transitions: 0,
                saturations: 0,
                retained_draws: 0,
                error: Some(error.to_string()),
            },
            None,
        ),
    }
}

fn ledger_of(result: &PosteriorSampleResult, seed: u64) -> PosteriorSampleLedger {
    let fold = |values: Vec<Option<f64>>, max: bool| -> Option<f64> {
        let values: Option<Vec<f64>> = values.into_iter().collect();
        values?
            .into_iter()
            .reduce(|a, b| if max { a.max(b) } else { a.min(b) })
    };
    let c = &result.coordinates;
    PosteriorSampleLedger {
        seed,
        qualified: result.qualification.qualified,
        reasons: result.qualification.reasons.clone(),
        max_r_hat: fold(c.iter().map(|s| s.r_hat).collect(), true),
        min_ess_bulk: fold(c.iter().map(|s| s.ess_bulk).collect(), false),
        min_ess_tail: fold(c.iter().map(|s| s.ess_tail).collect(), false),
        max_mcse_mean: fold(c.iter().map(|s| s.mcse_mean).collect(), true),
        divergences: result.counts.divergences,
        failed_transitions: result.counts.failed_transitions,
        saturations: result.counts.saturations,
        retained_draws: result.counts.chains * result.counts.draws,
        error: None,
    }
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(mantra_types::quantile::quantile_sorted(
        &values,
        0.5,
        mantra_types::quantile::QuantileType::Type7,
    )
    .expect("a non-empty sample"))
}

pub(crate) fn summarize(ledgers: &[Option<PosteriorSampleLedger>]) -> PosteriorStudySummary {
    let sampled: Vec<&PosteriorSampleLedger> = ledgers
        .iter()
        .flatten()
        .filter(|l| l.error.is_none())
        .collect();
    let qualified = sampled.iter().filter(|l| l.qualified).count();
    PosteriorStudySummary {
        sampler: "nuts".into(),
        objective: "BayesianJointContinuous".into(),
        requested: ledgers.len(),
        qualified,
        not_qualified: sampled.len() - qualified,
        failed: ledgers.len() - sampled.len(),
        divergences: sampled.iter().map(|l| l.divergences).sum(),
        median_max_r_hat: median(sampled.iter().filter_map(|l| l.max_r_hat).collect()),
        median_min_ess_bulk: median(sampled.iter().filter_map(|l| l.min_ess_bulk).collect()),
    }
}
