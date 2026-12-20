//! Fixed-design posterior studies (issue #383, `docs/experimental-design.md` "Under an analysis
//! prior"): each simulation-estimation replicate's posterior under the analysis prior is sampled
//! by the declared sampler, `nuts` or `metropolis-gibbs` (`BayesianJointContinuous`), from the
//! replicate's MAP where its fit returned one, on a seed derived from the declared one, the
//! sampler and the replicate. Its ledger records the sample's own qualification (R-hat, bulk and
//! tail ESS, divergences, failed transitions); only a qualified sample is scored, and a sample
//! that failed or is not qualified stays in every denominator.

use mantra_data::SegmentedPopulation;
use mantra_fit::posterior_sampling::{
    fit_posterior_sampling, PosteriorSampleResult, POSTERIOR_SAMPLING_OBJECTIVE,
};
use mantra_fit::{FitConfig, PosteriorSamplingPolicy};

use super::request::PosteriorSampler;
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

/// The posterior read by a decision on a study sampled by `nuts`, by name.
pub const SAMPLED_POSTERIOR_APPROXIMATION: &str =
    "BayesianJointContinuous draws by nuts, qualified samples only";

/// The posterior read by a decision on a study sampled by `metropolis-gibbs`, by name.
pub const SAMPLED_POSTERIOR_APPROXIMATION_METROPOLIS_GIBBS: &str =
    "BayesianJointContinuous draws by metropolis-gibbs, qualified samples only";

/// The posterior a decision reads on a study sampled by `sampler`.
pub fn sampled_posterior_approximation(sampler: PosteriorSampler) -> &'static str {
    match sampler {
        PosteriorSampler::Nuts => SAMPLED_POSTERIOR_APPROXIMATION,
        PosteriorSampler::MetropolisGibbs => SAMPLED_POSTERIOR_APPROXIMATION_METROPOLIS_GIBBS,
    }
}

/// The replicate's sampler seed: derived from the declared seed, the run, the replicate and the
/// sampler, so a replicate's chains are its own in every design and at every thread count, and
/// the two samplers never share a stream.
pub(crate) fn replicate_seed(
    declared: u64,
    run_id: Option<&str>,
    replicate: usize,
    sampler: PosteriorSampler,
) -> u64 {
    let key = mantra_engine::derive_stream_seed(
        declared,
        run_id,
        replicate,
        "__posterior_study__",
        sampler.name(),
    );
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&key[..8]);
    u64::from_le_bytes(bytes)
}

/// Samples one replicate's posterior with `sampler`, starting from `start`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_replicate(
    sampler: PosteriorSampler,
    rules: &PosteriorSamplingPolicy,
    prior: &mantra_fit::population_prior::PopulationPriorDocument,
    start: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    run_id: Option<&str>,
    replicate: usize,
) -> (PosteriorSampleLedger, Option<PosteriorSampleResult>) {
    let seed = replicate_seed(rules.seed, run_id, replicate, sampler);
    let config = FitConfig {
        population_objective: mantra_fit::PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(prior.clone())),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed,
            ..rules.clone()
        }),
        ..FitConfig::default()
    };
    match fit_posterior_sampling(sampler.optimizer(), start, population, policy, &config) {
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
    Some(
        mantra_types::quantile::quantile_sorted(
            &values,
            0.5,
            mantra_types::quantile::QuantileType::Type7,
        )
        .expect("a non-empty sample"),
    )
}

pub(crate) fn summarize(
    sampler: PosteriorSampler,
    ledgers: &[Option<PosteriorSampleLedger>],
) -> PosteriorStudySummary {
    let sampled: Vec<&PosteriorSampleLedger> = ledgers
        .iter()
        .flatten()
        .filter(|l| l.error.is_none())
        .collect();
    let qualified = sampled.iter().filter(|l| l.qualified).count();
    PosteriorStudySummary {
        sampler: sampler.name().into(),
        objective: POSTERIOR_SAMPLING_OBJECTIVE.into(),
        requested: ledgers.len(),
        qualified,
        not_qualified: sampled.len() - qualified,
        failed: ledgers.len() - sampled.len(),
        divergences: sampled.iter().map(|l| l.divergences).sum(),
        median_max_r_hat: median(sampled.iter().filter_map(|l| l.max_r_hat).collect()),
        median_min_ess_bulk: median(sampled.iter().filter_map(|l| l.min_ess_bulk).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::ModelPackage;
    use serde_json::json;

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(format!(
            "{}/../../validation/design_criteria/fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    }

    /// A sampler that refuses its rules leaves the replicate a failed sample with the sampler's
    /// own error, on the replicate's derived seed, never a qualified ledger with no draws.
    #[test]
    fn a_refused_sample_is_a_failed_ledger_with_the_samplers_error() {
        let package: ModelPackage =
            serde_json::from_str(&fixture("oral_combined.model.json")).unwrap();
        let start = package.compile().unwrap();
        let template: mantra_data::CanonicalEventDocument =
            serde_json::from_str(&fixture("oral_four.events.json")).unwrap();
        let population = mantra_data::compile_event_document(&template).unwrap();
        let prior = serde_json::from_value(json!({
            "schema_version": "mantra.population-prior/v1alpha1", "factors": [
            {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": 1.386, "dispersion": {"sd": 0.1}}}]}))
        .unwrap();
        let rules = PosteriorSamplingPolicy {
            chains: 0,
            ..PosteriorSamplingPolicy::default()
        };
        let (ledger, sample) = sample_replicate(
            PosteriorSampler::Nuts,
            &rules,
            &prior,
            &start,
            &population,
            &RuntimePolicy::default(),
            Some("run"),
            3,
        );
        assert!(sample.is_none());
        assert_eq!(
            ledger.seed,
            replicate_seed(rules.seed, Some("run"), 3, PosteriorSampler::Nuts)
        );
        assert!(!ledger.qualified);
        assert_eq!(ledger.retained_draws, 0);
        assert_eq!(ledger.max_r_hat, None);
        let error = ledger.error.as_deref().unwrap();
        assert!(
            error.contains("posterior_sampling.chains must be at least one"),
            "{error}"
        );
        // A failed sample is counted as failed, and a study with no sample has no medians.
        let summary = summarize(PosteriorSampler::Nuts, &[Some(ledger), None]);
        assert_eq!(
            (
                summary.requested,
                summary.qualified,
                summary.not_qualified,
                summary.failed
            ),
            (2, 0, 0, 2)
        );
        assert_eq!(summary.median_max_r_hat, None);
        assert_eq!(summary.median_min_ess_bulk, None);
        assert_eq!(summary.sampler, "nuts");
    }
}
