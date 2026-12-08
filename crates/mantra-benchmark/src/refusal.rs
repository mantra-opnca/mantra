//! What a benchmark refuses by name before timing anything (issue #86).

use crate::request::FitBenchmarkRequest;
use mantra_engine::LatentStructure;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One refusal: a stable code and the sentence behind it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Refusal {
    pub code: String,
    pub message: String,
}

impl Refusal {
    pub(crate) fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
        }
    }
}

/// Refusals of the declared fit: the benchmark times an attempted outer iteration, so a fit whose
/// unit of progress is a generation, an EM cycle or a stage is named and refused, never timed as
/// if it were one.
pub fn refusals(request: &FitBenchmarkRequest, structure: LatentStructure) -> Vec<Refusal> {
    let fit = &request.fit;
    let optimizer = fit.optimizer;
    let config = &fit.config;
    let mut refused = Vec::new();
    if optimizer == mantra_fit::OptimizerKind::GroupLasso || config.group_lasso.is_some() {
        refused.push(Refusal::new(
            "unsupported_penalized_fit",
            format!(
                "{} takes proximal Newton steps on a penalized objective, which the probe's \
                 attempted-iteration timer does not observe",
                optimizer.name()
            ),
        ));
    }
    if optimizer.is_population_search() || config.global_search.is_some() {
        refused.push(Refusal::new(
            "unsupported_population_search",
            format!(
                "{} is a population search whose iteration is a generation or a start, not an \
                 attempted outer optimizer iteration",
                optimizer.name()
            ),
        ));
    }
    if !optimizer.fits_marginal_objective() {
        refused.push(Refusal::new(
            "unsupported_recovery_stage",
            format!(
                "{} runs a recovery stage whose iteration is an EM cycle or a first-order step, \
                 not an attempted outer iteration of a marginal fit",
                optimizer.name()
            ),
        ));
    }
    if !config.population_objective.is_default() {
        refused.push(Refusal::new(
            "unsupported_population_objective",
            format!(
                "the population objective {} is a recovery objective; the benchmark times \
                 marginal fits",
                config.population_objective.name(config)
            ),
        ));
    }
    if config.saddle_audit.policy != mantra_fit::SaddlePolicy::Off {
        refused.push(Refusal::new(
            "unsupported_saddle_audit",
            "a saddle audit adds audit work and episodes between attempted iterations; its time \
             would be attributed to no attempt",
        ));
    }
    if config.latent_start.is_some() {
        refused.push(Refusal::new(
            "unsupported_latent_start",
            "a latent seed carries conditional modes into the fit; every arm starts afresh",
        ));
    }
    if !fit.latent_structure.is_default() && structure == LatentStructure::SingleLevel {
        refused.push(Refusal::new(
            "latent_structure_settings_on_single_level",
            "latent_structure settings are read only by a structured fit",
        ));
    }
    refused
}
