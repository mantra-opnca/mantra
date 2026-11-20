//! Simulation from a support distribution (issue #304, `docs/nonparametric.md`, `mantra simulate
//! --support-distribution`): each replicate gives every subject of the design one support point,
//! drawn by its weight on a stream keyed by `(seed, "npag/v1/simulate", replicate, subject,
//! "support_point")` through the same inverse-CDF draw a mixture's class takes
//! (`mantra_engine::simulate::inverse_cdf_index`), and simulates the subject at that point's
//! effects with the simulator's own residual streams. No kernel-smoothed version is offered: it
//! would be another distribution. The report names each replicate's points.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::simulation_draws::{
    DrawsRequest, SimulationDraws, SubjectDraws, SIMULATION_DRAWS_SCHEMA,
};
use mantra_engine::{KeyedRng, SimulationConfig, SimulationReport};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::result::SupportDistributionResult;

/// The schema id of a support predictive report.
pub const SUPPORT_PREDICTIVE_REPORT_SCHEMA: &str = "mantra.support-predictive/v1alpha1";

/// The support distribution a simulation read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportPredictiveSource {
    pub objective: String,
    pub optimizer: String,
    /// Whether every stop of the stage was its own convergence.
    pub completed: bool,
    pub log_likelihood: f64,
    pub support_points: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_result_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportPredictiveReport {
    pub schema_version: String,
    pub source: SupportPredictiveSource,
    /// Per replicate, each design subject's support point id, in the design's subject order.
    pub replicate_points: Vec<Vec<usize>>,
    pub simulation: SimulationReport,
}

/// Simulates new subjects with `population`'s design from `fit`'s support, `config.replicates`
/// replicates. `plan` is the package compiled at the fit's shared parameters (its `model`).
pub fn support_predictive(
    fit: &SupportDistributionResult,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SimulationConfig,
    model_hash: &str,
) -> Result<SupportPredictiveReport> {
    let effects: Vec<String> = plan.eta_ids.iter().map(|id| id.0.clone()).collect();
    if effects != fit.effects {
        return Err(MantraError::Validation(format!(
            "the support is over the effects {:?}, and the model's are {effects:?}: a support \
             distribution of another model",
            fit.effects
        )));
    }
    if !config.with_random_effects {
        return Err(MantraError::Validation(
            "a simulation from a support distribution draws every subject's effects from the \
             support; simulate the model itself for predictions without random effects"
                .into(),
        ));
    }
    if fit.support.is_empty() {
        return Err(MantraError::Validation(
            "the support distribution has no support point".into(),
        ));
    }
    let weights: Vec<f64> = fit.support.iter().map(|p| p.weight).collect();
    let replicates = config.replicates.max(1);
    let mut replicate_points = Vec::with_capacity(replicates);
    let mut requests = Vec::with_capacity(replicates);
    for replicate in 0..replicates {
        let mut points = Vec::with_capacity(population.subjects.len());
        let subjects = population
            .subjects
            .iter()
            .map(|subject| {
                let mut rng = KeyedRng::new(
                    config.seed,
                    Some("npag/v1/simulate"),
                    replicate,
                    &subject.subject.0,
                    "support_point",
                );
                let k = mantra_engine::simulate::inverse_cdf_index(&weights, rng.sample_uniform());
                let point = &fit.support[k];
                points.push(point.id);
                SubjectDraws {
                    subject: subject.subject.0.clone(),
                    random_effects: effects
                        .iter()
                        .cloned()
                        .zip(point.eta.iter().copied())
                        .collect::<BTreeMap<_, _>>(),
                    residuals: Vec::new(),
                }
            })
            .collect();
        replicate_points.push(points);
        requests.push(DrawsRequest {
            guard_reads: Default::default(),
            supplied: Some(SimulationDraws {
                schema: SIMULATION_DRAWS_SCHEMA.into(),
                subjects,
            }),
        });
    }
    let config = SimulationConfig {
        replicates,
        ..config.clone()
    };
    let simulation = mantra_engine::simulate_population_stochastic_with_replicate_draws(
        std::slice::from_ref(plan),
        &requests,
        population,
        &config,
        policy,
        model_hash,
    )?;
    Ok(SupportPredictiveReport {
        schema_version: SUPPORT_PREDICTIVE_REPORT_SCHEMA.into(),
        source: SupportPredictiveSource {
            objective: fit.objective_name.clone(),
            optimizer: fit.optimizer.clone(),
            completed: fit.completed(),
            log_likelihood: fit.log_likelihood,
            support_points: fit.support.len(),
            stage_result_digest: None,
            bundle_id: None,
        },
        replicate_points,
        simulation,
    })
}
