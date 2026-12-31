//! Posterior predictive simulation (issue #304, `docs/posterior-sampling.md`, `mantra simulate
//! --posterior-sample`): each replicate simulates the model at one retained draw of a posterior
//! sample, selected by a declared thinning rule.
//!
//! - `new` subjects: each replicate draws every subject's effects from the draw's Omega, as a
//!   simulation of new subjects with the design's records does
//!   (`simulate_population_stochastic_with_replicate_models`).
//! - `sampled` subjects: each replicate simulates every sampled subject at its own effects in that
//!   draw (the draws must retain them, `retain_latent`), as supplied draws
//!   (`simulate_population_stochastic_with_replicate_draws`).
//!
//! Either way the residual draws are the simulator's keyed streams, so a replicate's records are
//! the same bits at every thread count. The draws are read only under the digest the sample
//! records, and the report names the sample, its qualification and the draw behind each replicate.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::SegmentedPopulation;
use mantra_engine::simulation_draws::{
    DrawsRequest, SimulationDraws, SubjectDraws, SIMULATION_DRAWS_SCHEMA,
};
use mantra_engine::{SimulationConfig, SimulationReport};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::result::{PosteriorDraw, PosteriorSampleResult};
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::geometric_uncertainty::{
    apply_coordinates_of, natural_parameter_descriptors_of, parameter_point_at_of,
};

/// The schema id of a posterior predictive report.
pub const POSTERIOR_PREDICTIVE_REPORT_SCHEMA: &str = "mantra.posterior-predictive/v1alpha1";

/// Whose records a posterior predictive simulation draws (module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictiveSubjects {
    /// Each replicate draws every subject's effects from the draw's Omega.
    #[default]
    New,
    /// Each replicate simulates every sampled subject at its effects in the draw.
    Sampled,
}

impl PredictiveSubjects {
    pub fn name(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Sampled => "sampled",
        }
    }
}

/// Which draws a posterior predictive simulation reads, and whose records it draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPredictiveRequest {
    #[serde(default)]
    pub subjects: PredictiveSubjects,
    /// Every `thin`-th retained draw of each chain, from its first: one replicate each, in chain
    /// order.
    #[serde(default = "one")]
    pub thin: usize,
}

fn one() -> usize {
    1
}

impl Default for PosteriorPredictiveRequest {
    fn default() -> Self {
        Self {
            subjects: PredictiveSubjects::New,
            thin: 1,
        }
    }
}

/// The sample a posterior predictive simulation read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPredictiveSource {
    pub objective: String,
    pub optimizer: String,
    /// Whether the sample met its declared qualification rule, and why not.
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualification_reasons: Vec<String>,
    pub population_prior_digest: String,
    /// The draws artifact's SHA-256, as the sample records it.
    pub draws_sha256: String,
    pub draws_rows: usize,
    pub request: PosteriorPredictiveRequest,
    /// The digest of the stage result read, and its run bundle, where the reader records them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_result_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
}

/// The draw a replicate simulates, and its natural values (in `natural_parameters`' order).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplicateDraw {
    pub replicate: usize,
    pub chain: usize,
    pub draw: usize,
    pub natural: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPredictiveReport {
    pub schema_version: String,
    pub source: PosteriorPredictiveSource,
    /// Every fixed effect, residual parameter and Omega cell each replicate's draw sets.
    pub natural_parameters: Vec<String>,
    pub replicate_draws: Vec<ReplicateDraw>,
    /// One replicate per selected draw.
    pub simulation: SimulationReport,
}

/// Simulates `population` at the draws of `sample` that `request` selects, one replicate each.
/// `plan` is the sampled package compiled with the sample's held request, so its chart is the
/// draws'; `config`'s replicate count is replaced by the number of selected draws.
#[allow(clippy::too_many_arguments)]
pub fn posterior_predictive(
    sample: &PosteriorSampleResult,
    draws: &[PosteriorDraw],
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SimulationConfig,
    request: &PosteriorPredictiveRequest,
    model_hash: &str,
) -> Result<PosteriorPredictiveReport> {
    if request.thin == 0 {
        return Err(MantraError::Validation(
            "a posterior predictive thinning rule reads every `thin`-th draw: thin is at least 1"
                .into(),
        ));
    }
    let bound = crate::dispatch::bind_for_fit(plan, population)?;
    let plan = bound.as_ref();
    let header = &sample.draws_artifact.header;
    let labels = crate::geometric_uncertainty::coordinate_labels_of(plan)?;
    if labels != header.parameters {
        return Err(MantraError::Validation(format!(
            "the posterior draws are of the chart coordinates {:?}, and the model's are {labels:?}: \
             a sample of another model, or under another held request",
            header.parameters
        )));
    }
    let selected: Vec<&PosteriorDraw> = draws
        .iter()
        .filter(|draw| draw.draw % request.thin == 0)
        .collect();
    if selected.is_empty() {
        return Err(MantraError::Validation(
            "the thinning rule selects no posterior draw".into(),
        ));
    }
    let count = selected.len();
    let descriptors = natural_parameter_descriptors_of(plan)?;
    // A plan with occasion, period or group effects was sampled in its single-level form (issue
    // #494) and is simulated in it: one effect per occasion, period or group instance, those of a
    // level all with the draw's one covariance, under the names the retained draws have. Its chart
    // coordinates are the plan's own.
    let form = OccasionReplicas::of(
        plan,
        population,
        policy,
        "a posterior predictive simulation",
    )?;
    let (simulated, population) = match &form {
        Some(form) => (&form.plan, &form.population),
        None => (plan, population),
    };
    let mut models = Vec::with_capacity(count);
    let mut replicate_draws = Vec::with_capacity(count);
    for (replicate, draw) in selected.iter().enumerate() {
        models.push(apply_coordinates_of(simulated, &draw.population)?);
        replicate_draws.push(ReplicateDraw {
            replicate,
            chain: draw.chain,
            draw: draw.draw,
            natural: parameter_point_at_of(plan, &draw.population)?.natural_values,
        });
    }
    let config = SimulationConfig {
        replicates: count,
        ..config.clone()
    };
    let simulation = match request.subjects {
        PredictiveSubjects::New => {
            mantra_engine::simulate_population_stochastic_with_replicate_models(
                &models, population, &config, policy, model_hash,
            )?
        }
        PredictiveSubjects::Sampled if plan.population_mixture.is_some() => {
            return Err(MantraError::Unsupported(
                "a posterior predictive simulation of the sampled subjects reads each one's class \
                 in every draw, and the posterior of a population mixture sums the class out; \
                 simulate new subjects"
                    .into(),
            ))
        }
        PredictiveSubjects::Sampled => {
            let supplied = sampled_effects(simulated, population, header, &selected, &config)?;
            mantra_engine::simulate_population_stochastic_with_replicate_draws(
                &models, &supplied, population, &config, policy, model_hash,
            )?
        }
    };
    Ok(PosteriorPredictiveReport {
        schema_version: POSTERIOR_PREDICTIVE_REPORT_SCHEMA.into(),
        source: PosteriorPredictiveSource {
            objective: sample.objective_name.clone(),
            optimizer: sample.optimizer.clone(),
            qualified: sample.qualified(),
            qualification_reasons: sample.qualification.reasons.clone(),
            population_prior_digest: sample.population_prior.digest.clone(),
            draws_sha256: sample.draws_artifact.sha256.clone(),
            draws_rows: sample.draws_artifact.rows,
            request: request.clone(),
            stage_result_digest: None,
            bundle_id: None,
        },
        natural_parameters: descriptors.into_iter().map(|d| d.parameter).collect(),
        replicate_draws,
        simulation,
    })
}

/// Each selected draw's effects of every sampled subject, as supplied draws.
fn sampled_effects(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    header: &super::result::DrawsHeader,
    selected: &[&PosteriorDraw],
    config: &SimulationConfig,
) -> Result<Vec<DrawsRequest>> {
    if header.effects.is_empty() {
        return Err(MantraError::Validation(
            "a posterior predictive simulation of the sampled subjects reads each subject's \
             effects in every draw, and these draws do not retain them (`retain_latent: true` in \
             the sampling request)"
                .into(),
        ));
    }
    if !config.with_random_effects {
        return Err(MantraError::Validation(
            "a posterior predictive simulation of the sampled subjects simulates each at its drawn \
             effects; simulate new subjects for predictions without random effects"
                .into(),
        ));
    }
    let effects: Vec<String> = plan.eta_ids.iter().map(|id| id.0.clone()).collect();
    if effects != header.effects {
        return Err(MantraError::Validation(format!(
            "the posterior draws retain the effects {:?}, and the model's are {effects:?}",
            header.effects
        )));
    }
    let sampled: BTreeSet<&str> = header.subjects.iter().map(|s| s.0.as_str()).collect();
    let given: BTreeSet<&str> = population
        .subjects
        .iter()
        .map(|s| s.subject.0.as_str())
        .collect();
    if sampled != given {
        let missing: Vec<&&str> = given.difference(&sampled).collect();
        let extra: Vec<&&str> = sampled.difference(&given).collect();
        return Err(MantraError::Validation(format!(
            "a posterior predictive simulation of the sampled subjects runs on the events that \
             were sampled: these events have subjects the sample does not ({missing:?}) and the \
             sample has subjects these events do not ({extra:?})"
        )));
    }
    selected
        .iter()
        .map(|draw| {
            let eta = draw.eta.as_ref().ok_or_else(|| {
                MantraError::Validation(format!(
                    "posterior draw {} of chain {} retains no effects",
                    draw.draw, draw.chain
                ))
            })?;
            if eta.len() != header.subjects.len() {
                return Err(MantraError::Validation(format!(
                    "posterior draw {} of chain {} retains the effects of {} subjects, not {}",
                    draw.draw,
                    draw.chain,
                    eta.len(),
                    header.subjects.len()
                )));
            }
            let subjects = header
                .subjects
                .iter()
                .zip(eta)
                .map(|(subject, values)| {
                    if values.len() != effects.len() {
                        return Err(MantraError::Validation(format!(
                            "posterior draw {} of chain {}: subject {} has {} effects, not {}",
                            draw.draw,
                            draw.chain,
                            subject.0,
                            values.len(),
                            effects.len()
                        )));
                    }
                    Ok(SubjectDraws {
                        subject: subject.0.clone(),
                        random_effects: effects
                            .iter()
                            .cloned()
                            .zip(values.iter().copied())
                            .collect::<BTreeMap<_, _>>(),
                        residuals: Vec::new(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(DrawsRequest {
                guard_reads: Default::default(),
                supplied: Some(SimulationDraws {
                    schema: SIMULATION_DRAWS_SCHEMA.into(),
                    subjects,
                }),
            })
        })
        .collect()
}
