//! The objective-neutral result of one fit stage (issue #305; shared with #180 and #307).
//!
//! A [`StageResult`] is a common [`StageHeader`] over the stage's own payload: a marginal fit's
//! [`FitResult`] unchanged, or a first-order recovery fit's [`FirstOrderFitResult`]. The header
//! states what a later stage or a reader needs whatever the objective: the fitted model, which
//! objective and optimizer produced it, which coordinates were free, whether it converged and why
//! it stopped, whether its point is a finite seed, its standing under its own objective, its
//! boundary diagnostics and its cost. It is derived from the payload, never written beside it, and
//! a header read back is checked against its payload. Nothing in it is a conditional mode, a
//! Laplace diagnostic or an uncertainty the stage did not compute; `latent_seed` is for a stage
//! that does compute one (#307's conditional-moment stage), and a first-order stage never sets it.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    FirstOrderFitResult, FitConfig, FitResult, IterativeTwoStageFitResult, ObjectiveSupport,
    OptimizerKind, PopulationObjective,
};

/// The schema of a serialized [`StageResult`].
pub const STAGE_RESULT_SCHEMA: &str = "mantra.stage-result/v1alpha1";

/// Where the stage's objective left the population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageStanding {
    /// The stage's objective at its reported point, under that objective only: never compared
    /// with another stage's.
    pub objective: f64,
    pub total_subjects: usize,
    pub failed_subjects: usize,
}

/// What the stage cost. `wall_seconds` is a measurement, not a result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageCost {
    pub iterations: usize,
    /// Objective evaluations: the first-order episode's own count, or a marginal fit's
    /// population-objective evaluations (`EvalCounts::objective` over its trace).
    pub objective_evaluations: u64,
    /// Gradient evaluations of a marginal fit (a first-order evaluation is value, score and
    /// Fisher at once, counted under `objective_evaluations`).
    pub gradient_evaluations: u64,
    pub wall_seconds: f64,
}

/// A whitened latent vector per subject with the exact covariance factor it is whitened by: the
/// hand-over a conditional-moment stage (#307) may make. A destination stage reconverges and
/// verifies it; a first-order stage never sets one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LatentSeed {
    /// `eta = L w`; `prior_whitened` is the only basis.
    pub coordinates: String,
    /// The effects, by stable identity, in the order of `source_covariance_factor`'s rows and of
    /// every subject's vector.
    pub effects: Vec<String>,
    /// The lower factor `L` of the source stage's Omega.
    pub source_covariance_factor: Vec<Vec<f64>>,
    pub subjects: Vec<(SubjectId, Vec<f64>)>,
}

/// The header every stage result has, whatever its objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageHeader {
    pub stage_id: String,
    pub objective_name: String,
    #[serde(default, skip_serializing_if = "PopulationObjective::is_default")]
    pub population_objective: PopulationObjective,
    pub optimizer: String,
    pub metric: String,
    /// The fitted model: the last accepted point.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// The population parameters and covariance blocks the stage moved, and those it held, by
    /// stable identity (a parameter id; `omega(<block>)` for a covariance block).
    pub active: Vec<String>,
    pub held: Vec<String>,
    /// The chart the stage moved them on.
    pub source_chart: String,
    pub converged: bool,
    pub terminal_reason: String,
    /// The reported point is a complete, finite evaluation of the stage's objective, converged or
    /// not: what an explicit continuation policy may start a later stage from.
    pub finite_accepted_point: bool,
    pub standing: StageStanding,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    pub cost: StageCost,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed: Option<LatentSeed>,
}

/// A stage's own result, unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "result", rename_all = "snake_case")]
pub enum StagePayload {
    /// A marginal-integral fit's `FitResult` (a `fit_estimates` document).
    MarginalFit(#[schemars(with = "serde_json::Value")] Box<FitResult>),
    /// A first-order recovery fit.
    FirstOrderGaussian(Box<FirstOrderFitResult>),
    /// An iterative two-stage recovery stage (issue #307).
    IterativeTwoStage(Box<IterativeTwoStageFitResult>),
}

/// One stage's result: its header and its payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageResult {
    pub schema_version: String,
    pub header: StageHeader,
    pub payload: StagePayload,
    /// The records a declared exclusion removed before this stage ran (issue #312,
    /// `--exclude-zero-variance-records`). Omitted when there was none, so such a result is
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_variance_exclusion: Option<mantra_engine::zero_variance::ZeroVarianceExclusion>,
}

fn identities(
    model: &ScientificModel,
    held: Option<&mantra_model::held::HeldParameterRequest>,
) -> (Vec<String>, Vec<String>) {
    use mantra_model::held::HeldTarget;
    let held_targets = held.map(|request| request.held.as_slice()).unwrap_or(&[]);
    let mut held_ids = Vec::new();
    let mut held_blocks = Vec::new();
    for target in held_targets {
        match target {
            HeldTarget::Parameter { id } => held_ids.push(id.0.clone()),
            HeldTarget::RandomEffectGroup { block, effects } => {
                let effects: Vec<&str> = effects.iter().map(|e| e.0.as_str()).collect();
                held_blocks.push((block.0.clone(), effects.join(",")));
            }
        }
    }
    let mut active = Vec::new();
    let mut held_out = Vec::new();
    for parameter in &model.parameters {
        if held_ids.contains(&parameter.id.0) {
            held_out.push(parameter.id.0.clone());
        } else {
            active.push(parameter.id.0.clone());
        }
    }
    for block in &model.random_effects {
        let name = format!("omega({})", block.id.0);
        let held_here: Vec<&(String, String)> = held_blocks
            .iter()
            .filter(|(b, _)| *b == block.id.0)
            .collect();
        if held_here.is_empty() {
            active.push(name);
        } else {
            for (_, effects) in held_here {
                held_out.push(format!("omega({}: {effects})", block.id.0));
            }
        }
    }
    (active, held_out)
}

impl StageResult {
    /// The result of a stage whose payload is `payload`, with its header derived from it.
    pub fn new(stage_id: &str, payload: StagePayload, wall_seconds: f64) -> Self {
        Self {
            schema_version: STAGE_RESULT_SCHEMA.into(),
            zero_variance_exclusion: None,
            header: header_of(stage_id, &payload, wall_seconds),
            payload,
        }
    }

    /// Checks that the header is the one its payload derives (a header is never trusted apart
    /// from what it summarizes) and that the schema is this one.
    pub fn verified(self) -> Result<Self> {
        if self.schema_version != STAGE_RESULT_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a stage result of schema {} is not {STAGE_RESULT_SCHEMA}",
                self.schema_version
            )));
        }
        let derived = header_of(
            &self.header.stage_id,
            &self.payload,
            self.header.cost.wall_seconds,
        );
        // Compared as written: a header of a stage that could not be evaluated has a NaN
        // objective, which is not equal to itself.
        let written = |header: &StageHeader| {
            serde_json::to_value(header).map_err(|e| MantraError::Validation(e.to_string()))
        };
        if written(&derived)? != written(&self.header)? {
            return Err(MantraError::Validation(format!(
                "stage result `{}`: its header is not the one its payload derives",
                self.header.stage_id
            )));
        }
        Ok(self)
    }

    /// The marginal fit this stage is, if it is one.
    pub fn marginal_fit(&self) -> Option<&FitResult> {
        match &self.payload {
            StagePayload::MarginalFit(fit) => Some(fit),
            StagePayload::FirstOrderGaussian(_) | StagePayload::IterativeTwoStage(_) => None,
        }
    }

    /// The first-order recovery fit this stage is, if it is one.
    pub fn first_order(&self) -> Option<&FirstOrderFitResult> {
        match &self.payload {
            StagePayload::FirstOrderGaussian(fit) => Some(fit),
            StagePayload::MarginalFit(_) | StagePayload::IterativeTwoStage(_) => None,
        }
    }

    /// The iterative two-stage stage this is, if it is one.
    pub fn iterative_two_stage(&self) -> Option<&IterativeTwoStageFitResult> {
        match &self.payload {
            StagePayload::IterativeTwoStage(fit) => Some(fit),
            _ => None,
        }
    }
}

/// The objective a stage minimized: its own, or `map(...)` of it under a population prior (issue
/// #202), whose `objective` is the likelihood plus the prior.
fn map_name(
    prior: Option<&crate::population_prior::PopulationPriorRecord>,
    objective_name: &str,
) -> String {
    match prior {
        Some(record) => record.objective.clone(),
        None => objective_name.to_string(),
    }
}

fn header_of(stage_id: &str, payload: &StagePayload, wall_seconds: f64) -> StageHeader {
    match payload {
        StagePayload::MarginalFit(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            let evaluation = &fit.population_evaluation;
            let objective_evaluations =
                fit.iterations.iter().map(|i| i.evaluations.objective).sum();
            let gradient_evaluations = fit.iterations.iter().map(|i| i.evaluations.gradient).sum();
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: map_name(
                    fit.population_prior.as_deref(),
                    &evaluation.objective_name,
                ),
                population_objective: PopulationObjective::MarginalIntegral,
                optimizer: fit.optimizer.clone(),
                metric: fit.metric.clone(),
                model: fit.model.clone(),
                active,
                held,
                source_chart: "the marginal fitters' joint chart (log/identity/square fixed \
                               effects, log residual scales, log-Cholesky covariances)"
                    .into(),
                converged: fit.converged,
                terminal_reason: if fit.stopped_at_noise_floor {
                    "noise_floor"
                } else if fit.converged {
                    "converged"
                } else {
                    "not_converged"
                }
                .into(),
                finite_accepted_point: fit.objective.is_finite(),
                standing: StageStanding {
                    objective: fit.objective,
                    total_subjects: evaluation.total_subjects,
                    failed_subjects: evaluation.failed_subjects,
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: fit.iterations.len(),
                    objective_evaluations,
                    gradient_evaluations,
                    wall_seconds,
                },
                latent_seed: None,
            }
        }
        StagePayload::FirstOrderGaussian(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: map_name(
                    fit.population_prior.as_deref(),
                    &fit.evaluation.declaration.objective_name,
                ),
                // The law the evaluation declares, the prior-moment law by its rule (issue
                // #222), never relabelled as the first-order law.
                population_objective: PopulationObjective::of_law(
                    match fit.evaluation.declaration.moment_rule {
                        Some(rule) => {
                            mantra_information::first_order_gaussian::GaussianLaw::PriorMoment(rule)
                        }
                        None => mantra_information::first_order_gaussian::GaussianLaw::Linearized(
                            fit.evaluation.declaration.linearization,
                        ),
                    },
                    fit.evaluation.declaration.model_fisher_variant,
                ),
                optimizer: fit.optimizer.clone(),
                metric: fit.metric.clone(),
                model: fit.model.clone(),
                active,
                held,
                source_chart: fit.evaluation.layout.chart.clone(),
                converged: fit.converged,
                terminal_reason: fit.stop.name().into(),
                finite_accepted_point: fit.finite_accepted_point,
                standing: StageStanding {
                    objective: fit.objective,
                    total_subjects: fit.evaluation.total_subjects,
                    failed_subjects: fit.evaluation.failures.len(),
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: fit.iterations.len(),
                    objective_evaluations: fit.evaluations as u64,
                    gradient_evaluations: 0,
                    wall_seconds,
                },
                latent_seed: None,
            }
        }
        StagePayload::IterativeTwoStage(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: fit.objective_name.clone(),
                population_objective: PopulationObjective::IterativeTwoStageGaussian,
                optimizer: fit.optimizer.clone(),
                metric: fit.metric.clone(),
                model: fit.model.clone(),
                active,
                held,
                source_chart: "the marginal fitters' joint chart (log/identity/square fixed \
                               effects, log residual scales, log-Cholesky covariances)"
                    .into(),
                converged: fit.converged,
                terminal_reason: fit.stop.name().into(),
                finite_accepted_point: fit.finite_accepted_point,
                // The stage's iterates are scored by its evaluator, `LaplaceContinuous`.
                standing: StageStanding {
                    objective: fit.objective,
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.failures.len(),
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: fit.iterations.len(),
                    objective_evaluations: fit.laplace_evaluations as u64,
                    gradient_evaluations: 0,
                    wall_seconds,
                },
                latent_seed: fit.latent_seed.as_ref().map(|seed| LatentSeed {
                    coordinates: "prior_whitened".into(),
                    effects: seed.effects.clone(),
                    source_covariance_factor: seed.covariance_factor.clone(),
                    subjects: seed.subjects.clone(),
                }),
            }
        }
    }
}

/// Runs one stage: `optimizer` on `config`'s objective from `initial`, and its result with its
/// header. A recovery objective runs its stage's fitter, a marginal one `fit_with_optimizer`;
/// either refuses a request that does not belong to it by name.
pub fn fit_stage(
    stage_id: &str,
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<StageResult> {
    let started = std::time::Instant::now();
    let payload = match optimizer.spec().objective {
        ObjectiveSupport::MarginalIntegral => StagePayload::MarginalFit(Box::new(
            crate::fit_with_optimizer(optimizer, initial, population, policy, config)?,
        )),
        ObjectiveSupport::FirstOrderGaussian => StagePayload::FirstOrderGaussian(Box::new(
            crate::fit_first_order_gaussian(initial, population, policy, config)?,
        )),
        ObjectiveSupport::IterativeTwoStageGaussian => StagePayload::IterativeTwoStage(Box::new(
            crate::fit_iterative_two_stage(initial, population, policy, config)?,
        )),
    };
    Ok(StageResult::new(
        stage_id,
        payload,
        started.elapsed().as_secs_f64(),
    ))
}
