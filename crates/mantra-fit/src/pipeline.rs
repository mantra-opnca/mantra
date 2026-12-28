//! Ordered heterogeneous fit stages (issue #180's staged pipeline, first chain issue #305's
//! `FirstOrderGaussianContinuous / full-fisher-rao-trust-region -> LaplaceContinuous / rtr`).
//!
//! A [`PipelineRequest`] is an analysis request, never model grammar: an ordered list of stages,
//! each with its optimizer and `FitConfig` (objective, metric, budget, stopping), the stage it
//! starts from, its failure and continuation policies, and its transfer policy. A stage that starts
//! from another receives exactly what the shared estimate transfer
//! (`mantra_model::estimate_transfer`) writes from the source stage's fitted model into the
//! original package: population parameters and covariance cells by stable identity on the
//! declared scale. The destination recompiles that package and starts a fresh fit; every piece of
//! source-stage state — metric factors, repairs, spectra, radii, quasi-Newton history, stopping
//! state, failure exclusions, uncertainty, audits — is discarded, and the record says so. A
//! first-order stage hands over no conditional modes; a stage that carries a latent seed (#307)
//! has it discarded here until a destination can reconverge and verify it.
//!
//! Every stage stays in the result whatever happened to it, and only a final marginal-integral
//! stage meeting its own convergence rule is the authoritative fit.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_model::estimate_transfer::{
    transfer_estimates, EstimateTransferError, EstimateTransferRequest, ParameterTransfer,
    TransferSourceStatus,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::any_fit::LatentStructureSettings;
use crate::stage::{fit_stage_with, LatentSeed, StageCost, StageResult};
use crate::{FitConfig, OptimizerKind};
use mantra_engine::LatentStructure;

pub const FIT_PIPELINE_REQUEST_SCHEMA: &str = "mantra.fit-pipeline-request/v1alpha1";
pub const FIT_PIPELINE_RESULT_SCHEMA: &str = "mantra.fit-pipeline-result/v1alpha1";

/// What a stage does when it fails (an error, or no seed its successor may start from).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageFailurePolicy {
    /// The pipeline stops: every later stage is not run.
    #[default]
    Stop,
    /// The pipeline goes on at the named later stage; the stages between are not run.
    Fallback { stage: String },
}

/// Whether a later stage may start from this stage's point when it did not converge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContinuationPolicy {
    /// Only a converged stage is a start.
    #[default]
    RequireConverged,
    /// A stage whose last accepted point is a complete finite evaluation is a start, converged
    /// or not; the transfer record says it continued from an unconverged source.
    AllowFiniteSeed,
}

/// One declared stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageRequest {
    pub id: String,
    pub optimizer: OptimizerKind,
    /// The stage's fit configuration (objective, metric, budget, stopping); a field left out
    /// takes its default.
    #[serde(default)]
    #[schemars(with = "serde_json::Value")]
    pub config: FitConfig,
    /// The stage whose fitted model this one starts from; none starts from the package.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    #[serde(default)]
    pub on_failure: StageFailurePolicy,
    /// Whether a later stage may start from this one unconverged.
    #[serde(default)]
    pub continuation: ContinuationPolicy,
    /// How the source stage's estimates are written into this stage's start.
    #[serde(default)]
    pub transfer: EstimateTransferRequest,
    /// What the stage does with a latent seed its source hands over (issue #307).
    #[serde(default, skip_serializing_if = "LatentSeedPolicy::is_default")]
    pub latent_seed: LatentSeedPolicy,
    /// The structured fitter's own settings, for a marginal stage on an occasion- or group-level
    /// plan (issue #315): the occasion inner treatment and metric density, the log-determinant
    /// step. Refused by name on a plan or a stage that does not read them.
    #[serde(default, skip_serializing_if = "LatentStructureSettings::is_default")]
    pub latent_structure: LatentStructureSettings,
}

/// An ordered list of stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineRequest {
    pub schema_version: String,
    pub stages: Vec<StageRequest>,
}

impl PipelineRequest {
    /// Refuses a request whose stages cannot run as declared, before any of them runs.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != FIT_PIPELINE_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a fit pipeline request is {FIT_PIPELINE_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        if self.stages.is_empty() {
            return Err(MantraError::Validation(
                "a fit pipeline request declares no stage".into(),
            ));
        }
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for (index, stage) in self.stages.iter().enumerate() {
            if stage.id.trim().is_empty() || seen.insert(&stage.id, index).is_some() {
                return Err(MantraError::Validation(format!(
                    "stage ids must be unique and not empty: `{}`",
                    stage.id
                )));
            }
            if let Some(from) = &stage.from {
                if !seen.contains_key(from.as_str()) || from == &stage.id {
                    return Err(MantraError::Validation(format!(
                        "stage `{}` starts from `{from}`, which is not an earlier stage",
                        stage.id
                    )));
                }
            }
            crate::first_order::validate_population_objective(stage.optimizer, &stage.config)?;
        }
        // One pipeline estimates one posterior (issue #202): a stage may declare no population
        // prior (it is then a start for the next), but two stages that declare one declare the
        // same.
        let mut declared: Option<(&str, String)> = None;
        for stage in &self.stages {
            if let Some(document) = &stage.config.population_prior {
                let digest = document.digest()?;
                match &declared {
                    Some((first, seen)) if *seen != digest => {
                        return Err(MantraError::Validation(format!(
                            "stages `{first}` and `{}` declare different population priors \
                             (sha256 {seen} and {digest}); a pipeline estimates one posterior",
                            stage.id
                        )))
                    }
                    Some(_) => {}
                    None => declared = Some((&stage.id, digest)),
                }
            }
        }
        for (index, stage) in self.stages.iter().enumerate() {
            if let StageFailurePolicy::Fallback { stage: target } = &stage.on_failure {
                match seen.get(target.as_str()) {
                    Some(&at) if at > index => {}
                    _ => {
                        return Err(MantraError::Validation(format!(
                            "stage `{}` falls back to `{target}`, which is not a later stage",
                            stage.id
                        )))
                    }
                }
            }
        }
        Ok(())
    }

    /// Refuses, before any stage runs, a stage that is not defined for a plan of `structure`
    /// (issue #315), naming the stage, the structure and why.
    pub fn validate_for(&self, structure: LatentStructure) -> Result<()> {
        if structure == LatentStructure::SegmentedOccasion {
            return Err(MantraError::Unsupported(
                "fit-pipeline does not run a plan with an inferred occasion process: its one fit \
                 is `mantra fit --segmentation-request` (issue #293)"
                    .into(),
            ));
        }
        for stage in &self.stages {
            validate_stage_for(
                &stage.id,
                stage.optimizer,
                &stage.config,
                &stage.latent_structure,
                structure,
            )?;
        }
        Ok(())
    }
}

/// Whether one stage is defined for a plan of `structure` (issue #315). A marginal stage runs the
/// structure's own fitter, which `rtr` names on every structure; a recovery stage runs where its
/// law is defined: the first-order Gaussian law at `eta = 0` on single-level and occasion-level
/// plans, every other recovery law on single-level plans only (the iterative two-stage E-step
/// reads a single-level conditional covariance, and its M-step has no occasion or group
/// covariance update; `docs/fit-pipeline.md`). The structured settings are read only by a
/// marginal stage on a structured plan.
pub fn validate_stage_for(
    stage_id: &str,
    optimizer: OptimizerKind,
    config: &FitConfig,
    settings: &LatentStructureSettings,
    structure: LatentStructure,
) -> Result<()> {
    if !optimizer.spec().latent_structures.contains(&structure) {
        let defined: Vec<&str> = optimizer
            .spec()
            .latent_structures
            .iter()
            .map(|s| s.name())
            .collect();
        let why = match optimizer.spec().objective {
            crate::ObjectiveSupport::MarginalIntegral => {
                "rtr fits every latent structure with that structure's trust-region fitter".into()
            }
            crate::ObjectiveSupport::FirstOrderGaussian => format!(
                "the first-order Gaussian law is defined for {} plans",
                defined.join(" and ")
            ),
            crate::ObjectiveSupport::IterativeTwoStageGaussian => {
                "the iterative two-stage stage's moments are sums over independent subjects, and \
                 the subjects of a group are independent only given the group's effects"
                    .to_string()
            }
            crate::ObjectiveSupport::ImportanceSamplingContinuous => {
                "the importance-sampling evaluation estimates one integral per subject, and a \
                 group's likelihood is one integral over all of its subjects"
                    .to_string()
            }
            crate::ObjectiveSupport::StochasticApproximationEm => {
                "the SAEM reference stage samples each subject's conditional distribution on its \
                 own, and the subjects of a group are independent only given the group's effects"
                    .to_string()
            }
            crate::ObjectiveSupport::ImportanceSamplingEm => {
                "the importance-sampling EM stage samples each subject's conditional \
                 distribution on its own, and the subjects of a group are independent only given \
                 the group's effects"
                    .to_string()
            }
            crate::ObjectiveSupport::GaussianVariationalBound => {
                "the variational stage's posteriors are over the single-level random effects"
                    .to_string()
            }
            crate::ObjectiveSupport::BayesianJointContinuous => {
                "the posterior samplers' target is the single-level joint posterior".to_string()
            }
            crate::ObjectiveSupport::DiscreteMixingContinuous => {
                "NPAG's support lives in the single-level random effects".to_string()
            }
        };
        return Err(MantraError::Unsupported(format!(
            "stage `{stage_id}`: {} is not defined for {} plans: {why} (issue #315)",
            optimizer.name(),
            structure.name()
        )));
    }
    if !settings.is_default()
        && (structure == LatentStructure::SingleLevel || !optimizer.fits_marginal_objective())
    {
        return Err(MantraError::Validation(format!(
            "stage `{stage_id}`: its latent_structure settings are read only by a marginal stage \
             on an occasion- or group-level plan; this stage is {} on a {} plan (issue #315)",
            optimizer.name(),
            structure.name()
        )));
    }
    crate::first_order::validate_population_objective_for(optimizer, config, structure)
}

/// What the hand-over into a stage wrote and discarded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransferRecord {
    pub source_stage: String,
    pub destination_stage: String,
    /// The project attempts of the two stages, when the pipeline ran as attempts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_attempt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination_attempt: Option<String>,
    pub source_chart: String,
    /// The destination starts from the package's declared scale: `declared`.
    pub destination_chart: String,
    /// What was copied, renamed, kept declared and left unmatched, and the source's standing.
    pub transfer: ParameterTransfer,
    pub held: Vec<String>,
    pub continued_from_unconverged: bool,
    /// The source state not carried over.
    pub discarded: Vec<String>,
    /// `none` (the source carried no latent seed), `seeded` (its modes start the destination's
    /// searches) or `discarded`.
    pub latent_seed: String,
    /// Why a seed was discarded, or what it seeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_seed_note: Option<String>,
}

/// What a stage does with a latent seed its source hands over (issue #307).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LatentSeedPolicy {
    /// Start every subject's first mode search from the source's mode; every search still runs.
    #[default]
    Use,
    Discard,
}

impl LatentSeedPolicy {
    pub fn is_default(&self) -> bool {
        *self == Self::Use
    }
}

/// Conditional modes in latent units, by subject, ordered as the destination plan's effects.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentStart {
    pub modes: Vec<(mantra_types::SubjectId, Vec<f64>)>,
}

/// Whether `optimizer` starts its fit from conditional modes (through the shared run context).
pub fn starts_from_modes(optimizer: OptimizerKind) -> bool {
    matches!(
        optimizer,
        OptimizerKind::NaturalGradient
            | OptimizerKind::Fisher
            | OptimizerKind::Euclidean
            | OptimizerKind::Bfgs
            | OptimizerKind::Lbfgs
            | OptimizerKind::Rbfgs
            | OptimizerKind::Rtr
            | OptimizerKind::IterativeTwoStage
            | OptimizerKind::Saem
            | OptimizerKind::ImportanceSampling
            | OptimizerKind::ImportanceEm
            | OptimizerKind::Variational
    )
}

/// The destination's start from a source's latent seed: each subject's `eta = L z` in the
/// source's effects, renamed by `mappings` and placed in `plan`'s effect order. Refused, with why,
/// where the seed is not in the whitened basis or its effects are not exactly the plan's.
pub fn latent_start_of(
    seed: &LatentSeed,
    plan: &ExecutableModelPlan,
    mappings: &std::collections::BTreeMap<String, String>,
) -> std::result::Result<LatentStart, String> {
    if seed.coordinates != "prior_whitened" {
        return Err(format!(
            "the seed is in `{}` coordinates, not prior_whitened",
            seed.coordinates
        ));
    }
    let q = seed.effects.len();
    if seed.source_covariance_factor.len() != q {
        return Err("the seed's factor does not match its effects".into());
    }
    let renamed: Vec<String> = seed
        .effects
        .iter()
        .map(|e| mappings.get(e).cloned().unwrap_or_else(|| e.clone()))
        .collect();
    let target: Vec<String> = plan.eta_ids.iter().map(|e| e.0.clone()).collect();
    let mut order = Vec::with_capacity(target.len());
    for effect in &target {
        match renamed.iter().position(|e| e == effect) {
            Some(position) => order.push(position),
            None => {
                return Err(format!(
                    "the destination's effect {effect} has no mode in the seed"
                ))
            }
        }
    }
    if target.len() != q {
        return Err(format!(
            "the seed holds {q} effects and the destination {}",
            target.len()
        ));
    }
    let lower = &seed.source_covariance_factor;
    let mut modes = Vec::with_capacity(seed.subjects.len());
    for (subject, z) in &seed.subjects {
        if z.len() != q {
            return Err(format!(
                "subject {}'s seed has the wrong dimension",
                subject.0
            ));
        }
        let eta: Vec<f64> = (0..q)
            .map(|i| (0..=i).map(|k| lower[i][k] * z[k]).sum())
            .collect();
        if !eta.iter().all(|v| v.is_finite()) {
            return Err(format!("subject {}'s seed is not finite", subject.0));
        }
        modes.push((subject.clone(), order.iter().map(|&p| eta[p]).collect()));
    }
    Ok(LatentStart { modes })
}

/// What became of one declared stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StageOutcome {
    Ran {
        result: Box<StageResult>,
    },
    /// The stage was attempted and failed before it had a result (refused, or its fit errored).
    Failed {
        message: String,
        cost: StageCost,
    },
    NotRun {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineStage {
    pub stage_id: String,
    pub outcome: StageOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_in: Option<TransferRecord>,
    /// The stage ran and its result is a start for a later stage under its continuation policy.
    pub seed_available: bool,
}

/// A pipeline's every stage, its denominators and its authoritative fit, if any.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineResult {
    pub schema_version: String,
    pub stages: Vec<PipelineStage>,
    /// The final marginal-integral stage that ran and met its own convergence rule; none
    /// otherwise. A first-order stage is never authoritative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authoritative_stage: Option<String>,
    pub planned: usize,
    pub ran: usize,
    pub failed: usize,
    pub not_run: usize,
    pub total_wall_seconds: f64,
    /// How the pipeline chose the one ODE solver of its every stage (issue #476), where that was
    /// left to it and its stages are fits that may choose one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ode_solver: Option<Box<crate::ode_solver::OdeSolverRecord>>,
}

impl PipelineResult {
    pub fn stage(&self, id: &str) -> Option<&StageResult> {
        self.stages.iter().find_map(|stage| match &stage.outcome {
            StageOutcome::Ran { result } if stage.stage_id == id => Some(result.as_ref()),
            _ => None,
        })
    }
}

/// The source state a hand-over never carries (issue #305).
pub const DISCARDED_AT_HANDOVER: [&str; 11] = [
    "metric_factors",
    "metric_repairs_and_ridges",
    "metric_spectra",
    "trust_radius",
    "gradient_norm",
    "predicted_reduction_state",
    "quasi_newton_history",
    "stopping_and_convergence_state",
    "failure_exclusions",
    "uncertainty",
    "saddle_and_approximation_diagnostics",
];

/// Writes `source`'s fitted model into `package` under `request`: the package a stage starts
/// from. Shared by the in-process pipeline and a project's stage attempts.
pub fn handover_package(
    source: &StageResult,
    package: &ModelPackage,
    request: &EstimateTransferRequest,
) -> Result<(ModelPackage, ParameterTransfer)> {
    let source_model = serde_json::to_value(&source.header.model)
        .map_err(|e| MantraError::Validation(e.to_string()))?;
    let document =
        serde_json::to_value(package).map_err(|e| MantraError::Validation(e.to_string()))?;
    let outcome = transfer_estimates(&source_model, document, request).map_err(|error| {
        MantraError::Validation(match error {
            EstimateTransferError::Invalid(message) => format!(
                "the transfer from stage `{}`: {message}",
                source.header.stage_id
            ),
            EstimateTransferError::NothingTaken => format!(
                "stage `{}` has no value for any parameter of the package; nothing to transfer",
                source.header.stage_id
            ),
        })
    })?;
    let status = TransferSourceStatus {
        execution: "completed".into(),
        scientific_status: None,
        converged: source.header.converged,
        objective: source.header.objective_name.clone(),
        conditional_hessian_flagged: source
            .any_fit()
            .and_then(|fit| {
                fit.conditional_hessian_audit()
                    .map(|a| a.flagged.len() as u64)
            })
            .unwrap_or(0),
        accepted_unconverged: !source.header.converged,
        terminal_reason: Some(source.header.terminal_reason.clone()),
        finite_accepted_point: Some(source.header.finite_accepted_point),
    };
    let record = outcome.record(request, Some(status));
    let package = mantra_model::load_model_package(&outcome.bytes)?.package;
    Ok((package, record))
}

/// Whether `result` is a start for a later stage under `continuation`.
pub fn seed_available(result: &StageResult, continuation: ContinuationPolicy) -> bool {
    result.header.converged
        || (continuation == ContinuationPolicy::AllowFiniteSeed
            && result.header.finite_accepted_point)
}

/// Runs `request`'s stages on `package` over `population`. `compile` turns a package into the
/// plan a stage fits (the caller's held request and covariate binding applied); it is called on
/// the package for a stage that starts from it and on each transferred package.
/// Where checkpoints are installed (`crate::checkpointing`), a stage runs under its own scope of
/// them: a stage that finished is read back whole instead of run again, and one that did not runs
/// with the scope installed, so a stage that checkpoints resumes inside itself. A stage that
/// failed is run again. Without checkpoints, `run` runs as it is.
fn checkpointed_stage(
    stage_id: &str,
    run: impl FnOnce() -> Result<StageResult>,
) -> Result<StageResult> {
    const FINISHED: &str = "stage-result";
    let Some(checkpointing) = crate::checkpointing::Checkpointing::current() else {
        return run();
    };
    let scope = checkpointing.scoped(stage_id)?;
    if let Some(finished) = scope.load::<StageResult>(FINISHED)? {
        return Ok(finished);
    }
    let result = scope.clone().install(run)?;
    scope.write(FINISHED, &result)?;
    Ok(result)
}

/// Runs every stage of `request` in order. Where the policy leaves the ODE solver to the fit
/// (issue #476), the pipeline chooses it once at its own start, for every stage, and a stage that
/// has to give the explicit pair up starts the whole pipeline again on the declared solver.
pub fn run_pipeline(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &PipelineRequest,
    compile: &dyn Fn(&ModelPackage) -> Result<ExecutableModelPlan>,
) -> Result<PipelineResult> {
    let run = |policy: &RuntimePolicy| run_stages(package, population, policy, request, compile);
    if policy.execution.ode_solver != mantra_types::OdeSolverChoice::PerFit {
        return run(policy);
    }
    // A request that is not valid, or a package that does not compile or bind, is refused by the
    // run itself.
    let bound = request.validate().ok().and_then(|()| compile(package).ok());
    let bound = bound
        .as_ref()
        .and_then(|plan| crate::dispatch::bind_for_fit(plan, population).ok());
    let stages_choosing = bound.as_ref().map_or(0, |plan| {
        request
            .stages
            .iter()
            .filter(|stage| {
                crate::ode_solver::may_choose(stage.optimizer, plan, policy, &stage.config)
            })
            .count()
    });
    match bound {
        Some(plan) if stages_choosing == request.stages.len() => {
            let (mut result, record) =
                crate::ode_solver::run_on_one_solver(&plan, population, policy, |policy| {
                    let result = run(policy)?;
                    // A stage that failed on the chosen pair is not the pipeline's answer until it
                    // failed on the declared solver too.
                    let failed = result.stages.iter().find_map(|stage| match &stage.outcome {
                        StageOutcome::Failed { message, .. } => Some((&stage.stage_id, message)),
                        StageOutcome::Ran { .. } | StageOutcome::NotRun { .. } => None,
                    });
                    match failed {
                        Some((stage, message)) if !policy.execution.ode_solver.is_declared() => Err(
                            MantraError::Numerical(format!("stage `{stage}`: {message}")),
                        ),
                        _ => Ok(result),
                    }
                })?;
            result.ode_solver = Some(Box::new(record));
            Ok(result)
        }
        _ => {
            let mut result = run(&crate::ode_solver::on_the_declared_solver(policy))?;
            if stages_choosing > 0 {
                result.ode_solver = Some(Box::new(crate::ode_solver::OdeSolverRecord {
                    solver: mantra_types::OdeSolverChoice::Declared,
                    reason: crate::ode_solver::OdeSolverReason::HeldByTheRequest,
                    detail: Some(
                        "a stage of the pipeline is one whose solver is not left to it".into(),
                    ),
                    probe: None,
                    restart: None,
                }));
            }
            Ok(result)
        }
    }
}

fn run_stages(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &PipelineRequest,
    compile: &dyn Fn(&ModelPackage) -> Result<ExecutableModelPlan>,
) -> Result<PipelineResult> {
    request.validate()?;
    // Every stage runs on the package's own structure, which a transfer never changes; a stage
    // not defined for it is refused before any stage runs (issue #315).
    let plan = compile(package)?;
    let structure = mantra_engine::latent_structure(&plan, "the fit pipeline")?;
    request.validate_for(structure)?;
    // A plan with `model_events` rules: every stage is checked before any runs (issue #326).
    for stage in &request.stages {
        crate::model_events_support::check_model_events_fit(
            stage.optimizer,
            &plan,
            structure,
            &stage.config,
        )
        .map_err(|error| MantraError::Unsupported(format!("stage `{}`: {error}", stage.id)))?;
    }
    let started = std::time::Instant::now();
    let mut stages: Vec<PipelineStage> = Vec::with_capacity(request.stages.len());
    let mut skip_until: Option<String> = None;
    let mut stopped = false;
    for stage in &request.stages {
        if stopped {
            stages.push(not_run(
                stage,
                "an earlier stage failed and its policy stops the pipeline",
            ));
            continue;
        }
        if let Some(target) = &skip_until {
            if &stage.id != target {
                stages.push(not_run(
                    stage,
                    &format!("an earlier stage failed and fell back to `{target}`"),
                ));
                continue;
            }
            skip_until = None;
        }
        let (start, mut transfer_in) = match &stage.from {
            None => (Ok(package.clone()), None),
            Some(from) => {
                let source = stages.iter().find(|s| &s.stage_id == from);
                match source {
                    Some(PipelineStage {
                        outcome: StageOutcome::Ran { result },
                        seed_available: true,
                        ..
                    }) => match handover_package(result, package, &stage.transfer) {
                        Ok((transferred, record)) => (
                            Ok(transferred),
                            Some(TransferRecord {
                                source_stage: from.clone(),
                                destination_stage: stage.id.clone(),
                                source_attempt: None,
                                destination_attempt: None,
                                source_chart: result.header.source_chart.clone(),
                                destination_chart: "declared".into(),
                                held: result.header.held.clone(),
                                continued_from_unconverged: !result.header.converged,
                                transfer: record,
                                discarded: DISCARDED_AT_HANDOVER
                                    .iter()
                                    .map(|s| s.to_string())
                                    .collect(),
                                latent_seed: if result.header.latent_seed.is_some() {
                                    "discarded"
                                } else {
                                    "none"
                                }
                                .into(),
                                latent_seed_note: None,
                            }),
                        ),
                        Err(error) => (Err(error), None),
                    },
                    _ => {
                        stages.push(not_run(
                            stage,
                            &format!("its source stage `{from}` produced no start under its continuation policy"),
                        ));
                        if let StageFailurePolicy::Fallback { stage: target } = &stage.on_failure {
                            skip_until = Some(target.clone());
                        } else {
                            stopped = true;
                        }
                        continue;
                    }
                }
            }
        };
        let attempt_started = std::time::Instant::now();
        let seed = stage.from.as_ref().and_then(|from| {
            stages
                .iter()
                .find(|s| &s.stage_id == from)
                .and_then(|s| match &s.outcome {
                    StageOutcome::Ran { result } => result.header.latent_seed.clone(),
                    _ => None,
                })
        });
        let outcome = start.and_then(|start| compile(&start)).and_then(|plan| {
            let mut config = stage.config.clone();
            if let (Some(seed), Some(record)) = (&seed, transfer_in.as_mut()) {
                let (state, note) = apply_latent_seed(seed, stage, &plan, &mut config);
                record.latent_seed = state.into();
                record.latent_seed_note = Some(note);
            }
            checkpointed_stage(&stage.id, || {
                fit_stage_with(
                    &stage.id,
                    stage.optimizer,
                    &plan,
                    population,
                    policy,
                    &config,
                    &stage.latent_structure,
                )
            })
        });
        // A stage reads and writes no file but its checkpoints: one that cannot be read or
        // written fails the run by name, never stands as the stage's outcome.
        if let Err(MantraError::Io(detail)) = &outcome {
            return Err(MantraError::Io(format!("stage `{}`: {detail}", stage.id)));
        }
        let entry = match outcome {
            Ok(result) => {
                let seed = seed_available(&result, stage.continuation);
                PipelineStage {
                    stage_id: stage.id.clone(),
                    outcome: StageOutcome::Ran {
                        result: Box::new(result),
                    },
                    transfer_in,
                    seed_available: seed,
                }
            }
            Err(error) => PipelineStage {
                stage_id: stage.id.clone(),
                outcome: StageOutcome::Failed {
                    message: error.to_string(),
                    cost: StageCost {
                        iterations: 0,
                        objective_evaluations: 0,
                        gradient_evaluations: 0,
                        wall_seconds: attempt_started.elapsed().as_secs_f64(),
                    },
                },
                transfer_in,
                seed_available: false,
            },
        };
        if !entry.seed_available {
            match &stage.on_failure {
                StageFailurePolicy::Stop => {
                    // A stage nothing starts from does not stop the pipeline by failing.
                    stopped = request
                        .stages
                        .iter()
                        .any(|s| s.from.as_deref() == Some(&stage.id));
                }
                StageFailurePolicy::Fallback { stage: target } => skip_until = Some(target.clone()),
            }
        }
        stages.push(entry);
    }
    let authoritative_stage = stages
        .iter()
        .rev()
        .find_map(|stage| match &stage.outcome {
            StageOutcome::Ran { result } => Some((stage, result)),
            _ => None,
        })
        .filter(|(_, result)| result.is_marginal_integral() && result.header.converged)
        .map(|(stage, _)| stage.stage_id.clone());
    let count = |f: fn(&StageOutcome) -> bool| stages.iter().filter(|s| f(&s.outcome)).count();
    Ok(PipelineResult {
        schema_version: FIT_PIPELINE_RESULT_SCHEMA.into(),
        planned: request.stages.len(),
        ran: count(|o| matches!(o, StageOutcome::Ran { .. })),
        failed: count(|o| matches!(o, StageOutcome::Failed { .. })),
        not_run: count(|o| matches!(o, StageOutcome::NotRun { .. })),
        authoritative_stage,
        stages,
        total_wall_seconds: started.elapsed().as_secs_f64(),
        ode_solver: None,
    })
}

/// Applies a source's latent seed to a stage's configuration under its policy: the state the
/// transfer record states (`seeded` or `discarded`) and what it seeded or why not.
pub fn apply_latent_seed(
    seed: &LatentSeed,
    stage: &StageRequest,
    plan: &ExecutableModelPlan,
    config: &mut FitConfig,
) -> (&'static str, String) {
    if stage.latent_seed == LatentSeedPolicy::Discard {
        return (
            "discarded",
            "the stage's latent_seed policy is discard".into(),
        );
    }
    if mantra_engine::latent_structure(plan, "a latent seed")
        .is_ok_and(|structure| structure != LatentStructure::SingleLevel)
    {
        return (
            "discarded",
            "the structured fitters start every mode search from their own warm start".into(),
        );
    }
    if !starts_from_modes(stage.optimizer) {
        return (
            "discarded",
            format!(
                "{} does not start its fit from conditional modes",
                stage.optimizer.name()
            ),
        );
    }
    match latent_start_of(seed, plan, &stage.transfer.mappings) {
        Ok(start) => {
            let note = format!(
                "{} subjects' first mode searches start from the source's modes; every search \
                 still runs",
                start.modes.len()
            );
            config.latent_start = Some(std::sync::Arc::new(start));
            ("seeded", note)
        }
        Err(why) => ("discarded", why),
    }
}

fn not_run(stage: &StageRequest, reason: &str) -> PipelineStage {
    PipelineStage {
        stage_id: stage.id.clone(),
        outcome: StageOutcome::NotRun {
            reason: reason.into(),
        },
        transfer_in: None,
        seed_available: false,
    }
}

/// The schema of a [`StageFitRequest`].
pub const FIT_STAGE_REQUEST_SCHEMA: &str = "mantra.fit-stage-request/v1alpha1";

/// One stage's fit settings as a document: what `mantra fit --stage-request` runs, the form a
/// project's stage attempt takes (issue #305). The optimizer and the whole configuration come
/// from the document and from nowhere else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageFitRequest {
    pub schema_version: String,
    pub stage_id: String,
    pub optimizer: OptimizerKind,
    #[serde(default)]
    #[schemars(with = "serde_json::Value")]
    pub config: FitConfig,
    /// The structured fitter's own settings (issue #315), as [`StageRequest::latent_structure`].
    #[serde(default, skip_serializing_if = "LatentStructureSettings::is_default")]
    pub latent_structure: LatentStructureSettings,
}

impl StageFitRequest {
    pub fn of(stage: &StageRequest) -> Self {
        Self {
            schema_version: FIT_STAGE_REQUEST_SCHEMA.into(),
            stage_id: stage.id.clone(),
            optimizer: stage.optimizer,
            config: stage.config.clone(),
            latent_structure: stage.latent_structure,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != FIT_STAGE_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a fit stage request is {FIT_STAGE_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        crate::first_order::validate_population_objective(self.optimizer, &self.config)
    }
}
