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
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::any_fit::{AnyFitResult, LatentStructureSettings};
use crate::deterministic_calibration::{QSP_FIT_RESULT_SCHEMA, QSP_OBJECTIVE_NAMES};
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
    /// with another stage's. Absent where the stage was asked to evaluate none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub total_subjects: usize,
    pub failed_subjects: usize,
    /// The groups (a group chain's root units) a group-level fit's objective is summed over
    /// (issue #315); omitted for a fit summed over subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<usize>,
}

/// What the stage cost. `wall_seconds` is a measurement, not a result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageCost {
    pub iterations: usize,
    /// Objective evaluations: the first-order episode's own count, a marginal fit's
    /// population-objective evaluations (`EvalCounts::objective` over its trace), an occasion
    /// fit's population-objective evaluations, or a group-level fit's closure evaluations.
    pub objective_evaluations: u64,
    /// Gradient evaluations of a marginal fit, or an occasion fit's gradient and Hessian closures
    /// (a first-order evaluation is value, score and Fisher at once, and so is a group-level
    /// closure, each counted under `objective_evaluations`).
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
    /// A SAEM reference stage (issue #54).
    Saem(Box<crate::SaemFitResult>),
    /// An importance-sampling evaluation of the marginal likelihood (issue #54).
    ImportanceEvaluation(Box<crate::ImportanceEvaluationResult>),
    /// An importance-sampling EM stage (issue #304).
    ImportanceEm(Box<crate::ImportanceEmFitResult>),
    /// A variational stage (issue #55): a Gaussian posterior per subject and the shared parameters
    /// at the bound's point, never a marginal fit.
    Variational(Box<crate::VariationalFitResult>),
    /// A posterior sample (issue #304): `nuts` or `metropolis-gibbs` draws of the
    /// `BayesianJointContinuous` posterior, never an estimate.
    PosteriorSample(Box<crate::PosteriorSampleResult>),
    /// A support distribution (issue #304): NPAG's support points and weights for the random
    /// effects and the shared parameters at their reported values, never a Gaussian Omega.
    SupportDistribution(Box<crate::SupportDistributionResult>),
    /// A marginal-integral fit of an occasion-, group-, group-chain or group- and occasion-level
    /// plan by its structure's trust-region fitter (issue #315), tagged by `latent_structure` as
    /// `mantra fit` writes it. A single-level fit is never this payload: it is `marginal_fit`.
    StructuredFit(#[schemars(with = "serde_json::Value")] Box<AnyFitResult>),
}

/// What a stage result's payload is, without the result (issue #339): the one list every reader
/// that routes a stage result matches on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    MarginalFit,
    FirstOrderGaussian,
    IterativeTwoStage,
    Saem,
    ImportanceEvaluation,
    ImportanceEm,
    Variational,
    PosteriorSample,
    SupportDistribution,
    StructuredFit,
}

impl StageKind {
    pub const ALL: [Self; 10] = [
        Self::MarginalFit,
        Self::FirstOrderGaussian,
        Self::IterativeTwoStage,
        Self::Saem,
        Self::ImportanceEvaluation,
        Self::ImportanceEm,
        Self::Variational,
        Self::PosteriorSample,
        Self::SupportDistribution,
        Self::StructuredFit,
    ];

    /// Whether a stage of this kind is a fit of the marginal integral, single-level or
    /// structured: the only kind a reader of a marginal fit reads.
    pub fn is_marginal_integral(self) -> bool {
        match self {
            Self::MarginalFit | Self::StructuredFit => true,
            Self::FirstOrderGaussian
            | Self::IterativeTwoStage
            | Self::Saem
            | Self::ImportanceEvaluation
            | Self::ImportanceEm
            | Self::Variational
            | Self::PosteriorSample
            | Self::SupportDistribution => false,
        }
    }
}

impl StagePayload {
    pub fn kind(&self) -> StageKind {
        match self {
            Self::MarginalFit(_) => StageKind::MarginalFit,
            Self::FirstOrderGaussian(_) => StageKind::FirstOrderGaussian,
            Self::IterativeTwoStage(_) => StageKind::IterativeTwoStage,
            Self::Saem(_) => StageKind::Saem,
            Self::ImportanceEvaluation(_) => StageKind::ImportanceEvaluation,
            Self::ImportanceEm(_) => StageKind::ImportanceEm,
            Self::Variational(_) => StageKind::Variational,
            Self::PosteriorSample(_) => StageKind::PosteriorSample,
            Self::SupportDistribution(_) => StageKind::SupportDistribution,
            Self::StructuredFit(_) => StageKind::StructuredFit,
        }
    }
}

/// Why a stage result is not a marginal fit (issue #339): the stage's kind and the objective it
/// estimates under its own name. Every reader of a marginal fit (the CLI's, a project transfer's,
/// the score screen's, the run table's, a comparison's, the TUI's) refuses it in these words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotAMarginalFit {
    pub kind: RefusedDocument,
    pub objective_name: String,
}

/// What a document refused as a marginal fit is: a stage result of a kind, or a deterministic
/// mechanistic calibration's result (issue #329), which no stage kind is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusedDocument {
    Stage(StageKind),
    DeterministicCalibration,
}

impl NotAMarginalFit {
    /// The refusal, for the document `subject` names (a path, `attempt <id>`).
    pub fn describe(&self, subject: &str) -> String {
        let objective = &self.objective_name;
        let kind = match self.kind {
            RefusedDocument::Stage(kind) => kind,
            RefusedDocument::DeterministicCalibration => {
                return format!(
                    "{subject} is a {objective} calibration result: a deterministic mechanistic \
                     model fitted to a protocol's experiments with no random effect, never a \
                     marginal population fit, so a reader of a marginal fit (its uncertainty, \
                     simulation, a transfer, a prior) has nothing it is built for; use `mantra \
                     qsp` on it (issue #329, docs/qsp.md)"
                );
            }
        };
        match kind {
            StageKind::MarginalFit | StageKind::StructuredFit => {
                format!("{subject} is a {objective} fit of the marginal integral")
            }
            StageKind::FirstOrderGaussian => format!(
                "{subject} is a {objective} stage result: an estimate of that first-order law, \
                 not of a marginal objective, so a reader of a marginal fit has no marginal \
                 objective, Laplace diagnostics or marginal uncertainty to read in it; fit a \
                 marginal objective from it first (`mantra fit-pipeline`, issues #305, #222)"
            ),
            StageKind::IterativeTwoStage => format!(
                "{subject} is an {objective} stage result: a recovery stage's point, never a \
                 final estimate, with no uncertainty; fit a marginal objective from it first \
                 (`mantra fit-pipeline`, issue #307)"
            ),
            StageKind::ImportanceEvaluation => format!(
                "{subject} is an {objective} evaluation: a Monte Carlo estimate of the marginal \
                 likelihood at a point, not a fit, so it has no estimates, Laplace diagnostics or \
                 uncertainty of its own to read (issue #54)"
            ),
            StageKind::Saem => format!(
                "{subject} is a {objective} stage result: a reference stage's point, scored once \
                 by its evaluator and never a marginal fit, with no uncertainty of its own; fit a \
                 marginal objective from it first (`mantra fit-pipeline`), or read its \
                 information with `mantra information --louis-request` (issue #54)"
            ),
            StageKind::ImportanceEm => format!(
                "{subject} is an {objective} stage result: a Monte Carlo EM stage's point, scored \
                 by an importance estimate and never a marginal fit, with no uncertainty of its \
                 own; fit a marginal objective from it first (`mantra fit-pipeline`) (issue #304)"
            ),
            StageKind::Variational => format!(
                "{subject} is a {objective} stage result: a point that minimizes a bound on the \
                 marginal likelihood under Gaussian posteriors, never a marginal fit, with no \
                 uncertainty of its own; score it with an `importance-sampling` evaluation, or \
                 fit a marginal objective from it (`mantra fit-pipeline`) (issue #55)"
            ),
            StageKind::PosteriorSample => format!(
                "{subject} is a {objective} posterior sample: draws of a posterior, never a fit, \
                 so a reader of a marginal fit's estimates and uncertainty (dOFV, SIR, parameter \
                 draws, the score screen, a transfer) has nothing it is built for; its summaries \
                 and draws are in the stage result and its artifact, and `mantra simulate \
                 --posterior-sample` simulates at them (issue #304)"
            ),
            StageKind::SupportDistribution => format!(
                "{subject} is a {objective} support distribution: NPAG's support points and \
                 weights for the random effects, with no Omega, no Laplace blocks and no \
                 uncertainty of a marginal fit, so a reader of a marginal fit (diagnostics, dOFV, \
                 SIR, parameter draws, the score screen, derived metrics, a transfer) has nothing \
                 it is built for; the support is in the stage result (issue #304)"
            ),
        }
    }
}

/// A document a reader of a fit is given (issue #339): a fit's estimates (`fit_estimates`, any
/// latent structure) or a stage result (`fit_stage_result`). The one place the two are told apart.
#[derive(Debug, Clone, PartialEq)]
pub enum FitDocument {
    Fit(Box<AnyFitResult>),
    Stage(Box<StageResult>),
    /// A deterministic mechanistic calibration's result (issue #329), known here by its schema
    /// and its objective's name only: no reader of a fit reads one.
    DeterministicCalibration {
        objective_name: String,
    },
}

impl FitDocument {
    /// Reads a stage result by its `schema_version` (verified against its payload), and anything
    /// else as a fit's estimates by their `latent_structure` tag.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| MantraError::Validation(format!("not JSON: {e}")))?;
        if value
            .get("schema_version")
            .and_then(serde_json::Value::as_str)
            == Some(STAGE_RESULT_SCHEMA)
        {
            let stage: StageResult = serde_json::from_value(value).map_err(|e| {
                MantraError::Validation(format!("not a {STAGE_RESULT_SCHEMA}: {e}"))
            })?;
            return Ok(Self::Stage(Box::new(stage.verified()?)));
        }
        if value
            .get("schema_version")
            .and_then(serde_json::Value::as_str)
            == Some(QSP_FIT_RESULT_SCHEMA)
        {
            return deterministic_calibration_document(&value);
        }
        Ok(Self::Fit(Box::new(AnyFitResult::from_json(bytes)?)))
    }

    /// The objective the document estimates, by its name: a fit's, or a stage's header's.
    pub fn objective_name(&self) -> String {
        match self {
            Self::Fit(fit) => fit.objective_name(),
            Self::Stage(stage) => stage.header.objective_name.clone(),
            Self::DeterministicCalibration { objective_name } => objective_name.clone(),
        }
    }

    pub fn stage(&self) -> Option<&StageResult> {
        match self {
            Self::Fit(_) | Self::DeterministicCalibration { .. } => None,
            Self::Stage(stage) => Some(stage),
        }
    }

    /// The marginal fit the document is: a fit's estimates, or a stage whose payload is one.
    pub fn into_marginal_fit(self) -> std::result::Result<AnyFitResult, NotAMarginalFit> {
        match self {
            Self::Fit(fit) => Ok(*fit),
            Self::Stage(stage) => stage.into_marginal_fit(),
            Self::DeterministicCalibration { objective_name } => Err(NotAMarginalFit {
                kind: RefusedDocument::DeterministicCalibration,
                objective_name,
            }),
        }
    }
}

/// A QSP calibration result read for its objective's name alone (issue #329). The name must be
/// one of the two a calibration declares, so a document that only borrows the schema is refused.
fn deterministic_calibration_document(value: &serde_json::Value) -> Result<FitDocument> {
    let objective_name = value
        .get("header")
        .and_then(|header| header.get("objective_name"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "a {QSP_FIT_RESULT_SCHEMA} document names its objective in `header.objective_name`"
            ))
        })?;
    if !QSP_OBJECTIVE_NAMES.contains(&objective_name) {
        return Err(MantraError::Validation(format!(
            "a {QSP_FIT_RESULT_SCHEMA} document's objective is one of {}, not `{objective_name}`",
            QSP_OBJECTIVE_NAMES.join(", ")
        )));
    }
    Ok(FitDocument::DeterministicCalibration {
        objective_name: objective_name.to_owned(),
    })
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
    // Held interior cells (issue #209): the block stays active, its variances are fit; the cell
    // is held out by name.
    let mut held_cells = Vec::new();
    for target in held_targets {
        match target {
            HeldTarget::Parameter { id } => held_ids.push(id.0.clone()),
            HeldTarget::CovarianceCell { block, effects }
            | HeldTarget::CorrelationCell { block, effects } => {
                held_cells.push((
                    block.0.clone(),
                    format!("{},{}", effects[0].0, effects[1].0),
                ));
            }
            HeldTarget::RandomEffectGroup { block, effects } => {
                held_blocks.push((block.0.clone(), effects.clone()));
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
        let held_here: Vec<&Vec<SemanticId>> = held_blocks
            .iter()
            .filter(|(b, _)| *b == block.id.0)
            .map(|(_, effects)| effects)
            .collect();
        for (_, effects) in held_cells.iter().filter(|(b, _)| *b == block.id.0) {
            held_out.push(format!("omega({}: cov {effects})", block.id.0));
        }
        // A block is moved while one of its effects is not held (issue #494).
        if (block.effects.iter()).any(|e| !held_here.iter().any(|held| held.contains(e))) {
            active.push(name);
        }
        for effects in held_here {
            let effects: Vec<&str> = effects.iter().map(|e| e.0.as_str()).collect();
            held_out.push(format!("omega({}: {})", block.id.0, effects.join(",")));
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

    /// The marginal fit this stage is, whatever its structure; otherwise why it is not one, under
    /// the objective its payload estimates (issue #339).
    pub fn into_marginal_fit(self) -> std::result::Result<AnyFitResult, NotAMarginalFit> {
        let refused = |kind: StageKind, objective_name: &str| NotAMarginalFit {
            kind: RefusedDocument::Stage(kind),
            objective_name: objective_name.to_string(),
        };
        match self.payload {
            StagePayload::MarginalFit(fit) => Ok(AnyFitResult::SingleLevel(fit)),
            StagePayload::StructuredFit(fit) => Ok(*fit),
            StagePayload::FirstOrderGaussian(fit) => Err(refused(
                StageKind::FirstOrderGaussian,
                &fit.evaluation.declaration.objective_name,
            )),
            StagePayload::IterativeTwoStage(_) => Err(refused(
                StageKind::IterativeTwoStage,
                crate::iterative_two_stage::ITERATIVE_TWO_STAGE_OBJECTIVE,
            )),
            StagePayload::Saem(_) => Err(refused(StageKind::Saem, crate::saem::SAEM_OBJECTIVE)),
            StagePayload::ImportanceEvaluation(_) => Err(refused(
                StageKind::ImportanceEvaluation,
                crate::importance::IMPORTANCE_SAMPLING_OBJECTIVE,
            )),
            StagePayload::ImportanceEm(_) => Err(refused(
                StageKind::ImportanceEm,
                crate::importance_em::IMPORTANCE_EM_OBJECTIVE,
            )),
            StagePayload::Variational(fit) => {
                Err(refused(StageKind::Variational, fit.rules.objective_name()))
            }
            StagePayload::PosteriorSample(_) => Err(refused(
                StageKind::PosteriorSample,
                crate::posterior_sampling::POSTERIOR_SAMPLING_OBJECTIVE,
            )),
            StagePayload::SupportDistribution(_) => Err(refused(
                StageKind::SupportDistribution,
                crate::nonparametric::DISCRETE_MIXING_OBJECTIVE,
            )),
        }
    }

    /// The single-level marginal fit this stage is, if it is one.
    pub fn marginal_fit(&self) -> Option<&FitResult> {
        match &self.payload {
            StagePayload::MarginalFit(fit) => Some(fit),
            StagePayload::FirstOrderGaussian(_)
            | StagePayload::IterativeTwoStage(_)
            | StagePayload::Saem(_)
            | StagePayload::ImportanceEvaluation(_)
            | StagePayload::ImportanceEm(_)
            | StagePayload::Variational(_)
            | StagePayload::PosteriorSample(_)
            | StagePayload::SupportDistribution(_)
            | StagePayload::StructuredFit(_) => None,
        }
    }

    /// The structured marginal fit this stage is, if it is one (issue #315).
    pub fn structured_fit(&self) -> Option<&AnyFitResult> {
        match &self.payload {
            StagePayload::StructuredFit(fit) => Some(fit),
            StagePayload::MarginalFit(_)
            | StagePayload::FirstOrderGaussian(_)
            | StagePayload::IterativeTwoStage(_)
            | StagePayload::Saem(_)
            | StagePayload::ImportanceEvaluation(_)
            | StagePayload::ImportanceEm(_)
            | StagePayload::Variational(_)
            | StagePayload::PosteriorSample(_)
            | StagePayload::SupportDistribution(_) => None,
        }
    }

    /// Whether this stage is a fit of the marginal integral, single-level or structured: the only
    /// kind of stage that can be authoritative.
    pub fn is_marginal_integral(&self) -> bool {
        self.payload.kind().is_marginal_integral()
    }

    /// The marginal fit this stage is, whatever its structure, as `mantra fit` writes it.
    pub fn any_fit(&self) -> Option<AnyFitResult> {
        match &self.payload {
            StagePayload::MarginalFit(fit) => Some(AnyFitResult::SingleLevel(fit.clone())),
            StagePayload::StructuredFit(fit) => Some(fit.as_ref().clone()),
            StagePayload::FirstOrderGaussian(_)
            | StagePayload::IterativeTwoStage(_)
            | StagePayload::Saem(_)
            | StagePayload::ImportanceEvaluation(_)
            | StagePayload::ImportanceEm(_)
            | StagePayload::Variational(_)
            | StagePayload::PosteriorSample(_)
            | StagePayload::SupportDistribution(_) => None,
        }
    }

    /// The first-order recovery fit this stage is, if it is one.
    pub fn first_order(&self) -> Option<&FirstOrderFitResult> {
        match &self.payload {
            StagePayload::FirstOrderGaussian(fit) => Some(fit),
            _ => None,
        }
    }

    /// Leaves out the uncertainty the stage computed for itself and records `reason` (issue #475).
    /// Only a first-order stage does: a marginal stage's is a step of its caller, and no other
    /// kind computes a parameter uncertainty.
    pub fn omit_own_uncertainty(&mut self, reason: &str) {
        match &mut self.payload {
            StagePayload::FirstOrderGaussian(fit) => fit.omit_uncertainty(reason),
            StagePayload::MarginalFit(_)
            | StagePayload::StructuredFit(_)
            | StagePayload::IterativeTwoStage(_)
            | StagePayload::Saem(_)
            | StagePayload::ImportanceEvaluation(_)
            | StagePayload::ImportanceEm(_)
            | StagePayload::Variational(_)
            | StagePayload::PosteriorSample(_)
            | StagePayload::SupportDistribution(_) => {}
        }
    }

    /// The importance-sampling evaluation this stage is, if it is one.
    pub fn importance_evaluation(&self) -> Option<&crate::ImportanceEvaluationResult> {
        match &self.payload {
            StagePayload::ImportanceEvaluation(result) => Some(result),
            _ => None,
        }
    }

    /// The posterior sample this stage is, if it is one.
    pub fn posterior_sample(&self) -> Option<&crate::PosteriorSampleResult> {
        match &self.payload {
            StagePayload::PosteriorSample(sample) => Some(sample),
            _ => None,
        }
    }

    /// The support distribution this stage is, if it is one.
    pub fn support_distribution(&self) -> Option<&crate::SupportDistributionResult> {
        match &self.payload {
            StagePayload::SupportDistribution(fit) => Some(fit),
            _ => None,
        }
    }

    /// The posterior sample this stage is, mutably: a writer takes its draws out to record them
    /// as an artifact (`PosteriorSampleResult::take_draws_ndjson`).
    pub fn posterior_sample_mut(&mut self) -> Option<&mut crate::PosteriorSampleResult> {
        match &mut self.payload {
            StagePayload::PosteriorSample(sample) => Some(sample),
            _ => None,
        }
    }

    /// The importance-sampling EM stage this is, if it is one.
    pub fn importance_em(&self) -> Option<&crate::ImportanceEmFitResult> {
        match &self.payload {
            StagePayload::ImportanceEm(fit) => Some(fit),
            _ => None,
        }
    }

    /// The variational stage this is, if it is one.
    pub fn variational(&self) -> Option<&crate::VariationalFitResult> {
        match &self.payload {
            StagePayload::Variational(fit) => Some(fit),
            _ => None,
        }
    }

    /// The SAEM reference stage this is, if it is one.
    pub fn saem(&self) -> Option<&crate::SaemFitResult> {
        match &self.payload {
            StagePayload::Saem(fit) => Some(fit),
            _ => None,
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
                    objective: Some(fit.objective),
                    total_subjects: evaluation.total_subjects,
                    failed_subjects: evaluation.failed_subjects,
                    groups: None,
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
                    objective: Some(fit.objective),
                    total_subjects: fit.evaluation.total_subjects,
                    failed_subjects: fit.evaluation.failures.len(),
                    groups: None,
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
                    objective: Some(fit.objective),
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.failures.len(),
                    groups: None,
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
        StagePayload::Saem(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: fit.objective_name.clone(),
                population_objective: PopulationObjective::StochasticApproximationEm,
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
                // The stage's last iterate is scored once by its evaluator.
                standing: StageStanding {
                    objective: fit.objective,
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.failures.len(),
                    groups: None,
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
        StagePayload::ImportanceEvaluation(fit) => {
            let (_, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: fit.objective_name.clone(),
                population_objective: PopulationObjective::ImportanceSamplingContinuous,
                optimizer: fit.optimizer.clone(),
                metric: fit.metric.clone(),
                model: fit.model.clone(),
                // An evaluation moves nothing.
                active: Vec::new(),
                held,
                source_chart: "none: no parameter is moved".into(),
                converged: fit.converged,
                terminal_reason: fit.stop.clone(),
                finite_accepted_point: fit.finite_accepted_point,
                standing: StageStanding {
                    objective: Some(fit.objective),
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.failures.len(),
                    groups: None,
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: 0,
                    objective_evaluations: 1,
                    gradient_evaluations: 0,
                    wall_seconds,
                },
                latent_seed: None,
            }
        }
        StagePayload::ImportanceEm(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: fit.objective_name.clone(),
                population_objective: PopulationObjective::ImportanceSamplingEm,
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
                // The stage's last iterate is scored by the evaluation-only importance estimate.
                standing: StageStanding {
                    objective: Some(fit.objective),
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.failures.len(),
                    groups: None,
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
        StagePayload::Variational(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: map_name(fit.population_prior.as_deref(), &fit.objective_name),
                population_objective: PopulationObjective::GaussianVariationalBound,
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
                standing: StageStanding {
                    objective: fit.objective,
                    total_subjects: fit.total_subjects,
                    failed_subjects: fit.closing_failures.len(),
                    groups: None,
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: fit.iterations.len(),
                    objective_evaluations: 0,
                    // In whole-population passes, each over every draw.
                    gradient_evaluations: (fit.subject_evaluations / fit.total_subjects.max(1))
                        as u64,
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
        StagePayload::PosteriorSample(sample) => {
            let (active, held) = identities(&sample.model, sample.held.as_ref());
            // In whole-population evaluations: NUTS's leapfrog steps (each a value and gradient
            // over every subject); Metropolis-within-Gibbs's subject passes over the subjects.
            let leapfrog_or_passes = (sample.counts.warmup_subject_passes
                + sample.counts.sampling_subject_passes)
                / sample.total_subjects.max(1) as u64;
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: sample.objective_name.clone(),
                population_objective: PopulationObjective::BayesianJointContinuous,
                optimizer: sample.optimizer.clone(),
                metric: "none: Markov chains on the joint posterior".into(),
                model: sample.model.clone(),
                active,
                held,
                source_chart: "the marginal fitters' joint chart (log/identity fixed effects, log \
                               residual scales, log-Cholesky covariances), with each subject's \
                               random effects"
                    .into(),
                // A sample is never converged; its qualification is in the payload.
                converged: false,
                terminal_reason: if sample.qualification.qualified {
                    "schedule_completed_qualified"
                } else {
                    "schedule_completed_unqualified"
                }
                .into(),
                finite_accepted_point: true,
                standing: StageStanding {
                    objective: Some(sample.posterior_mean_observation_term),
                    total_subjects: sample.total_subjects,
                    failed_subjects: 0,
                    groups: None,
                },
                boundary_diagnostics: sample.boundary_diagnostics.clone(),
                execution: sample.execution,
                cost: StageCost {
                    iterations: sample.counts.chains * (sample.counts.warmup + sample.counts.draws),
                    objective_evaluations: leapfrog_or_passes,
                    gradient_evaluations: if sample.counts.cost_kind == "gradient" {
                        leapfrog_or_passes
                    } else {
                        0
                    },
                    wall_seconds,
                },
                latent_seed: None,
            }
        }
        StagePayload::SupportDistribution(fit) => {
            let (active, held) = identities(&fit.model, fit.held.as_ref());
            StageHeader {
                stage_id: stage_id.into(),
                objective_name: fit.objective_name.clone(),
                population_objective: PopulationObjective::DiscreteMixingContinuous,
                optimizer: fit.optimizer.clone(),
                metric: "none: the primal-dual interior point on each grid".into(),
                model: fit.model.clone(),
                active,
                held,
                source_chart: "the random effects' coordinates for the support; the marginal \
                               fitters' chart for the shared parameters"
                    .into(),
                // A support distribution is not converged in the fit sense: its grid and shared
                // parameters have their own named stops.
                converged: false,
                terminal_reason: format!(
                    "grid_{}_shared_{}",
                    serde_json::to_value(fit.grid_stop)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_default(),
                    serde_json::to_value(fit.shared_stop)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))
                        .unwrap_or_default()
                ),
                finite_accepted_point: fit.log_likelihood.is_finite(),
                standing: StageStanding {
                    objective: Some(-fit.log_likelihood),
                    total_subjects: fit.total_subjects,
                    failed_subjects: 0,
                    groups: None,
                },
                boundary_diagnostics: fit.boundary_diagnostics.clone(),
                execution: fit.execution,
                cost: StageCost {
                    iterations: fit.shared_rounds.iter().map(|r| r.cycles).sum(),
                    objective_evaluations: fit.evaluated_points as u64,
                    gradient_evaluations: 0,
                    wall_seconds,
                },
                latent_seed: None,
            }
        }
        StagePayload::StructuredFit(fit) => structured_header(stage_id, fit, wall_seconds),
    }
}

/// The header of a structured marginal fit (issue #315): what `header_of` states of a
/// single-level one, read from the structured fitter's own result.
fn structured_header(stage_id: &str, fit: &AnyFitResult, wall_seconds: f64) -> StageHeader {
    let (active, held) = identities(fit.model(), fit.held());
    let (total_subjects, failed_subjects, groups, objective_evaluations, gradient_evaluations) =
        match fit {
            AnyFitResult::SingleLevel(r) => (
                r.population_evaluation.total_subjects,
                r.population_evaluation.failed_subjects,
                None,
                r.iterations.iter().map(|i| i.evaluations.objective).sum(),
                r.iterations.iter().map(|i| i.evaluations.gradient).sum(),
            ),
            AnyFitResult::Occasion(r) => (
                r.occasion_population_evaluation.total_subjects,
                r.occasion_population_evaluation.failed_subjects,
                None,
                r.counters.objective_evaluations as u64,
                r.counters.closure_evaluations as u64,
            ),
            AnyFitResult::Group(r) => (
                r.group_closures
                    .iter()
                    .map(|g| g.member_subjects.len())
                    .sum(),
                0,
                Some(r.group_closures.len()),
                r.closure_evaluations as u64,
                0,
            ),
            AnyFitResult::GroupChain(r) => (
                r.unit_closures
                    .iter()
                    .map(|u| u.member_subjects.len())
                    .sum(),
                0,
                Some(r.unit_closures.len()),
                r.closure_evaluations as u64,
                0,
            ),
            AnyFitResult::GroupOccasion(r) => (
                r.group_closures
                    .iter()
                    .map(|g| g.member_subjects.len())
                    .sum(),
                0,
                Some(r.group_closures.len()),
                r.closure_evaluations as u64,
                0,
            ),
            AnyFitResult::SegmentedOccasion(r) => (
                r.report.subjects.len(),
                0,
                None,
                r.iterations.iter().map(|i| i.evaluations.objective).sum(),
                r.iterations.iter().map(|i| i.evaluations.gradient).sum(),
            ),
        };
    StageHeader {
        stage_id: stage_id.into(),
        objective_name: map_name(fit.population_prior(), &fit.objective_name()),
        population_objective: PopulationObjective::MarginalIntegral,
        optimizer: fit.optimizer().to_string(),
        metric: fit.metric().to_string(),
        model: fit.model().clone(),
        active,
        held,
        source_chart: format!(
            "the {} trust-region fitter's joint chart (log/identity/square fixed effects, log \
             residual scales, log-Cholesky covariances of every level)",
            fit.latent_structure().name()
        ),
        converged: fit.converged(),
        terminal_reason: if fit.stopped_at_noise_floor() {
            "noise_floor"
        } else if fit.converged() {
            "converged"
        } else {
            "not_converged"
        }
        .into(),
        finite_accepted_point: fit.objective().is_finite(),
        standing: StageStanding {
            objective: Some(fit.objective()),
            total_subjects,
            failed_subjects,
            groups,
        },
        boundary_diagnostics: fit.boundary_diagnostics().to_vec(),
        execution: None,
        cost: StageCost {
            iterations: fit.iterations().len(),
            objective_evaluations,
            gradient_evaluations,
            wall_seconds,
        },
        latent_seed: None,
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
    fit_stage_with(
        stage_id,
        optimizer,
        initial,
        population,
        policy,
        config,
        &LatentStructureSettings::default(),
    )
}

/// [`fit_stage`] with the structured fitters' own settings (issue #315): a marginal stage on an
/// occasion- or group-level plan runs that structure's trust-region fitter
/// (`any_fit::fit_any`), and its result is a [`StagePayload::StructuredFit`]. Settings given for
/// a single-level plan, or for a structure that does not read them, are refused by name.
pub fn fit_stage_with(
    stage_id: &str,
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    settings: &LatentStructureSettings,
) -> Result<StageResult> {
    crate::dispatch::refuse_ode_gradient_unless_read(optimizer, initial, policy, config)?;
    // Issue #401: a marginal fit applies its entry law itself and records it; any other stage
    // reads the subjects the declared law marks, and one that divides by a survival to entry is
    // refused, since no stage carries that term.
    if !matches!(
        optimizer.spec().objective,
        ObjectiveSupport::MarginalIntegral
    ) {
        if let Some(under) = crate::entry_selection::apply(optimizer, initial, population, config)?
        {
            return fit_stage_with(
                stage_id,
                optimizer,
                initial,
                &under.scored,
                policy,
                &under.config,
                settings,
            );
        }
    }
    let started = std::time::Instant::now();
    if let Some(why) = no_meaning_without_random_effects(optimizer.spec().objective) {
        mantra_engine::reject_fixed_effects_model(
            initial,
            &format!(
                "the {} stage ({why}; `rtr` or any other marginal optimizer fits this model)",
                optimizer.name()
            ),
        )?;
    }
    // Issue #382: a marginal fit with nothing to estimate is one evaluation, and the importance
    // evaluation moves no parameter anyway; every other stage steps or samples coordinates and has
    // none, so it is refused by name before any work.
    if !matches!(
        optimizer.spec().objective,
        ObjectiveSupport::MarginalIntegral | ObjectiveSupport::ImportanceSamplingContinuous
    ) {
        crate::no_estimated_coordinate::refuse_for_stage(
            initial,
            &format!("the {} stage", optimizer.name()),
        )?;
    }
    let payload = match optimizer.spec().objective {
        ObjectiveSupport::MarginalIntegral => {
            match crate::any_fit::fit_any(optimizer, initial, population, policy, config, settings)?
            {
                AnyFitResult::SingleLevel(fit) => StagePayload::MarginalFit(fit),
                structured @ (AnyFitResult::Occasion(_)
                | AnyFitResult::Group(_)
                | AnyFitResult::GroupChain(_)
                | AnyFitResult::GroupOccasion(_)
                | AnyFitResult::SegmentedOccasion(_)) => {
                    StagePayload::StructuredFit(Box::new(structured))
                }
            }
        }
        ObjectiveSupport::FirstOrderGaussian => StagePayload::FirstOrderGaussian(Box::new(
            crate::fit_first_order_gaussian(initial, population, policy, config)?,
        )),
        ObjectiveSupport::IterativeTwoStageGaussian => StagePayload::IterativeTwoStage(Box::new(
            crate::fit_iterative_two_stage(initial, population, policy, config)?,
        )),
        ObjectiveSupport::StochasticApproximationEm => StagePayload::Saem(Box::new(
            crate::fit_saem(initial, population, policy, config)?,
        )),
        ObjectiveSupport::ImportanceSamplingContinuous => {
            StagePayload::ImportanceEvaluation(Box::new(crate::evaluate_importance_sampling(
                initial, population, policy, config,
            )?))
        }
        ObjectiveSupport::ImportanceSamplingEm => StagePayload::ImportanceEm(Box::new(
            crate::fit_importance_em(initial, population, policy, config)?,
        )),
        ObjectiveSupport::GaussianVariationalBound => StagePayload::Variational(Box::new(
            crate::fit_variational(initial, population, policy, config)?,
        )),
        ObjectiveSupport::DiscreteMixingContinuous => StagePayload::SupportDistribution(Box::new(
            crate::fit_support_distribution(initial, population, policy, config)?,
        )),
        ObjectiveSupport::BayesianJointContinuous => StagePayload::PosteriorSample(Box::new(
            crate::fit_posterior_sampling(optimizer, initial, population, policy, config)?,
        )),
    };
    Ok(StageResult::new(
        stage_id,
        payload,
        started.elapsed().as_secs_f64(),
    ))
}

/// Why a stage of this objective has no meaning on a plan with no random effect (issues #389,
/// #494), or `None` where it runs on one: a marginal fit minimizes the records' likelihood, the
/// importance evaluation is that likelihood itself, and a posterior sampler samples the population
/// coordinates alone.
fn no_meaning_without_random_effects(objective: ObjectiveSupport) -> Option<&'static str> {
    match objective {
        ObjectiveSupport::MarginalIntegral
        | ObjectiveSupport::ImportanceSamplingContinuous
        | ObjectiveSupport::BayesianJointContinuous => None,
        ObjectiveSupport::FirstOrderGaussian => {
            Some("its law is the Gaussian one of the records linearized in the random effects")
        }
        ObjectiveSupport::IterativeTwoStageGaussian
        | ObjectiveSupport::StochasticApproximationEm
        | ObjectiveSupport::ImportanceSamplingEm => {
            Some("its E-step averages over the random effects, which are its missing data")
        }
        ObjectiveSupport::GaussianVariationalBound => {
            Some("its bound is a Gaussian posterior of each subject's random effects")
        }
        ObjectiveSupport::DiscreteMixingContinuous => {
            Some("what it estimates is the distribution of the random effects")
        }
    }
}

#[cfg(test)]
mod stage_kind_tests {
    use super::*;

    /// Every stage kind is either a marginal fit or refused (issue #339): the refusal names the
    /// document and the objective under its own name, and differs from kind to kind.
    #[test]
    fn every_stage_kind_is_read_as_a_fit_or_refused_under_its_objective() {
        let mut texts = std::collections::BTreeSet::new();
        for kind in StageKind::ALL {
            let refused = NotAMarginalFit {
                kind: RefusedDocument::Stage(kind),
                objective_name: "SomeObjective".into(),
            };
            let text = refused.describe("attempt A");
            assert!(text.starts_with("attempt A is "), "{text}");
            assert!(text.contains("SomeObjective"), "{text}");
            if !kind.is_marginal_integral() {
                assert!(
                    texts.insert(text.clone()),
                    "{kind:?} shares its wording: {text}"
                );
                assert!(text.contains(" #"), "{kind:?} cites no issue: {text}");
            }
        }
        assert_eq!(
            StageKind::ALL
                .iter()
                .filter(|kind| kind.is_marginal_integral())
                .count(),
            2
        );
    }

    /// A document that is not a stage result is read as a fit's estimates, and one whose schema is
    /// a stage result's but whose bytes are not one is refused, never read as a fit.
    #[test]
    fn a_document_is_told_apart_by_its_schema() {
        let not_json = FitDocument::from_json(b"{").unwrap_err().to_string();
        assert!(not_json.contains("not JSON"), "{not_json}");
        let bad_stage = format!("{{\"schema_version\": \"{STAGE_RESULT_SCHEMA}\"}}");
        let error = FitDocument::from_json(bad_stage.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(error.contains(STAGE_RESULT_SCHEMA), "{error}");
        let not_a_fit = FitDocument::from_json(b"{\"latent_structure\": \"unknown\"}");
        assert!(not_a_fit.is_err());
    }

    /// A QSP calibration result (issue #329) is recognized by its schema and refused as a
    /// marginal fit under its own objective's name, never parsed as a fit's estimates; a document
    /// that borrows the schema with another objective, or none, is refused outright.
    #[test]
    fn a_qsp_calibration_result_is_refused_by_its_objective_name() {
        use crate::deterministic_calibration::{
            DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, WEIGHTED_RESIDUAL_COST_NAME,
        };
        let mut texts = std::collections::BTreeSet::new();
        for name in [
            DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME,
            WEIGHTED_RESIDUAL_COST_NAME,
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "schema_version": QSP_FIT_RESULT_SCHEMA,
                "header": {"objective_name": name},
                "estimates": {}
            }))
            .unwrap();
            let document = FitDocument::from_json(&bytes).unwrap();
            assert_eq!(document.objective_name(), name);
            assert!(document.stage().is_none());
            let refused = document.into_marginal_fit().unwrap_err();
            assert_eq!(refused.kind, RefusedDocument::DeterministicCalibration);
            let text = refused.describe("fit.json");
            assert!(text.starts_with("fit.json is a "), "{text}");
            assert!(text.contains(name), "{text}");
            assert!(text.contains("#329"), "{text}");
            assert!(texts.insert(text));
        }
        // The wording differs from every stage kind's.
        for kind in StageKind::ALL {
            let stage = NotAMarginalFit {
                kind: RefusedDocument::Stage(kind),
                objective_name: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME.into(),
            };
            assert!(!texts.contains(&stage.describe("fit.json")));
        }
        for header in [
            serde_json::json!({"objective_name": "LaplaceContinuous"}),
            serde_json::json!({}),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "schema_version": QSP_FIT_RESULT_SCHEMA,
                "header": header,
            }))
            .unwrap();
            let error = FitDocument::from_json(&bytes).unwrap_err().to_string();
            assert!(error.contains(QSP_FIT_RESULT_SCHEMA), "{error}");
        }
    }
}
