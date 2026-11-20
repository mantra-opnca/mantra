//! Warm starts by declared parameter transfer (issue #274, workflow 4; `initialized_from`). The
//! estimates of a completed fit attempt are written into the structure of a target revision,
//! by stable id with explicit renames, on the package's declared scale, and the result is a new
//! revision that records the attempt, the target it kept the structure of, every value it took,
//! what kept its declared value, what had no place, and the source's standing. A transfer is
//! neither structural descent from the source's model nor a prior.

use crate::authoring::revision_bytes;
use crate::manifests::ModelRevision;
use crate::provenance::{Capture, Derivation, TransferSourceStatus};
use crate::register::{register_model, Recorder};
use crate::store::{PayloadState, Store, StoreError};
use mantra_fit::stage::{StagePayload, StageResult};
use mantra_fit::{AnyFitResult, FitResult};
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use mantra_model::estimate_transfer::{
    transfer_estimates, EstimateTransferError, EstimateTransferRequest,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, StoreError>;

pub use mantra_model::estimate_transfer::Unmatched;

/// The declared transfer request.
#[derive(Debug, Clone)]
pub struct TransferRequest {
    /// Renames, source id to target id (parameters and random effects).
    pub mappings: BTreeMap<String, String>,
    /// Restricts the transfer to these target ids (parameters and `omega(ROW,COLUMN)` cells);
    /// every other target value keeps its declaration. None transfers everything that matches.
    pub only: Option<BTreeSet<String>>,
    pub unmatched: Unmatched,
    /// Accept a source fit that did not converge; recorded in the source status.
    pub allow_unconverged: bool,
}

fn invalid(message: impl Into<String>) -> StoreError {
    StoreError::Invalid(message.into())
}

/// An attempt's recorded fit estimates, with the SHA-256 (hex) of the artifact they were read
/// from: what a population search's seed taken from an attempt is checked against (issue #306).
/// The same rules as a transfer's source: a fit that wrote a result, not a failed one. A
/// first-order recovery stage's attempt has no marginal fit and is refused by name (issue #305),
/// and so is the fit of an occasion- or group-level plan, whose estimates are another fitter's
/// (issue #315).
pub fn fit_estimates_of(store: &Store, attempt_id: &str) -> Result<(FitResult, String)> {
    let (source, _, digest) = source_fit(store, attempt_id)?;
    let structured = |fit: &AnyFitResult| {
        invalid(format!(
            "attempt {attempt_id} is the fit of {} plans; its estimates are read here only from \
             the fit of a single-level plan (issue #315)",
            fit.latent_structure().name()
        ))
    };
    match source {
        SourceFit::Marginal(result) => match *result {
            AnyFitResult::SingleLevel(result) => Ok((*result, digest)),
            other => Err(structured(&other)),
        },
        SourceFit::Stage(stage) => match stage.payload {
            StagePayload::MarginalFit(result) => Ok((*result, digest)),
            StagePayload::StructuredFit(fit) => Err(structured(&fit)),
            StagePayload::FirstOrderGaussian(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} stage, which has no marginal fit estimates \
                 (issue #305)",
                stage.header.objective_name
            ))),
            StagePayload::IterativeTwoStage(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} stage, which has no marginal fit estimates \
                 (issue #307)",
                stage.header.objective_name
            ))),
            StagePayload::ImportanceEvaluation(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} evaluation, which has no fit estimates (issue #54)",
                stage.header.objective_name
            ))),
            StagePayload::Saem(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} stage, which has no marginal fit estimates \
                 (issue #54)",
                stage.header.objective_name
            ))),
            StagePayload::ImportanceEm(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} stage, which has no marginal fit estimates \
                 (issue #304)",
                stage.header.objective_name
            ))),
            StagePayload::PosteriorSample(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} posterior sample: draws, never estimates, so it \
                 has no marginal fit estimates to transfer (issue #304)",
                stage.header.objective_name
            ))),
            StagePayload::SupportDistribution(_) => Err(invalid(format!(
                "attempt {attempt_id} is a {} support distribution: a discrete distribution of \
                 the random effects with no Omega, so it has no marginal fit estimates to \
                 transfer (issue #304)",
                stage.header.objective_name
            ))),
        },
    }
}

/// The latent seed a stage attempt handed over, if its result carries one (issue #307: an
/// iterative two-stage stage's modes, which a later stage's attempt reconverges and verifies).
pub fn latent_seed_of(
    store: &Store,
    attempt_id: &str,
) -> Result<Option<mantra_fit::stage::LatentSeed>> {
    let (source, _, _) = source_fit(store, attempt_id)?;
    Ok(match source {
        SourceFit::Marginal(_) => None,
        SourceFit::Stage(stage) => stage.header.latent_seed,
    })
}

/// Where a fit attempt left its own objective: whether it converged and whether its reported
/// point is a complete finite evaluation (issue #305: what a pipeline's continuation policy
/// reads before a transfer from it).
pub fn fit_standing_of(store: &Store, attempt_id: &str) -> Result<(bool, bool)> {
    let (source, _, _) = source_fit(store, attempt_id)?;
    Ok(match &source {
        SourceFit::Marginal(result) => (result.converged(), result.objective().is_finite()),
        SourceFit::Stage(stage) => (stage.header.converged, stage.header.finite_accepted_point),
    })
}

/// What a fit attempt recorded: a marginal fit's estimates (`fit_estimates`, read by its
/// `latent_structure` tag, issue #315) or a stage result (`fit_stage_result`, issue #305).
enum SourceFit {
    Marginal(Box<AnyFitResult>),
    Stage(Box<StageResult>),
}

impl SourceFit {
    fn model(&self) -> &mantra_model::ScientificModel {
        match self {
            Self::Marginal(result) => result.model(),
            Self::Stage(stage) => &stage.header.model,
        }
    }

    fn converged(&self) -> bool {
        match self {
            Self::Marginal(result) => result.converged(),
            Self::Stage(stage) => stage.header.converged,
        }
    }
}

/// The fit result an attempt recorded, with its standing and its artifact's digest.
fn source_fit(
    store: &Store,
    attempt_id: &str,
) -> Result<(SourceFit, TransferSourceStatus, String)> {
    let attempt = store.attempt(attempt_id)?;
    let analysis = store.analysis(&attempt.analysis_id)?;
    if analysis.command != "fit" {
        return Err(invalid(format!(
            "attempt {attempt_id} is a `{}`, not a fit; only a fit's estimates are transferred",
            analysis.command
        )));
    }
    // A partial attempt wrote a result that did not reach its stopping rule; the convergence
    // rule below and the request's declared policy decide whether it is a start.
    if !matches!(
        attempt.execution.state,
        JobState::Completed | JobState::Partial
    ) {
        return Err(invalid(format!(
            "attempt {attempt_id} is {}; a transfer takes a fit that wrote its result",
            attempt.execution.state.word()
        )));
    }
    if attempt.scientific_status == Some(RunBundleStatus::Failed) {
        return Err(invalid(format!(
            "attempt {attempt_id}'s result is failed; a failed fit is not a start"
        )));
    }
    let run_id = attempt
        .run_id
        .clone()
        .ok_or_else(|| invalid(format!("attempt {attempt_id} recorded no result")))?;
    let run = store.run(&run_id)?;
    let estimates = run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates" || a.kind == "fit_stage_result")
        .ok_or_else(|| invalid(format!("run {run_id} has no fit_estimates artifact")))?;
    if store.payload_state(&estimates.digest) != PayloadState::Present {
        return Err(invalid(format!(
            "{} of run {run_id} is {}",
            estimates.path,
            store.payload_state(&estimates.digest).word()
        )));
    }
    let bytes = store.read_object(&estimates.digest)?;
    let execution = attempt.execution.state.word().to_string();
    let scientific_status = attempt
        .scientific_status
        .and_then(|s| serde_json::to_value(s).ok())
        .and_then(|v| v.as_str().map(String::from));
    if estimates.kind == "fit_stage_result" {
        let stage: StageResult = serde_json::from_slice(&bytes)
            .map_err(|e| {
                invalid(format!(
                    "{} does not parse as a stage result: {e}",
                    estimates.path
                ))
            })
            .and_then(|stage: StageResult| {
                stage
                    .verified()
                    .map_err(|e| invalid(format!("{}: {e}", estimates.path)))
            })?;
        let status = TransferSourceStatus {
            execution,
            scientific_status,
            converged: stage.header.converged,
            objective: stage.header.objective_name.clone(),
            conditional_hessian_flagged: stage
                .any_fit()
                .and_then(|fit| {
                    fit.conditional_hessian_audit()
                        .map(|a| a.flagged.len() as u64)
                })
                .unwrap_or(0),
            accepted_unconverged: false,
            terminal_reason: Some(stage.header.terminal_reason.clone()),
            finite_accepted_point: Some(stage.header.finite_accepted_point),
        };
        return Ok((
            SourceFit::Stage(Box::new(stage)),
            status,
            estimates.digest.hex.clone(),
        ));
    }
    let result = AnyFitResult::from_json(&bytes).map_err(|e| {
        invalid(format!(
            "{} does not parse as a fit result: {e}",
            estimates.path
        ))
    })?;
    let status = TransferSourceStatus {
        execution,
        scientific_status,
        converged: result.converged(),
        objective: result.objective_name(),
        conditional_hessian_flagged: result
            .conditional_hessian_audit()
            .map(|a| a.flagged.len() as u64)
            .unwrap_or(0),
        accepted_unconverged: false,
        terminal_reason: None,
        finite_accepted_point: None,
    };
    Ok((
        SourceFit::Marginal(Box::new(result)),
        status,
        estimates.digest.hex.clone(),
    ))
}

/// Writes the estimates of fit attempt `attempt` into the structure of revision `target` under
/// `request` and records the result as `initialized_from` the attempt with `base` the target.
pub fn transfer_parameters(
    store: &Store,
    attempt: &str,
    target: &str,
    request: &TransferRequest,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let (result, mut status, _) = source_fit(store, attempt)?;
    if !result.converged() {
        if !request.allow_unconverged {
            return Err(invalid(format!(
                "attempt {attempt}'s fit did not converge; a transfer from it is refused unless \
                 the request accepts an unconverged source"
            )));
        }
        // A stage that stopped short of convergence is a start only where its point is a
        // complete finite evaluation of its own objective (issue #305).
        if status.finite_accepted_point == Some(false) {
            return Err(invalid(format!(
                "attempt {attempt}'s stage stopped without a finite accepted point ({}); it is no \
                 start",
                status.terminal_reason.as_deref().unwrap_or("unknown")
            )));
        }
        status.accepted_unconverged = true;
    }
    let source = serde_json::to_value(result.model()).map_err(|e| invalid(e.to_string()))?;
    let target_revision = store.revision(target)?;
    let document: Value = serde_json::to_value(
        mantra_model::load_model_package(&revision_bytes(store, &target_revision)?)
            .map_err(|e| invalid(format!("target {target}: {e}")))?
            .package,
    )
    .map_err(|e| invalid(e.to_string()))?;
    let shared = EstimateTransferRequest {
        mappings: request.mappings.clone(),
        only: request.only.clone(),
        unmatched: request.unmatched,
    };
    let outcome = transfer_estimates(&source, document, &shared).map_err(|error| match error {
        EstimateTransferError::Invalid(message) => invalid(message),
        EstimateTransferError::NothingTaken => invalid(format!(
            "attempt {attempt} has no value for any parameter of {target}; nothing to transfer"
        )),
    })?;
    let bytes = outcome.bytes.clone();
    register_model(
        store,
        &bytes,
        Derivation::InitializedFrom {
            attempt: attempt.to_string(),
            base: target_revision.revision_id,
            transfer: outcome.record(&shared, Some(status)),
        },
        Capture::Recorded,
        note,
        recorder,
    )
}

/// What a prior made from an attempt reads (issue #202, `docs/project-contract.md` section 11): its
/// fit estimates and its parameter-uncertainty report, each by the digest the run record names,
/// with the events' digest and the engine version.
pub struct AttemptPriorSource {
    pub fit: FitResult,
    pub report: mantra_fit::ParameterUncertaintyReport,
    pub estimates_sha256: String,
    pub uncertainty_sha256: String,
    pub events_sha256: String,
    pub engine_version: String,
}

/// The fit and its qualified uncertainty artifact an attempt recorded, by digest; refused where the
/// run recorded no uncertainty report (a point estimate alone is not a prior).
pub fn prior_source_of(store: &Store, attempt_id: &str) -> Result<AttemptPriorSource> {
    let (fit, estimates_sha256) = fit_estimates_of(store, attempt_id)?;
    let attempt = store.attempt(attempt_id)?;
    let run_id = attempt
        .run_id
        .clone()
        .ok_or_else(|| invalid(format!("attempt {attempt_id} recorded no result")))?;
    let run = store.run(&run_id)?;
    let report = run
        .artifacts
        .iter()
        .find(|a| a.kind == "parameter_uncertainty_report")
        .ok_or_else(|| {
            invalid(format!(
                "run {run_id} recorded no parameter_uncertainty_report: a point estimate alone is \
                 not a prior (issue #202)"
            ))
        })?;
    if store.payload_state(&report.digest) != PayloadState::Present {
        return Err(invalid(format!(
            "{} of run {run_id} is {}",
            report.path,
            store.payload_state(&report.digest).word()
        )));
    }
    let bytes = store.read_object(&report.digest)?;
    let parsed: mantra_fit::ParameterUncertaintyReport = serde_json::from_slice(&bytes)
        .map_err(|e| invalid(format!("{} does not parse: {e}", report.path)))?;
    Ok(AttemptPriorSource {
        fit,
        report: parsed,
        estimates_sha256,
        uncertainty_sha256: report.digest.hex.clone(),
        events_sha256: run.events.digest.hex.clone(),
        engine_version: run.engine_version.clone(),
    })
}
