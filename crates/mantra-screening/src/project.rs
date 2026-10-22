//! Recording a screening into a project store (issue #50): every fitted candidate becomes a
//! model revision derived from the base revision by its typed operations, a `fit` analysis over
//! the screening's view, a run record of its fit and a completed attempt; the project's own
//! comparison is then computed over those attempts (its body is the one the report embeds) and
//! recorded, and a decision is recorded from the main policy's outcome. Nothing is weakened: the
//! project comparison runs its own loader over the recorded runs.

use std::collections::BTreeMap;

use mantra_interop::bundle::{BundleEnvironment, RunBundleBuilder, RunBundleStatus};
use mantra_jobs::{JobId, JobState};
use mantra_project::decision::{DecisionInput, Exclusion, Outcome};
use mantra_project::register::runtime_of_flags;
use mantra_project::{
    compare, decide as project_decide, layout, publish_run, record_analysis, register_model,
    AnalysisInputs, Attempt, Capture, DataView, Derivation, Digest, ExecutionRecord, ModelRevision,
    Recorder, Store, StoreError, ATTEMPT_SCHEMA,
};
use mantra_types::{MantraError, Result};
use sha2::{Digest as _, Sha256};

use crate::candidates::candidate_id_of_hash;
use crate::policy::{Classification, DecisionOutcome};
use crate::report::ScreeningReport;

/// What the project recorded of a screening.
#[derive(Debug, Clone, Default)]
pub struct RecordedScreening {
    /// Candidate id to revision id.
    pub revisions: BTreeMap<String, String>,
    /// Candidate id to attempt id.
    pub attempts: BTreeMap<String, String>,
    pub comparison: Option<String>,
    pub decision: Option<String>,
}

fn store_error(error: StoreError) -> MantraError {
    MantraError::Validation(error.to_string())
}

/// The base revision and the view the screening ran over, found by the base package's semantic
/// hash and the events object's digest.
pub fn locate(
    store: &Store,
    base_semantic_hash: &str,
    events_bytes: &[u8],
) -> Result<(ModelRevision, DataView)> {
    let revision = store
        .list_ids(layout::REVISIONS_DIR)
        .map_err(store_error)?
        .into_iter()
        .filter_map(|id| store.revision(&id).ok())
        .find(|r| r.model.semantic_hash == base_semantic_hash)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "no revision of the project has semantic hash {base_semantic_hash}; register the \
                 base package first"
            ))
        })?;
    let events_digest = Digest::sha256(
        format!("{:x}", Sha256::digest(events_bytes)),
        events_bytes.len() as u64,
    );
    let view = store
        .list_ids(layout::VIEWS_DIR)
        .map_err(store_error)?
        .into_iter()
        .filter_map(|id| store.view(&id).ok())
        .find(|v| v.effective.digest == events_digest)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "no view of the project has effective data {}; register the events first",
                events_digest.hex
            ))
        })?;
    Ok((revision, view))
}

/// The inputs a recording needs beside the store.
pub struct RecordingInputs<'a> {
    pub report: &'a ScreeningReport,
    /// The bundle artifacts by published path (`candidates/<id>.model.json`, `.fit.json`).
    pub artifacts: &'a BTreeMap<String, Vec<u8>>,
    pub base_revision: &'a ModelRevision,
    pub view: &'a DataView,
    pub events_bytes: &'a [u8],
    pub events_schema_version: &'a str,
    pub request_bytes: &'a [u8],
    pub policy_bytes: &'a [u8],
    pub config_bytes: &'a [u8],
    /// The occasion-aware fitter's configuration, where the request declares one; recorded as an
    /// occasion-level candidate's `fit_configuration`.
    pub occasion_config_bytes: Option<&'a [u8]>,
    pub environment: &'a BundleEnvironment,
    /// The screening's own attempt: the candidates' attempt ids derive from it.
    pub attempt: &'a JobId,
    pub created_at: &'a str,
    pub recorder: &'a Recorder,
}

/// Records the screening's fitted candidates, comparison and decision.
pub fn record_screening(store: &Store, inputs: &RecordingInputs<'_>) -> Result<RecordedScreening> {
    let report = inputs.report;
    let mut recorded = RecordedScreening::default();
    let parent = inputs.attempt.as_str();
    // `<command>-<yyyymmdd>-<hhmmss>-<4 hex>`: the candidate's attempt keeps the date, time
    // and hex of the screening's and names the candidate in the command part.
    let tail: Vec<&str> = parent.rsplitn(4, '-').collect();
    if tail.len() != 4 {
        return Err(MantraError::Validation(format!(
            "attempt id {parent} is not a job id"
        )));
    }
    let (hex, time, date) = (tail[0], tail[1], tail[2]);

    for record in report.ledger.iter().filter(|r| r.fitted()) {
        let id = &record.candidate_id;
        let model_bytes = inputs
            .artifacts
            .get(&format!("candidates/{id}.model.json"))
            .ok_or_else(|| MantraError::Validation(format!("no package artifact for {id}")))?;
        let fit_bytes = inputs
            .artifacts
            .get(&format!("candidates/{id}.fit.json"))
            .ok_or_else(|| MantraError::Validation(format!("no fit artifact for {id}")))?;
        // An occasion-level candidate is a `fit-occasion` analysis whose estimates are the
        // occasion-aware fitter's own result.
        let occasion = mantra_model::load_model_package(model_bytes)
            .map_err(|e| MantraError::Validation(e.to_string()))?
            .package
            .scientific_model
            .random_effects
            .iter()
            .any(|b| matches!(b.level, mantra_model::RandomEffectLevel::Occasion(_)));
        let command = if occasion { "fit-occasion" } else { "fit" };
        let derivation = &record.derivations[0];
        let revision = if derivation.operations.is_empty() && derivation.composition.is_none() {
            inputs.base_revision.clone()
        } else {
            let derivation = match &derivation.composition {
                Some(_) => Derivation::TransformedFrom {
                    source: inputs.base_revision.revision_id.clone(),
                    operations: derivation.operations.clone(),
                    diff: derivation.diff.clone(),
                },
                None => Derivation::TransformedFrom {
                    source: inputs.base_revision.revision_id.clone(),
                    operations: derivation.operations.clone(),
                    diff: derivation.diff.clone(),
                },
            };
            register_model(
                store,
                model_bytes,
                derivation,
                Capture::Recorded,
                Some(format!(
                    "screening candidate {id} ({})",
                    record.derivations[0].canonical()
                )),
                inputs.recorder,
            )
            .map_err(store_error)?
        };
        recorded
            .revisions
            .insert(id.clone(), revision.revision_id.clone());
        let analysis = record_analysis(
            store,
            &AnalysisInputs {
                command: command.into(),
                revision: &revision,
                view: inputs.view,
                requests: BTreeMap::from([(
                    "screening_request".to_string(),
                    inputs.request_bytes.to_vec(),
                )]),
                runtime_policy: inputs.policy_bytes.to_vec(),
                arguments: Vec::new(),
                engine_version: env!("CARGO_PKG_VERSION").into(),
                events_schema_version: inputs.events_schema_version.into(),
            },
        )
        .map_err(store_error)?;
        let serialization = |e: serde_json::Error| MantraError::Serialization(e.to_string());
        let (converged, qualified, failures, subject_results, subject_kind) = if occasion {
            let fit: mantra_fit::occasion_fit::OccasionFitResult =
                serde_json::from_slice(fit_bytes).map_err(serialization)?;
            (
                fit.converged,
                fit.uncertainty
                    .as_ref()
                    .is_none_or(|u| u.qualification.qualified),
                fit.occasion_population_evaluation.failed_subjects,
                serde_json::to_vec_pretty(&fit.occasion_population_evaluation)
                    .map_err(serialization)?,
                "occasion_population_evaluation",
            )
        } else {
            let fit: mantra_fit::FitResult =
                serde_json::from_slice(fit_bytes).map_err(serialization)?;
            (
                fit.converged,
                fit.uncertainty
                    .as_ref()
                    .is_none_or(|u| u.qualification.qualified),
                fit.population_evaluation.failures.len(),
                serde_json::to_vec_pretty(&fit.population_evaluation).map_err(serialization)?,
                "population_evaluation",
            )
        };
        let status = if converged && qualified {
            RunBundleStatus::Success
        } else {
            RunBundleStatus::Partial
        };
        let config_bytes = if occasion {
            inputs.occasion_config_bytes.ok_or_else(|| {
                MantraError::Validation(format!(
                    "{id} is an occasion-level candidate and the recording has no occasion-aware \
                     fit configuration"
                ))
            })?
        } else {
            inputs.config_bytes
        };
        let candidate_hex = &id[id.len().saturating_sub(4)..];
        let attempt_id = JobId::parse(&format!(
            "screen-{}-{date}-{time}-{hex}",
            candidate_id_of_hash(record.semantic_hash.as_deref().unwrap_or(candidate_hex))
                .trim_start_matches("cand:")
        ))
        .map_err(MantraError::Validation)?;
        let builder = RunBundleBuilder::new(
            attempt_id.as_str().to_string(),
            command,
            status,
            inputs.environment.clone(),
            model_bytes.clone(),
            inputs.events_bytes.to_vec(),
            inputs.policy_bytes.to_vec(),
        )
        .with_artifact(
            "estimates",
            "estimates.json",
            "fit_estimates",
            fit_bytes.clone(),
        )
        .with_artifact(
            "configuration",
            "configuration.json",
            "fit_configuration",
            config_bytes.to_vec(),
        )
        .with_artifact(
            "subject-results",
            "subject-results.json",
            subject_kind,
            subject_results,
        )
        .with_counts(failures + usize::from(!qualified), failures);
        let published = publish_run(store, &builder, &attempt_id, inputs.created_at.to_string())
            .map_err(store_error)?;
        let attempt = Attempt {
            schema_version: ATTEMPT_SCHEMA.into(),
            attempt_id: attempt_id.as_str().to_string(),
            analysis_id: analysis.analysis_id.clone(),
            fingerprint: analysis.fingerprint.clone(),
            job: None,
            execution: ExecutionRecord {
                state: match status {
                    RunBundleStatus::Success => JobState::Completed,
                    RunBundleStatus::Partial => JobState::Partial,
                    RunBundleStatus::Failed => JobState::Failed,
                },
                started_at: Some(inputs.created_at.to_string()),
                ended_at: Some(inputs.created_at.to_string()),
                exit: None,
            },
            environment: inputs.environment.clone(),
            runtime: runtime_of_flags(&inputs.environment.cli_args),
            scientific_status: Some(status),
            warnings_count: published.manifest.warnings_count as u64,
            failures_count: published.manifest.failures_count as u64,
            run_id: Some(published.record.run_id.clone()),
            reused_from: None,
            failure: None,
            external: None,
        };
        store.record_attempt(&attempt).map_err(store_error)?;
        recorded
            .attempts
            .insert(id.clone(), attempt_id.as_str().to_string());
    }

    // The project's comparison over the recorded attempts, reference first.
    let Some(reference) = report
        .provenance
        .reference
        .as_ref()
        .and_then(|r| recorded.attempts.get(r))
        .cloned()
    else {
        return Ok(recorded);
    };
    let candidates: Vec<String> = report
        .ledger
        .iter()
        .filter_map(|r| recorded.attempts.get(&r.candidate_id))
        .filter(|a| **a != reference)
        .cloned()
        .collect();
    if candidates.is_empty() {
        return Ok(recorded);
    }
    let comparison = compare(
        store,
        &reference,
        &candidates,
        Some(format!(
            "screening {} under {}/{}",
            report.request_hash,
            report.decisions.main.policy.id,
            report.decisions.main.policy.version
        )),
        inputs.recorder,
    )
    .map_err(store_error)?;
    store.record_comparison(&comparison).map_err(store_error)?;
    recorded.comparison = Some(comparison.comparison_id.clone());

    let main = &report.decisions.main;
    let attempt_of = |candidate: &str| recorded.attempts.get(candidate).cloned();
    let exclusions: Vec<Exclusion> = main
        .classification
        .iter()
        .filter_map(|(candidate, class)| {
            let attempt_id = attempt_of(candidate)?;
            match class {
                Classification::Gated { failed_gates } => Some(Exclusion {
                    attempt_id,
                    reason: format!(
                        "failed gates: {}",
                        failed_gates
                            .iter()
                            .map(|g| g.word())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                }),
                Classification::NotRetained => Some(Exclusion {
                    attempt_id,
                    reason: "behind the leader by the objective margin and separated from it"
                        .into(),
                }),
                Classification::UnsupportedExtension { of } => Some(Exclusion {
                    attempt_id,
                    reason: format!(
                        "an extension of {of} not ahead of it by the objective margin: its added \
                         structure is unsupported"
                    ),
                }),
                _ => None,
            }
        })
        .collect();
    let (outcome, rationale) = match &main.outcome {
        DecisionOutcome::Preferred {
            candidates,
            class: None,
        } if candidates.len() == 1 => match attempt_of(&candidates[0]) {
            Some(attempt_id) => (
                Outcome::Selected { attempt_id },
                format!(
                    "preferred by {}/{}: {}",
                    main.policy.id,
                    main.policy.version,
                    main.rationale.join("; ")
                ),
            ),
            None => (
                Outcome::Indeterminate,
                "the preferred candidate was not recorded".into(),
            ),
        },
        DecisionOutcome::Preferred { class, .. } => (
            Outcome::Indeterminate,
            format!(
                "preferred as a predeclared equivalence class {}; a project decision selects one \
                 attempt, so the class is recorded here and the screening report names its \
                 members: {}",
                class.clone().unwrap_or_default(),
                main.rationale.join("; ")
            ),
        ),
        DecisionOutcome::PlausibleAlternatives { .. } => (
            Outcome::Indeterminate,
            format!(
                "plausible alternatives remain under {}/{}: {}",
                main.policy.id,
                main.policy.version,
                main.rationale.join("; ")
            ),
        ),
        DecisionOutcome::GeometricallyIndeterminate { .. } => (
            Outcome::Indeterminate,
            format!(
                "geometrically indeterminate under {}/{} ({}): {}",
                main.policy.id,
                main.policy.version,
                main.reasons
                    .iter()
                    .map(|r| format!("{r:?}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                main.rationale.join("; ")
            ),
        ),
    };
    let decision = project_decide(
        store,
        DecisionInput {
            comparison: comparison.comparison_id.clone(),
            exclusions,
            criteria: vec![
                format!("policy {}/{}", main.policy.id, main.policy.version),
                format!(
                    "objective margin {}",
                    main.thresholds.objective_margin.unwrap_or(0.0)
                ),
                format!(
                    "separation threshold {}",
                    main.thresholds.separation_threshold.unwrap_or(0.0)
                ),
                format!("screening request {}", report.request_hash),
            ],
            outcome,
            rationale,
            supersedes: None,
        },
        inputs.recorder,
    )
    .map_err(store_error)?;
    store.record_decision(&decision).map_err(store_error)?;
    recorded.decision = Some(decision.decision_id.clone());
    Ok(recorded)
}
