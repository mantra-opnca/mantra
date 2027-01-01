//! Individual latent effects read from a versioned artifact (issue #255): a subject's conditional
//! modes from a `mantra diagnostics` report, a `mantra evaluate-population` evaluation or a fit's
//! own evaluation. Every reading is checked before it is used — the artifact records the model the
//! metrics run on (its semantic hash), the latent effects are the model's in order and dimension,
//! the subject is named explicitly, its mode converged and is a single-level one — and the report
//! records where the effects came from. EBEs are never reconstructed from observations.

use crate::derived_metrics::compute::{level_groups, SubjectLatent};
use crate::derived_metrics::report::IndividualEffectProvenance;
use crate::diagnostics::{PopulationDiagnostics, DIAGNOSTICS_REPORT_SCHEMA};
use crate::output_trace::EvaluationArtifact;
use crate::PopulationEvaluation;
use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

/// Latent effects resolved from an artifact, with their provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct IndividualEffects {
    /// The subject's effects at every level the model has.
    pub latent: SubjectLatent,
    pub provenance: IndividualEffectProvenance,
}

fn labels(model: &ExecutableModelPlan) -> Vec<String> {
    model.eta_ids.iter().map(|id| id.0.clone()).collect()
}

fn check_hash(recorded: &str, model_hash: &str, what: &str) -> Result<()> {
    if recorded != model_hash {
        return Err(MantraError::Validation(format!(
            "{what} records model hash {recorded}, not the model the metrics run on ({model_hash}): \
             conditional modes are conditional on the parameters they were computed at, so pass \
             that model (for a fit, the fitted package)"
        )));
    }
    Ok(())
}

fn has_other_levels(model: &ExecutableModelPlan) -> bool {
    model.occasion_block.is_some() || !model.group_chain.is_empty()
}

/// A subject's effects at every level of an occasion-, period- or group-level model (issue #512),
/// from the evaluation `evaluate-population` writes for it or the one a fit holds.
pub fn individual_effects_from_level_evaluation(
    artifact: &EvaluationArtifact<'_>,
    model: &ExecutableModelPlan,
    model_hash: &str,
    events: &SubjectEvents,
    artifact_kind: &str,
    artifact_sha256: &str,
) -> Result<IndividualEffects> {
    let subject = events.subject.0.as_str();
    let recorded = artifact.model_hash.as_deref().ok_or_else(|| {
        MantraError::Validation(format!(
            "the {artifact_kind} records no model hash, so the model its modes were computed at \
             cannot be checked; write it with `mantra evaluate-population`"
        ))
    })?;
    check_hash(recorded, model_hash, &format!("the {artifact_kind}"))?;
    let entry = artifact
        .evaluation
        .subject(model, subject)?
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "the {artifact_kind} holds no modes of subject {subject}"
            ))
        })?;
    if !entry.converged {
        return Err(MantraError::Validation(format!(
            "subject {subject}'s conditional-mode search did not converge: it is not an \
             empirical Bayes estimate"
        )));
    }
    let (q, r, s) = (
        model.eta_dimension(),
        model.kappa_dimension(),
        model.period_dimension(),
    );
    let (occasions, periods) = level_groups(model, events)?;
    if entry.mode.len() != q + r * occasions + s * periods
        || entry.mode.iter().any(|v| !v.is_finite())
    {
        return Err(MantraError::Validation(format!(
            "subject {subject}'s conditional mode has {} entries; the model has {q} subject-level \
             effects, {r} in each of {occasions} occasion group(s) and {s} in each of {periods} \
             period group(s)",
            entry.mode.len()
        )));
    }
    let blocks = |from: usize, width: usize, count: usize| -> Vec<Vec<f64>> {
        (0..count)
            .map(|k| entry.mode[from + k * width..from + (k + 1) * width].to_vec())
            .collect()
    };
    let latent = SubjectLatent {
        eta: entry.mode[..q].to_vec(),
        occasion: blocks(q, r, occasions),
        period: blocks(q + r * occasions, s, periods),
        group: entry.group.clone().unwrap_or_default(),
    };
    Ok(IndividualEffects {
        provenance: IndividualEffectProvenance {
            artifact_kind: artifact_kind.into(),
            artifact_sha256: artifact_sha256.into(),
            subject: subject.into(),
            artifact_model_hash: recorded.into(),
            eta_labels: labels(model),
            eta: latent.eta.clone(),
            occasion: latent.occasion.clone(),
            period: latent.period.clone(),
            group: latent.group.clone(),
            objective: None,
        },
        latent,
    })
}

fn check_eta(eta: &[f64], model: &ExecutableModelPlan, subject: &str) -> Result<()> {
    if eta.len() != model.eta_dimension() || eta.iter().any(|v| !v.is_finite()) {
        return Err(MantraError::Validation(format!(
            "subject {subject}'s conditional mode has {} entries ({} finite); the model has {} \
             latent effects",
            eta.len(),
            eta.iter().filter(|v| v.is_finite()).count(),
            model.eta_dimension()
        )));
    }
    Ok(())
}

/// A subject's modes from a diagnostics report.
pub fn individual_effects_from_diagnostics(
    report: &PopulationDiagnostics,
    model: &ExecutableModelPlan,
    model_hash: &str,
    subject: &str,
    artifact_sha256: &str,
) -> Result<IndividualEffects> {
    if report.schema_version != DIAGNOSTICS_REPORT_SCHEMA {
        return Err(MantraError::Validation(format!(
            "diagnostics report schema {} is not {DIAGNOSTICS_REPORT_SCHEMA}",
            report.schema_version
        )));
    }
    check_hash(&report.model_hash, model_hash, "the diagnostics report")?;
    if has_other_levels(model) {
        return Err(MantraError::Validation(
            "a diagnostics report holds a subject's own effects, and this model has occasion, \
             period or group effects too, which are never read as zero: give the \
             `evaluate-population` evaluation or the fit's estimates"
                .into(),
        ));
    }
    crate::reject_unassigned_mixture_class(model, "derived metrics")?;
    let recorded: Vec<String> = report
        .eta_shrinkage
        .iter()
        .map(|e| e.name.clone())
        .collect();
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "a diagnostics report holds each subject's effects in each class or covariate cell it \
             may be in, never one vector: give the `evaluate-population` evaluation"
                .into(),
        ));
    }
    if recorded != labels(model) {
        return Err(MantraError::Validation(format!(
            "the diagnostics report's latent effects {recorded:?} are not the model's {:?} in order",
            labels(model)
        )));
    }
    let entry = report
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .ok_or_else(|| {
            MantraError::Validation(format!("the diagnostics report has no subject {subject}"))
        })?;
    check_eta(&entry.eta, model, subject)?;
    Ok(IndividualEffects {
        latent: SubjectLatent {
            eta: entry.eta.clone(),
            ..SubjectLatent::default()
        },
        provenance: IndividualEffectProvenance {
            artifact_kind: report.schema_version.clone(),
            artifact_sha256: artifact_sha256.into(),
            subject: subject.into(),
            artifact_model_hash: report.model_hash.clone(),
            eta_labels: recorded,
            eta: entry.eta.clone(),
            occasion: Vec::new(),
            period: Vec::new(),
            group: Vec::new(),
            objective: None,
        },
    })
}

/// A subject's modes from a population evaluation. `recorded_hash` is the model hash the
/// evaluation was stamped with (`evaluate-population`'s `source`), or for a fit the fitted
/// package's hash, which the caller computes from the fit.
pub fn individual_effects_from_evaluation(
    evaluation: &PopulationEvaluation,
    recorded_hash: Option<&str>,
    model: &ExecutableModelPlan,
    model_hash: &str,
    subject: &str,
    artifact_kind: &str,
    artifact_sha256: &str,
) -> Result<IndividualEffects> {
    let recorded = recorded_hash
        .map(str::to_string)
        .or_else(|| evaluation.source.as_ref().map(|s| s.model_hash.clone()))
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "the {artifact_kind} records no model hash, so the model its modes were computed \
                 at cannot be checked; write it with `mantra evaluate-population`"
            ))
        })?;
    check_hash(&recorded, model_hash, &format!("the {artifact_kind}"))?;
    let entry = evaluation
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .ok_or_else(|| {
            MantraError::Validation(format!("the {artifact_kind} has no subject {subject}"))
        })?;
    // A FREM model's cells are recorded, and the metric reads the subject in its own (issue #512).
    if entry.mixture.is_some() && model.frem().is_none() {
        return Err(MantraError::Unsupported(
            "a population-mixture subject's mode is a class's; derived metrics take one latent \
             vector"
                .into(),
        ));
    }
    if !entry.converged {
        return Err(MantraError::Validation(format!(
            "subject {subject}'s conditional-mode search did not converge: it is not an \
             empirical Bayes estimate"
        )));
    }
    check_eta(&entry.eta, model, subject)?;
    Ok(IndividualEffects {
        latent: SubjectLatent {
            eta: entry.eta.clone(),
            ..SubjectLatent::default()
        },
        provenance: IndividualEffectProvenance {
            artifact_kind: artifact_kind.into(),
            artifact_sha256: artifact_sha256.into(),
            subject: subject.into(),
            artifact_model_hash: recorded,
            // The hash check makes the artifact's model this one, so its effects are these.
            eta_labels: labels(model),
            eta: entry.eta.clone(),
            occasion: Vec::new(),
            period: Vec::new(),
            group: Vec::new(),
            objective: Some(evaluation.objective_name.clone()),
        },
    })
}
