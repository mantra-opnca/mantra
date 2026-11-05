//! Per-subject `population_mixture` classification (issue #175): reshapes the per-class posterior
//! probabilities `evaluate_subject_seeded_mixture` already computes (carried on
//! `SubjectEvaluation::mixture`) into a report-focused view — the mixture analogue of
//! `hidden_markov_decoding`'s state-posterior report, and the direct implementation of the paper's
//! (Krzyzanski 2026) Fig. 5 (per-subject MAP class, and a class-count histogram over subjects).

use crate::PopulationEvaluation;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MIXTURE_CLASSIFICATION_REPORT_SCHEMA: &str =
    "mantra.mixture-classification-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectClassification {
    pub subject: SubjectId,
    /// `P(k | y_i)` for every declared class, keyed by class id.
    pub posterior_probabilities: BTreeMap<SemanticId, f64>,
    /// The class with the highest posterior probability.
    pub map_class: SemanticId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureClassificationReport {
    pub schema_version: String,
    pub mixture: SemanticId,
    /// Declared class ids, in model order.
    pub classes: Vec<SemanticId>,
    pub subjects: Vec<SubjectClassification>,
    /// Number of subjects whose MAP class is each declared class — the paper's Fig. 5 histogram.
    pub class_counts: BTreeMap<SemanticId, usize>,
}

/// Builds a [`MixtureClassificationReport`] from an already-computed [`PopulationEvaluation`]
/// (e.g. from `evaluate_population`/`evaluate_population_with_cache`) against a plan that declares
/// a `population_mixture`. Errors if the plan declares none, or if a subject's own evaluation
/// carries no mixture detail (an internal-consistency check: every subject evaluated against a
/// mixture-bearing plan always gets one, from `evaluate_subject_seeded_mixture`).
pub fn compute_mixture_classification(
    model: &ExecutableModelPlan,
    evaluation: &PopulationEvaluation,
) -> Result<MixtureClassificationReport> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(
            "compute_mixture_classification requires a population_mixture model".into(),
        )
    })?;
    let classes: Vec<SemanticId> = mixture.classes.iter().map(|c| c.id.clone()).collect();
    let mut class_counts: BTreeMap<SemanticId, usize> =
        classes.iter().cloned().map(|id| (id, 0)).collect();
    let mut subjects = Vec::with_capacity(evaluation.subjects.len());
    for subject_eval in &evaluation.subjects {
        let Some(detail) = &subject_eval.mixture else {
            return Err(MantraError::Numerical(format!(
                "subject {} was evaluated against a population_mixture plan but carries no \
mixture detail; this is an internal error",
                subject_eval.subject.0
            )));
        };
        let posterior_probabilities = detail
            .classes
            .iter()
            .map(|class_eval| (class_eval.class.clone(), class_eval.posterior_probability))
            .collect();
        *class_counts.entry(detail.map_class.clone()).or_insert(0) += 1;
        subjects.push(SubjectClassification {
            subject: subject_eval.subject.clone(),
            posterior_probabilities,
            map_class: detail.map_class.clone(),
        });
    }
    Ok(MixtureClassificationReport {
        schema_version: MIXTURE_CLASSIFICATION_REPORT_SCHEMA.into(),
        mixture: mixture.id.clone(),
        classes,
        subjects,
        class_counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_plan_without_a_population_mixture() {
        // A minimal, real (non-mixture) plan is unnecessary here: `compute_mixture_classification`
        // checks `model.population_mixture` before touching anything else, so a default-shaped
        // evaluation is enough to exercise the rejection path.
        let evaluation = PopulationEvaluation {
            frem: None,
            marginal_approximation: None,
            objective_name: "LaplaceContinuous".into(),
            status: crate::PopulationStatus::Converged,
            objective: Some(0.0),
            total_subjects: 0,
            evaluated_subjects: 0,
            failed_subjects: 0,
            subjects: Vec::new(),
            failures: Vec::new(),
            population_failure: None,
            source: None,
            objective_decomposition: None,
            latent_effects: Vec::new(),
        };
        let model = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let error = compute_mixture_classification(&model, &evaluation).unwrap_err();
        assert!(error.to_string().contains("requires a population_mixture"));
    }
}
