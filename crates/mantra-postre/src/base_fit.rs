//! The base fit a surface bank and the exact paths read (issue #367): a single-level fit, a
//! population mixture's included, or a fit with occasion-level effects. Either gives the same
//! four things: its model, the estimates' covariance, the modes the searches start from, and each
//! subject's Laplace term under a moved plan.

use std::collections::BTreeSet;

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware_with_cache, OccasionPopulationEvaluation,
    OccasionSubjectOutcome,
};
use mantra_engine::PopulationEvaluation;
use mantra_fit::fitted_modes::{FittedModes, FittedOccasionModes};
use mantra_fit::occasion_fit::OccasionFitResult;
use mantra_fit::uncertainty::MatrixSummary;
use mantra_fit::FitResult;
use mantra_model::held::HeldParameterRequest;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};

/// A base fit, by its latent structure.
#[derive(Clone, Copy)]
pub enum BaseFit<'a> {
    SingleLevel(&'a FitResult),
    Occasion(&'a OccasionFitResult),
}

impl<'a> From<&'a FitResult> for BaseFit<'a> {
    fn from(fit: &'a FitResult) -> Self {
        Self::SingleLevel(fit)
    }
}

impl<'a> From<&'a OccasionFitResult> for BaseFit<'a> {
    fn from(fit: &'a OccasionFitResult) -> Self {
        Self::Occasion(fit)
    }
}

impl<'a> BaseFit<'a> {
    pub fn model(&self) -> &'a ScientificModel {
        match self {
            Self::SingleLevel(fit) => &fit.model,
            Self::Occasion(fit) => &fit.model,
        }
    }

    pub fn held(&self) -> Option<&'a HeldParameterRequest> {
        match self {
            Self::SingleLevel(fit) => fit.held.as_ref(),
            Self::Occasion(fit) => fit.held.as_ref(),
        }
    }

    pub fn objective(&self) -> f64 {
        match self {
            Self::SingleLevel(fit) => fit.objective,
            Self::Occasion(fit) => fit.objective,
        }
    }

    /// The single-level fit, or a refusal of `what`, which draws or fits one conditional
    /// distribution of a subject's own effects.
    pub fn single_level(&self, what: &str) -> Result<&'a FitResult> {
        match self {
            Self::SingleLevel(fit) => Ok(fit),
            Self::Occasion(_) => Err(MantraError::Validation(format!(
                "{what} reads a single-level fit: with occasion effects a subject's conditional \
                 distribution is joint over its own effects and every occasion's, whose number \
                 differs between subjects; a subject-surface bank reads this fit \
                 (docs/postre.md section 5, issue #367)"
            ))),
        }
    }

    pub(crate) fn digest(&self) -> Result<String> {
        match self {
            Self::SingleLevel(fit) => mantra_data::canonical_hash(fit),
            Self::Occasion(fit) => mantra_data::canonical_hash(fit),
        }
    }

    /// The estimates' covariance on the chart, where the fit has an uncertainty report.
    pub(crate) fn coordinate_summary(&self) -> Option<&'a MatrixSummary> {
        match self {
            Self::SingleLevel(fit) => fit
                .uncertainty
                .as_ref()
                .map(|report| &report.coordinate_matrix_summary),
            Self::Occasion(fit) => fit
                .uncertainty
                .as_ref()
                .map(|report| &report.coordinate_matrix_summary),
        }
    }

    /// Why the fit does not qualify as a bank's base, in no order of importance.
    pub(crate) fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let (converged, prior, audited, failed, qualified) = match self {
            Self::SingleLevel(fit) => (
                fit.converged,
                fit.population_prior.is_some(),
                fit.conditional_hessian_audit.is_some(),
                fit.population_evaluation.failed_subjects,
                fit.uncertainty.as_ref().map(|r| r.qualification.qualified),
            ),
            Self::Occasion(fit) => (
                fit.converged,
                fit.population_prior.is_some(),
                fit.conditional_hessian_audit.is_some(),
                fit.occasion_population_evaluation.failed_subjects,
                fit.uncertainty.as_ref().map(|r| r.qualification.qualified),
            ),
        };
        if !converged {
            problems.push("it did not converge".to_string());
        }
        if let Self::SingleLevel(fit) = self {
            if fit.marginal_approximation.is_some() {
                problems.push(format!(
                    "it optimized a declared approximation; a bank's subject terms are {}",
                    crate::BANK_APPROXIMATION
                ));
            }
        }
        if prior {
            problems.push("it is a maximum a posteriori fit under a population prior".into());
        }
        if let Self::SingleLevel(fit) = self {
            if let Some(objective) = fit.penalized() {
                problems.push(format!(
                    "it is a penalized estimate, {objective}, not a marginal fit (issue #368)"
                ));
            }
        }
        if audited {
            problems.push("its conditional-Hessian audit names a block (issue #271)".into());
        }
        if failed > 0 {
            problems.push(format!("{failed} subject(s) failed at its estimate"));
        }
        match qualified {
            None => problems.push("it has no uncertainty report".into()),
            Some(false) => problems.push("its uncertainty report is not qualified".into()),
            Some(true) => {}
        }
        problems
    }

    /// Each evaluated subject and its fitted mode of the plan's subject-level effects, first in
    /// either structure's latent vector.
    pub(crate) fn subject_modes(&self) -> Vec<(&'a SubjectId, &'a [f64])> {
        match self {
            Self::SingleLevel(fit) => fit
                .population_evaluation
                .subjects
                .iter()
                .map(|s| (&s.subject, s.eta.as_slice()))
                .collect(),
            Self::Occasion(fit) => evaluated(&fit.occasion_population_evaluation)
                .map(|s| (&s.subject, s.mode.as_slice()))
                .collect(),
        }
    }

    pub(crate) fn seeds(&self, population: &SegmentedPopulation) -> Seeds {
        match self {
            Self::SingleLevel(fit) => Seeds::SingleLevel(FittedModes::of(
                &fit.population_evaluation,
                &population.subjects,
            )),
            Self::Occasion(fit) => Seeds::Occasion(FittedOccasionModes::of(
                &fit.occasion_population_evaluation,
                &population.subjects,
            )),
        }
    }
}

/// The base fit's modes, which every search starts from.
pub(crate) enum Seeds {
    SingleLevel(FittedModes),
    Occasion(FittedOccasionModes),
}

impl Seeds {
    /// The single-level caches; `None` for an occasion-level fit.
    pub(crate) fn single_level(&self) -> Option<&FittedModes> {
        match self {
            Self::SingleLevel(modes) => Some(modes),
            Self::Occasion(_) => None,
        }
    }
}

/// A population's Laplace terms under one plan.
pub(crate) enum Evaluation {
    SingleLevel(PopulationEvaluation),
    Occasion(OccasionPopulationEvaluation),
}

impl Evaluation {
    /// Every subject's term, `None` for a failed one, in the order of `subjects`; and the
    /// population objective, `None` where a subject failed.
    pub(crate) fn terms(&self, subjects: &[SubjectId]) -> (Option<f64>, Vec<Option<f64>>) {
        let (objective, by_id): (_, std::collections::BTreeMap<&SubjectId, f64>) = match self {
            Self::SingleLevel(e) => (
                e.failures.is_empty().then_some(e.objective).flatten(),
                e.subjects
                    .iter()
                    .map(|s| (&s.subject, s.laplace_nll))
                    .collect(),
            ),
            Self::Occasion(e) => (
                e.objective,
                evaluated(e).map(|s| (&s.subject, s.laplace_nll)).collect(),
            ),
        };
        let terms = subjects.iter().map(|id| by_id.get(id).copied()).collect();
        (objective, terms)
    }
}

/// The subjects an occasion-level evaluation gave a term.
pub(crate) fn evaluated(
    evaluation: &OccasionPopulationEvaluation,
) -> impl Iterator<Item = &mantra_engine::occasion_population::OccasionSubjectEvaluation> {
    evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(subject) => Some(subject.as_ref()),
            OccasionSubjectOutcome::Failed(_) => None,
        })
}

/// The population's terms under `plan`, each search started from the base fit's mode of its
/// subject (of each of its classes under a mixture, of all its effects with occasions), or cold.
/// `occasion` says which evaluator the plan's structure takes.
pub(crate) fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    occasion: bool,
    seeds: Option<&Seeds>,
) -> Result<Evaluation> {
    if !occasion {
        let seeds = seeds.and_then(Seeds::single_level);
        return crate::bank::evaluate_from_modes(plan, population, policy, seeds)
            .map(Evaluation::SingleLevel);
    }
    policy.generic_ode_solver.tolerances.validate()?;
    let cache = match seeds {
        Some(Seeds::Occasion(modes)) => Some(&modes.subjects),
        _ => None,
    };
    let settings = mantra_fit::occasion_fit::settings_for(policy);
    evaluate_population_occasion_aware_with_cache(plan, population, &settings, cache)
        .map(Evaluation::Occasion)
}

/// The base fit's plan with every occasion-level effect at zero, which is where an axis's location
/// is proved. The proof reads a parameter's other terms and factors only to say that they hold
/// neither the population parameter nor its subject-level effect, so what it proves with a zero in
/// an occasion effect's place holds with the effect there.
pub(crate) fn without_occasion_effects(
    package: &ModelPackage,
    fitted: &ScientificModel,
) -> Result<ExecutableModelPlan> {
    let unreadable = |error: serde_json::Error| {
        MantraError::Validation(format!(
            "the fitted model could not be read without its occasion effects: {error}"
        ))
    };
    let effects: BTreeSet<&str> = fitted
        .random_effects
        .iter()
        .filter(|block| !block.level.is_subject())
        .flat_map(|block| block.effects.iter().map(|id| id.0.as_str()))
        .collect();
    let mut written = serde_json::to_value(fitted).map_err(unreadable)?;
    let names = |value: &serde_json::Value| value.as_str().is_some_and(|id| effects.contains(id));
    for key in ["bounded_variability", "random_effect_transforms"] {
        if let Some(serde_json::Value::Array(items)) = written.get_mut(key) {
            items.retain(|item| !names(&item["effect"]));
            for item in items {
                if let Some(serde_json::Value::Array(ids)) = item.get_mut("effects") {
                    ids.retain(|id| !names(id));
                }
            }
        }
    }
    zero_effects(&mut written, &effects);
    let mut package = package.clone();
    package.scientific_model = serde_json::from_value(written).map_err(unreadable)?;
    package
        .scientific_model
        .random_effects
        .retain(|block| block.level.is_subject());
    package.compile()
}

/// `value` with every leaf that reads one of `effects` replaced by zero.
fn zero_effects(value: &mut serde_json::Value, effects: &BTreeSet<&str>) {
    match value {
        serde_json::Value::Object(node) => {
            let reads = matches!(
                node.get("op").and_then(|op| op.as_str()),
                Some("random_effect" | "transformed_random_effect")
            ) && node
                .get("id")
                .and_then(|id| id.as_str())
                .is_some_and(|id| effects.contains(id));
            if reads {
                *value = serde_json::json!({"op": "constant", "value": 0.0});
            } else {
                node.values_mut().for_each(|v| zero_effects(v, effects));
            }
        }
        serde_json::Value::Array(items) => {
            items.iter_mut().for_each(|v| zero_effects(v, effects));
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn package(clearance: serde_json::Value) -> ModelPackage {
        let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap();
        let model = &mut document["scientific_model"];
        model["random_effects"][0]["effects"] = json!(["ETA_V", "ETA_CL"]);
        model["random_effects"][0]["covariance"] = json!([[0.03, 0.0], [0.0, 0.04]]);
        model["individual_parameters"][0]["expression"] = clearance;
        serde_json::from_value(document).unwrap()
    }

    fn located(clearance: serde_json::Value) -> Result<(String, Option<String>, String)> {
        let package = package(clearance);
        package.compile().unwrap();
        let plan = without_occasion_effects(&package, &package.scientific_model)?;
        crate::bank::locate_axis(&plan, "CL")
    }

    /// An occasion effect beside the location leaves it proved; one that scales the subject's own
    /// effect, or is not on the parameter's chart, does not become a location by being zero.
    #[test]
    fn a_location_is_proved_with_occasion_effects_beside_it_and_not_through_them() {
        let effect = |id: &str| json!({"op": "random_effect", "id": id});
        let exp = |arg: serde_json::Value| json!({"op": "exp", "arg": arg});
        let of = |factor: serde_json::Value| json!({"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, factor]});
        let both = json!({"op": "add", "args": [effect("ETA_CL"), effect("KAPPA_CL")]});
        let found = located(of(exp(both.clone()))).unwrap();
        assert_eq!(found, ("CL_i".into(), Some("ETA_CL".into()), "log".into()));
        // No effect of the subject's own: a fixed location.
        assert_eq!(located(of(exp(effect("KAPPA_CL")))).unwrap().1, None);
        let one_more = json!({"op": "add", "args": [{"op": "constant", "value": 1.0},
                                                    effect("KAPPA_CL")]});
        let scaled = json!({"op": "multiply", "args": [effect("ETA_CL"), one_more]});
        let error = located(of(exp(scaled))).unwrap_err().to_string();
        assert!(error.contains("axis_not_population_location"), "{error}");
    }
}
