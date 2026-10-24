//! A subject's FREM covariates (issue #212): checked against the event document once per
//! population, bound once per subject.
//!
//! A FREM covariate is a declared, time-invariant, numeric covariate the model never reads: the
//! joint block scores it. Unlike a covariate an expression reads (issue #187), it may admit
//! declared missing states, since a missing value is marginalized out of the joint Gaussian
//! exactly: the subject's covariate term simply leaves its row out.

use mantra_data::{DeclaredValueType, EventDeclarations, EventKind, SeriesValue, SubjectEvents};
use mantra_model::frem::SubjectFremBinding;
use mantra_model::ExecutableModelPlan;
use mantra_types::{math, MantraError, Result, Unit};

/// Checks each FREM covariate of `plan` against `declarations` and records the scale of its
/// recorded unit in the declared one (`c_declared = scale * c_recorded`); a plan without FREM is
/// returned as it is.
pub fn bind_frem_declarations(
    plan: ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<ExecutableModelPlan> {
    let Some(block) = plan.frem() else {
        return Ok(plan);
    };
    let mut scales = Vec::with_capacity(block.dimension());
    for covariate in &block.covariates {
        let name = &covariate.covariate.0;
        if declarations.series(name).is_some() {
            return Err(MantraError::Unsupported(format!(
                "FREM covariate {name} is declared as a time-varying series; a baseline FREM \
                 covariate is a time-invariant `covariates` declaration with one value per \
                 subject (issue #212)"
            )));
        }
        let declaration = declarations.covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {name} is modelled, but the event document declares no such \
                 covariate"
            ))
        })?;
        let DeclaredValueType::Numeric { unit, lower, .. } = &declaration.value else {
            return Err(MantraError::Unsupported(format!(
                "FREM covariate {name} is declared {}: a FREM covariate has a Gaussian \
                 coordinate, so it must be numeric (a categorical covariate needs its own \
                 distribution, which issue #212 leaves out)",
                match declaration.value {
                    DeclaredValueType::Categorical { .. } => "categorical",
                    _ => "a marker",
                }
            )));
        };
        if matches!(
            covariate.transform,
            mantra_model::frem::FremTransform::Log { .. }
        ) && !lower.is_some_and(|lower| lower > 0.0)
        {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is log-transformed, so its declaration must bound it \
                 below by a positive number (`lower`); a value at or below zero has no \
                 coordinate"
            )));
        }
        let recorded = Unit {
            symbol: unit.clone(),
        }
        .signature()
        .map_err(|error| {
            MantraError::Validation(format!(
                "FREM covariate {name}'s declared unit {unit}: {error}"
            ))
        })?;
        let declared = covariate.unit.signature()?;
        if recorded.dimension() != declared.dimension() {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is recorded in {unit}, which is not a unit of the same \
                 dimension as the model's {}",
                covariate.unit.symbol
            )));
        }
        scales.push(recorded.scale() / declared.scale());
    }
    plan.with_frem_recorded_scales(scales)
}

/// One subject's FREM binding from its `covariate_value` records: one record per FREM covariate
/// (the event document's own rule), a value or a declared missing state.
pub fn subject_frem_binding(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Option<SubjectFremBinding>> {
    let Some(block) = plan.frem() else {
        return Ok(None);
    };
    let mut binding = SubjectFremBinding::default();
    for (k, covariate) in block.covariates.iter().enumerate() {
        let scale = covariate.recorded_scale.ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {} was not checked against the event document's declarations \
                 before a subject was bound (issue #212); bind the plan to the population first",
                covariate.covariate.0
            ))
        })?;
        let mut records = subject
            .events
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateValue {
                    covariate: id,
                    value,
                    missing,
                } if *id == covariate.covariate.0 => Some((value, missing)),
                _ => None,
            });
        let (Some(record), None) = (records.next(), records.next()) else {
            return Err(MantraError::Validation(format!(
                "subject {} must carry exactly one covariate_value record for FREM covariate {}",
                subject.subject.0, covariate.covariate.0
            )));
        };
        match record {
            (Some(SeriesValue::Number(value)), None) => {
                let declared = scale * value;
                binding.observed.push(k);
                binding
                    .coordinates
                    .push(covariate.transform.coordinate(declared)?);
                binding.log_jacobian +=
                    covariate.transform.log_jacobian(declared) + math::ln(scale);
            }
            (None, Some(_)) => {}
            _ => {
                return Err(MantraError::Validation(format!(
                    "subject {}'s FREM covariate {} must be a number or a declared missing state",
                    subject.subject.0, covariate.covariate.0
                )))
            }
        }
    }
    Ok(Some(binding))
}

/// Attaches a FREM plan's objective declaration to a population evaluation (issue #212).
pub(crate) fn declare_frem_objective(
    model: &ExecutableModelPlan,
    evaluation: &mut crate::PopulationEvaluation,
) {
    let Some(block) = model.frem() else {
        return;
    };
    let mut declaration = block.objective_declaration();
    declaration.covariate_density_nll = evaluation
        .subjects
        .iter()
        .map(|subject| subject.covariate_density_nll)
        .sum();
    evaluation.frem = Some(Box::new(declaration));
}
