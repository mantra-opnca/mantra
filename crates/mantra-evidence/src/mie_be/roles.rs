//! Static validation of an MIE analysis (issue #237): the design's roles against the data and the
//! model, and the reach of every treatment, period and sequence effect.
//!
//! Nothing here reads a name for its meaning: the roles are the request's, and each is checked
//! against what the event document declares and what the compiled plan reads.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{DeclaredValueType, EventKind, SegmentedPopulation, SeriesValue};
use mantra_model::{ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::request::{Formulation, MieBeRequest};

/// What static validation found, recorded in the report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoleValidation {
    /// Subjects in the observed study, by sequence level.
    pub subjects_by_sequence: BTreeMap<String, usize>,
    /// For each effect parameter and role covariate, the model's absorption parameters it
    /// reaches.
    pub reach: BTreeMap<String, Vec<String>>,
    /// Where each declared absorption parameter is read (`bioavailability`, `absorption_rate`,
    /// ...).
    pub absorption_reads: BTreeMap<String, Vec<String>>,
}

/// The component and dose fields an absorption parameter may be read by.
const ABSORPTION_FIELDS: [&str; 7] = [
    "absorption_rate",
    "rate_constant",
    "bioavailability",
    "lag",
    "duration",
    "rate",
    "dose_fraction",
];

fn refuse(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// Every check of the request against the observed study and the plan.
pub fn validate_roles(
    request: &MieBeRequest,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<RoleValidation> {
    request.validate()?;
    let design = &request.design;
    check_declarations(request, population)?;
    let subjects_by_sequence = check_crossover(request, population)?;
    // The plan reads the roles where the request says.
    for (role, covariate) in [
        ("formulation", &design.formulation.covariate),
        ("period", &design.period.covariate),
    ] {
        if !plan
            .series_backed_covariates
            .contains_key(&SemanticId(covariate.clone()))
        {
            return Err(refuse(format!(
                "the {role} covariate `{covariate}` is not a series-backed covariate the model \
                 reads"
            )));
        }
    }
    let parameters: BTreeSet<&str> = plan
        .model
        .parameters
        .iter()
        .map(|parameter| parameter.id.0.as_str())
        .collect();
    for id in request
        .effects
        .treatment
        .iter()
        .chain(&request.effects.period)
        .chain(&request.effects.sequence)
    {
        if !parameters.contains(id.as_str()) {
            return Err(refuse(format!(
                "effect `{id}` is not a parameter of the model"
            )));
        }
    }
    let individuals: BTreeSet<String> = plan
        .individual_parameter_definitions
        .keys()
        .map(|id| id.0.clone())
        .collect();
    for id in &request.effects.absorption_parameters {
        if !individuals.contains(id) {
            return Err(refuse(format!(
                "absorption parameter `{id}` is not an individual parameter of the model"
            )));
        }
    }
    let absorption: BTreeSet<String> = request
        .effects
        .absorption_parameters
        .iter()
        .cloned()
        .collect();
    let reads = root_reads(plan, &individuals)?;
    let mut absorption_reads = BTreeMap::new();
    for id in &absorption {
        let fields: Vec<String> = reads
            .get(id)
            .map(|fields| fields.iter().cloned().collect())
            .unwrap_or_default();
        if fields.is_empty()
            || fields
                .iter()
                .any(|field| !ABSORPTION_FIELDS.contains(&field.as_str()))
        {
            return Err(refuse(format!(
                "`{id}` is declared an absorption parameter but the model reads it as {}; an \
                 absorption parameter is read only by a dose's bioavailability, lag, rate or \
                 duration, or an absorption rate",
                if fields.is_empty() {
                    "nothing".to_string()
                } else {
                    fields.join(", ")
                }
            )));
        }
        absorption_reads.insert(id.clone(), fields);
    }
    // The reach of every effect and role covariate: each individual parameter the model reads
    // directly that depends on it must be an absorption parameter.
    let mut reach = BTreeMap::new();
    let effect_ids = request
        .effects
        .treatment
        .iter()
        .chain(&request.effects.period)
        .chain(&request.effects.sequence)
        .map(|id| (id.clone(), "fixed"));
    let covariates = [
        &design.formulation.covariate,
        &design.period.covariate,
        &design.sequence.covariate,
    ]
    .into_iter()
    .map(|id| (id.clone(), "covariate"));
    for (id, leaf) in effect_ids.chain(covariates) {
        let dependents = dependents_of(plan, &id, leaf);
        let roots: Vec<String> = dependents
            .iter()
            .filter(|dependent| reads.contains_key(*dependent))
            .cloned()
            .collect();
        if let Some(outside) = roots.iter().find(|root| !absorption.contains(*root)) {
            return Err(refuse(format!(
                "`{id}` reaches `{outside}`, which is not a declared absorption parameter: the \
                 treatment, period and sequence effects may change absorption only"
            )));
        }
        if roots.is_empty() && leaf == "fixed" {
            return Err(refuse(format!(
                "effect `{id}` reaches no parameter the model reads"
            )));
        }
        reach.insert(id, roots);
    }
    Ok(RoleValidation {
        subjects_by_sequence,
        reach,
        absorption_reads,
    })
}

fn check_declarations(request: &MieBeRequest, population: &SegmentedPopulation) -> Result<()> {
    let design = &request.design;
    let declarations = &population.declarations;
    for covariate in [&design.formulation.covariate, &design.period.covariate] {
        let series = declarations
            .series
            .iter()
            .find(|series| &series.id == covariate)
            .ok_or_else(|| {
                refuse(format!(
                    "the events declare no series `{covariate}`; formulation and period are \
                     numeric event series"
                ))
            })?;
        if !matches!(series.value, DeclaredValueType::Numeric { .. }) {
            return Err(refuse(format!("series `{covariate}` is not numeric")));
        }
    }
    let sequence = declarations
        .covariates
        .iter()
        .find(|covariate| covariate.id == design.sequence.covariate)
        .ok_or_else(|| {
            refuse(format!(
                "the events declare no covariate `{}`; the sequence is a time-invariant numeric \
                 covariate",
                design.sequence.covariate
            ))
        })?;
    if !matches!(sequence.value, DeclaredValueType::Numeric { .. }) {
        return Err(refuse(format!(
            "covariate `{}` is not numeric",
            design.sequence.covariate
        )));
    }
    Ok(())
}

fn number(value: &Option<SeriesValue>) -> Option<f64> {
    match value {
        Some(SeriesValue::Number(value)) => Some(*value),
        _ => None,
    }
}

/// Every subject is one sequence of a 2x2 crossover: two doses, the period levels in order, the
/// sequence's formulations in order, nothing else.
fn check_crossover(
    request: &MieBeRequest,
    population: &SegmentedPopulation,
) -> Result<BTreeMap<String, usize>> {
    let design = &request.design;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for subject in &population.subjects {
        let name = &subject.subject.0;
        let refuse_subject = |why: String| {
            refuse(format!(
                "subject {name} is not one sequence of a 2x2 crossover: {why}"
            ))
        };
        let mut sequence = None;
        let mut formulation = None;
        let mut period = None;
        let mut doses = Vec::new();
        for record in &subject.events {
            match &record.event {
                EventKind::CovariateValue {
                    covariate, value, ..
                } if covariate == &design.sequence.covariate => {
                    sequence = number(value);
                }
                EventKind::SeriesEvent { series, value, .. }
                    if series == &design.formulation.covariate =>
                {
                    formulation = number(value);
                }
                EventKind::SeriesEvent { series, value, .. }
                    if series == &design.period.covariate =>
                {
                    period = number(value);
                }
                EventKind::Dose { .. }
                | EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. } => {
                    doses.push((record.time, formulation, period));
                }
                _ => {}
            }
        }
        let sequence = sequence.ok_or_else(|| refuse_subject("no sequence value".into()))?;
        let level = request.sequence(sequence).ok_or_else(|| {
            refuse_subject(format!("sequence {sequence} is not a declared level"))
        })?;
        if doses.len() != 2 {
            return Err(refuse_subject(format!(
                "{} doses (a 2x2 crossover gives one per period; a replicate, parallel or \
                 steady-state design is not defined)",
                doses.len()
            )));
        }
        for (index, (time, formulation, period)) in doses.iter().enumerate() {
            if *period != Some(design.period.levels[index]) {
                return Err(refuse_subject(format!(
                    "the dose at {time} is in period {period:?}, not {}",
                    design.period.levels[index]
                )));
            }
            let expected = request.formulation_level(level.order[index]);
            if *formulation != Some(expected) {
                return Err(refuse_subject(format!(
                    "the dose at {time} is of formulation {formulation:?}; sequence {sequence} \
                     gives {} ({expected}) in period {}",
                    level.order[index].name(),
                    index + 1
                )));
            }
        }
        *counts.entry(format!("{sequence}")).or_default() += 1;
    }
    for level in &design.sequence.levels {
        if !counts.contains_key(&format!("{}", level.value)) {
            return Err(refuse(format!("no subject is in sequence {}", level.value)));
        }
    }
    let _ = Formulation::Test;
    Ok(counts)
}

/// The individual parameters whose value depends on the `leaf` (`fixed` or `covariate`) `id`,
/// directly or through another individual parameter.
fn dependents_of(plan: &ExecutableModelPlan, id: &str, leaf: &str) -> BTreeSet<String> {
    let target = SemanticId(id.to_string());
    let mut dependents: BTreeSet<String> = BTreeSet::new();
    loop {
        let before = dependents.len();
        for (parameter, expression) in &plan.individual_parameter_definitions {
            if dependents.contains(&parameter.0) {
                continue;
            }
            let direct = mantra_model::expression_leaf_ids(expression, leaf).contains(&target);
            let through = mantra_model::expression_leaf_ids(expression, "individual")
                .iter()
                .any(|reference| dependents.contains(&reference.0));
            if direct || through {
                dependents.insert(parameter.0.clone());
            }
        }
        if dependents.len() == before {
            return dependents;
        }
    }
}

/// Every individual parameter the model reads outside the individual parameters themselves (a
/// component field, a dose value, an endpoint, ...), with the field names it is read under.
fn root_reads(
    plan: &ExecutableModelPlan,
    individuals: &BTreeSet<String>,
) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut model = serde_json::to_value(&plan.model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    if let Some(object) = model.as_object_mut() {
        object.remove("individual_parameters");
    }
    let mut reads: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    walk(&model, "", individuals, &mut reads);
    Ok(reads)
}

fn walk(
    value: &serde_json::Value,
    key: &str,
    individuals: &BTreeSet<String>,
    reads: &mut BTreeMap<String, BTreeSet<String>>,
) {
    match value {
        serde_json::Value::String(text) if individuals.contains(text) => {
            reads
                .entry(text.clone())
                .or_default()
                .insert(key.to_string());
        }
        serde_json::Value::Array(items) => {
            for item in items {
                walk(item, key, individuals, reads);
            }
        }
        serde_json::Value::Object(map) => {
            // `{"source": "individual", "id": X}` and `{"op": "individual", "id": X}` are read
            // under the key that holds them.
            let individual_reference = matches!(
                map.get("source").or_else(|| map.get("op")),
                Some(serde_json::Value::String(kind)) if kind == "individual"
            );
            for (inner, item) in map {
                let name = if individual_reference && inner == "id" {
                    key
                } else {
                    inner.as_str()
                };
                walk(item, name, individuals, reads);
            }
        }
        _ => {}
    }
}
