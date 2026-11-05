//! The operations that mutate the typed package (issue #59): the document is read as a
//! `ModelPackage`, changed through the grammar's own types, and written back, so an operation can
//! only produce what the grammar holds. The six original operations keep their `Value` edits
//! (`apply.rs`), so what they recorded stays byte-identical.

use mantra_model::{
    DoseValueSource, DoseValueSources, Endpoint, Expression, IndividualParameter, ModelPackage,
    ParameterDomain, ParameterRole, PopulationParameter, RandomEffectBlock, RandomEffectLevel,
    StructuralComponent,
};
use mantra_types::{SemanticId, Unit};
use serde_json::Value;
use std::collections::BTreeSet;

use crate::apply::{declared_ids, Step};
use crate::capabilities::derived_capability_requirements;
use crate::operations::DoseSlot;

/// Runs `f` over the document as a typed package and writes the result back, with the derived
/// capability requirements.
pub(crate) fn with_package(
    document: &mut Value,
    f: impl FnOnce(&mut ModelPackage) -> Step<()>,
) -> Step<()> {
    let mut package: ModelPackage = serde_json::from_value(document.clone())
        .map_err(|e| format!("the document is not a model package: {e}"))?;
    f(&mut package)?;
    // The derived list replaces the package's only where it differs as a set, so an edit never
    // reports a reordering it did not make.
    let derived = derived_capability_requirements(&package);
    let current: std::collections::BTreeSet<&String> =
        package.capability_requirements.iter().collect();
    if derived.iter().collect::<std::collections::BTreeSet<_>>() != current {
        package.capability_requirements = derived;
    }
    *document = serde_json::to_value(&package).map_err(|e| e.to_string())?;
    Ok(())
}

fn refuse_declared(document: &Value, id: &str) -> Step<()> {
    if declared_ids(document).contains(id) {
        return Err(format!("`{id}` is already declared in the model"));
    }
    Ok(())
}

fn id(s: &str) -> SemanticId {
    SemanticId(s.to_string())
}

fn unit(symbol: &str) -> Unit {
    Unit {
        symbol: symbol.to_string(),
    }
}

pub(crate) fn add_parameter(
    document: &mut Value,
    param: &str,
    value: f64,
    unit_symbol: &str,
    domain: &ParameterDomain,
    role: &ParameterRole,
) -> Step<()> {
    refuse_declared(document, param)?;
    with_package(document, |package| {
        package
            .scientific_model
            .parameters
            .push(PopulationParameter {
                id: id(param),
                value,
                unit: unit(unit_symbol),
                domain: *domain,
                role: *role,
            });
        Ok(())
    })
}

pub(crate) fn set_parameter(
    document: &mut Value,
    param: &str,
    value: Option<f64>,
    unit_symbol: Option<&str>,
    domain: Option<&ParameterDomain>,
) -> Step<()> {
    if value.is_none() && unit_symbol.is_none() && domain.is_none() {
        return Err("set_parameter names a value, a unit or a domain".into());
    }
    with_package(document, |package| {
        let entry = package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == param)
            .ok_or_else(|| format!("the model has no population parameter `{param}`"))?;
        if let Some(value) = value {
            entry.value = value;
        }
        if let Some(symbol) = unit_symbol {
            entry.unit = unit(symbol);
        }
        if let Some(domain) = domain {
            entry.domain = *domain;
        }
        Ok(())
    })
}

/// After a value of `parameter` moved, completes the package's parameter relations from it
/// (issue #98): setting a dependent derives its auxiliary, setting a source or auxiliary writes the
/// dependents. A value no relation admits is refused.
pub(crate) fn complete_relations(document: &mut Value, parameter: &str) -> Step<()> {
    if document["scientific_model"]
        .get("parameter_relations")
        .and_then(Value::as_array)
        .is_none_or(|relations| relations.is_empty())
    {
        return Ok(());
    }
    with_package(document, |package| {
        let supplied = BTreeSet::from([id(parameter)]);
        mantra_model::parameter_relations::complete_after_transfer(
            &mut package.scientific_model,
            &supplied,
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
    })
}

/// Declares a parameter relation and its auxiliary (issue #98).
pub(crate) fn relate_parameters(
    document: &mut Value,
    relation: mantra_model::parameter_relations::ParameterRelation,
) -> Step<()> {
    if let Some(auxiliary) = &relation.auxiliary {
        refuse_declared(document, &auxiliary.0)?;
    }
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        if model
            .parameter_relations
            .iter()
            .any(|r| r.id == relation.id)
        {
            return Err(format!(
                "the model already declares parameter relation `{}`",
                relation.id.0
            ));
        }
        let requirement =
            mantra_model::parameter_relations::auxiliary_requirement(model, &relation)
                .map_err(|e| e.to_string())?;
        match (&relation.auxiliary, requirement) {
            (Some(auxiliary), Some((domain, unit_symbol, role))) => {
                // A placeholder inside the domain; the relation derives the value just below.
                let placeholder = match domain {
                    ParameterDomain::Nonnegative => 0.0,
                    _ => 1.0,
                };
                model.parameters.push(PopulationParameter {
                    id: auxiliary.clone(),
                    value: placeholder,
                    unit: unit(&unit_symbol),
                    domain,
                    role,
                });
            }
            (None, Some(_)) => {
                return Err(format!(
                    "a {} relation adds a coordinate: name its `auxiliary`",
                    relation.kind.name()
                ))
            }
            (Some(auxiliary), None) => {
                return Err(format!(
                    "a same relation takes no auxiliary (got `{}`)",
                    auxiliary.0
                ))
            }
            (None, None) => {}
        }
        let supplied: BTreeSet<SemanticId> = relation.dependent.iter().cloned().collect();
        model.parameter_relations.push(relation);
        mantra_model::parameter_relations::complete_after_transfer(model, &supplied)
            .map(|_| ())
            .map_err(|e| e.to_string())
    })
}

/// Removes a parameter relation (issue #98), and its auxiliary unless a `fixed` read elsewhere
/// names it.
pub(crate) fn remove_relation(document: &mut Value, relation_id: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        let index = model
            .parameter_relations
            .iter()
            .position(|r| r.id.0 == relation_id)
            .ok_or_else(|| format!("the model has no parameter relation `{relation_id}`"))?;
        let removed = model.parameter_relations.remove(index);
        if let Some(auxiliary) = removed.auxiliary {
            let mut probe = model.clone();
            probe.parameters.clear();
            let value = serde_json::to_value(&probe).map_err(|e| e.to_string())?;
            let read = reads_fixed(&value, &auxiliary.0);
            if !read {
                model.parameters.retain(|p| p.id != auxiliary);
            }
        }
        Ok(())
    })
}

/// Whether a `fixed` leaf anywhere in `value` reads `id`.
fn reads_fixed(value: &Value, id: &str) -> bool {
    match value {
        Value::Object(map) => {
            (map.get("op").and_then(Value::as_str) == Some("fixed")
                && map.get("id").and_then(Value::as_str) == Some(id))
                || map.values().any(|child| reads_fixed(child, id))
        }
        Value::Array(items) => items.iter().any(|item| reads_fixed(item, id)),
        _ => false,
    }
}

pub(crate) fn remove_parameter(document: &mut Value, param: &str) -> Step<()> {
    with_package(document, |package| {
        let parameters = &mut package.scientific_model.parameters;
        let before = parameters.len();
        parameters.retain(|p| p.id.0 != param);
        if parameters.len() == before {
            return Err(format!("the model has no population parameter `{param}`"));
        }
        Ok(())
    })
}

pub(crate) fn add_random_effect(
    document: &mut Value,
    effect: &str,
    block: &str,
    variance: f64,
) -> Step<()> {
    if variance <= 0.0 || !variance.is_finite() {
        return Err(format!(
            "a variance is positive and finite, not {variance:?}"
        ));
    }
    refuse_declared(document, effect)?;
    with_package(document, |package| {
        let declared = declared_ids_of(package);
        let blocks = &mut package.scientific_model.random_effects;
        match blocks.iter_mut().find(|b| b.id.0 == block) {
            Some(existing) => {
                let n = existing.effects.len();
                existing.effects.push(id(effect));
                if existing.covariance.len() == n && n > 0 {
                    for row in existing.covariance.iter_mut() {
                        row.push(0.0);
                    }
                    let mut row = vec![0.0; n];
                    row.push(variance);
                    existing.covariance.push(row);
                } else if existing.covariance.is_empty() && existing.covariance_cholesky.is_none() {
                    existing.covariance = vec![vec![variance]];
                } else if !existing.covariance.is_empty() {
                    return Err(format!(
                        "block `{block}` declares {} effects but a covariance of order {}",
                        n,
                        existing.covariance.len()
                    ));
                }
                if let Some(factor) = existing.covariance_cholesky.as_mut() {
                    if factor.len() != n {
                        return Err(format!(
                            "block `{block}` declares {} effects but a Cholesky factor of order {}",
                            n,
                            factor.len()
                        ));
                    }
                    for row in factor.iter_mut() {
                        row.push(0.0);
                    }
                    let mut row = vec![0.0; n];
                    row.push(variance.sqrt());
                    factor.push(row);
                }
                if let Some(mantra_model::CovarianceStructure::BlockDiagonal { blocks }) =
                    existing.structure.as_mut()
                {
                    blocks.push(vec![id(effect)]);
                }
            }
            None => {
                if declared.contains(block) {
                    return Err(format!(
                        "`{block}` is declared in the model and is not a random-effect block"
                    ));
                }
                blocks.push(RandomEffectBlock {
                    id: id(block),
                    effects: vec![id(effect)],
                    covariance: vec![vec![variance]],
                    covariance_cholesky: None,
                    level: RandomEffectLevel::default(),
                    same: Vec::new(),
                    structure: None,
                });
            }
        }
        Ok(())
    })
}

fn declared_ids_of(package: &ModelPackage) -> BTreeSet<String> {
    declared_ids(&serde_json::to_value(package).expect("a package serializes"))
}

pub(crate) fn remove_random_effect(document: &mut Value, effect: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        if model
            .iov_lumped
            .iter()
            .any(|d| d.group_etas.iter().any(|e| e.0 == effect))
        {
            return Err(format!(
                "`{effect}` is one of an `iov_lumped` declaration's group etas; remove that first"
            ));
        }
        let position = model
            .random_effects
            .iter()
            .position(|b| b.effects.iter().any(|e| e.0 == effect))
            .ok_or_else(|| format!("the model has no random effect `{effect}`"))?;
        let block = &mut model.random_effects[position];
        if block.same.iter().any(|g| {
            g.source.iter().any(|e| e.0 == effect)
                || g.replicas.iter().flatten().any(|e| e.0 == effect)
        }) {
            return Err(format!(
                "`{effect}` is in a `same` group of block `{}`; remove it from the group first",
                block.id.0
            ));
        }
        let k = block
            .effects
            .iter()
            .position(|e| e.0 == effect)
            .expect("the effect is in this block");
        if block.covariance_cholesky.is_some() && k + 1 != block.effects.len() {
            return Err(format!(
                "block `{}` is declared by its Cholesky factor and `{effect}` is not its last \
                 effect: dropping a row and column of a factor is not the factor of the reduced \
                 covariance; declare the block by `covariance` first",
                block.id.0
            ));
        }
        block.effects.remove(k);
        if block.covariance.len() > k {
            block.covariance.remove(k);
            for row in block.covariance.iter_mut() {
                if row.len() > k {
                    row.remove(k);
                }
            }
        }
        if let Some(factor) = block.covariance_cholesky.as_mut() {
            if factor.len() > k {
                factor.remove(k);
                for row in factor.iter_mut() {
                    if row.len() > k {
                        row.remove(k);
                    }
                }
            }
        }
        if let Some(mantra_model::CovarianceStructure::BlockDiagonal { blocks }) =
            block.structure.as_mut()
        {
            for group in blocks.iter_mut() {
                group.retain(|e| e.0 != effect);
            }
            blocks.retain(|g| !g.is_empty());
        }
        if block.effects.is_empty() {
            model.random_effects.remove(position);
        }
        Ok(())
    })
}

pub(crate) fn add_individual(
    document: &mut Value,
    individual: &str,
    unit_symbol: &str,
    expression: &Expression,
) -> Step<()> {
    refuse_declared(document, individual)?;
    with_package(document, |package| {
        package
            .scientific_model
            .individual_parameters
            .push(IndividualParameter {
                id: id(individual),
                unit: unit(unit_symbol),
                expression: expression.clone(),
            });
        Ok(())
    })
}

pub(crate) fn set_expression(
    document: &mut Value,
    individual: &str,
    expression: &Expression,
) -> Step<()> {
    with_package(document, |package| {
        let entry = package
            .scientific_model
            .individual_parameters
            .iter_mut()
            .find(|p| p.id.0 == individual)
            .ok_or_else(|| format!("the model has no individual parameter `{individual}`"))?;
        entry.expression = expression.clone();
        Ok(())
    })
}

pub(crate) fn remove_individual(document: &mut Value, individual: &str) -> Step<()> {
    with_package(document, |package| {
        let list = &mut package.scientific_model.individual_parameters;
        let before = list.len();
        list.retain(|p| p.id.0 != individual);
        if list.len() == before {
            return Err(format!(
                "the model has no individual parameter `{individual}`"
            ));
        }
        Ok(())
    })
}

fn component_id(component: &StructuralComponent) -> String {
    serde_json::to_value(component)
        .ok()
        .and_then(|v| v.get("id").and_then(Value::as_str).map(String::from))
        .unwrap_or_default()
}

pub(crate) fn set_component(document: &mut Value, component: &StructuralComponent) -> Step<()> {
    with_package(document, |package| {
        let components = &mut package.scientific_model.components;
        if components.len() > 1 {
            return Err(format!(
                "the model declares {} structural components; the grammar executes exactly one, \
                 so there is no single component to replace",
                components.len()
            ));
        }
        let new_id = component_id(component);
        let old_id = components.first().map(component_id);
        if old_id.as_deref() != Some(new_id.as_str()) {
            let mut declared = declared_ids_of(package);
            if let Some(old) = &old_id {
                declared.remove(old);
            }
            if declared.contains(&new_id) {
                return Err(format!("`{new_id}` is already declared in the model"));
            }
        }
        let components = &mut package.scientific_model.components;
        components.clear();
        components.push(component.clone());
        Ok(())
    })
}

/// The residual-role parameter ids a likelihood names, by the same reading
/// `set_residual_error` uses: every string in the likelihood that is a residual parameter.
fn residual_ids_read(likelihood: &Value, residual: &BTreeSet<String>) -> BTreeSet<String> {
    crate::apply::strings(likelihood)
        .into_iter()
        .filter(|s| residual.contains(s))
        .collect()
}

pub(crate) fn add_endpoint(document: &mut Value, endpoint: &Endpoint) -> Step<()> {
    refuse_declared(document, &endpoint.id.0)?;
    with_package(document, |package| {
        let model = &package.scientific_model;
        let residual: BTreeSet<String> = model
            .parameters
            .iter()
            .filter(|p| matches!(p.role, ParameterRole::Residual))
            .map(|p| p.id.0.clone())
            .collect();
        let new_reads = residual_ids_read(
            &serde_json::to_value(&endpoint.likelihood).map_err(|e| e.to_string())?,
            &residual,
        );
        for other in &model.endpoints {
            let reads = residual_ids_read(
                &serde_json::to_value(&other.likelihood).map_err(|e| e.to_string())?,
                &residual,
            );
            if let Some(shared) = new_reads.intersection(&reads).next() {
                return Err(format!(
                    "residual parameter `{shared}` is owned by endpoint `{}`; endpoints own \
                     disjoint residual parameters",
                    other.id.0
                ));
            }
        }
        package.scientific_model.endpoints.push(endpoint.clone());
        Ok(())
    })
}

pub(crate) fn remove_endpoint(document: &mut Value, endpoint: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        let before = model.endpoints.len();
        model.endpoints.retain(|e| e.id.0 != endpoint);
        if model.endpoints.len() == before {
            return Err(format!("the model has no endpoint `{endpoint}`"));
        }
        // A residual parameter no likelihood reads afterwards is removed.
        let mut read = BTreeSet::new();
        for e in &model.endpoints {
            read.extend(crate::apply::strings(
                &serde_json::to_value(&e.likelihood).map_err(|e| e.to_string())?,
            ));
        }
        model
            .parameters
            .retain(|p| !matches!(p.role, ParameterRole::Residual) || read.contains(&p.id.0));
        Ok(())
    })
}

pub(crate) fn set_dose_value(
    document: &mut Value,
    slot: DoseSlot,
    source: &DoseValueSource,
) -> Step<()> {
    with_package(document, |package| {
        let values = package
            .scientific_model
            .dose_values
            .get_or_insert_with(DoseValueSources::default);
        let cell = match slot {
            DoseSlot::Amount => &mut values.amount,
            DoseSlot::Rate => &mut values.rate,
            DoseSlot::Duration => &mut values.duration,
            DoseSlot::Lag => &mut values.lag,
            DoseSlot::Bioavailability => &mut values.bioavailability,
        };
        *cell = match source {
            DoseValueSource::Event => None,
            other => Some(other.clone()),
        };
        if values.amount.is_none()
            && values.rate.is_none()
            && values.duration.is_none()
            && values.lag.is_none()
            && values.bioavailability.is_none()
        {
            package.scientific_model.dose_values = None;
        }
        Ok(())
    })
}
