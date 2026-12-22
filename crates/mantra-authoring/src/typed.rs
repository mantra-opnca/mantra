//! The operations that mutate the typed package (issue #59): the document is read as a
//! `ModelPackage`, changed through the grammar's own types, and written back, so an operation can
//! only produce what the grammar holds. The six original operations keep their `Value` edits
//! (`apply.rs`), so what they recorded stays byte-identical.

use mantra_model::{
    CovarianceStructure, CovariateDeclaration, DoseValueSource, DoseValueSources, Endpoint,
    Expression, IndividualParameter, InputPort, ModelInterface, ModelPackage, OutputPort,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    RandomEffectLevel, SeriesImputation, StructuralComponent,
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

/// Every port id of the interface, inputs and outputs.
fn port_ids(package: &ModelPackage) -> BTreeSet<String> {
    package
        .scientific_model
        .interface
        .iter()
        .flat_map(|interface| {
            interface
                .inputs
                .iter()
                .map(|port| port.id.0.clone())
                .chain(interface.outputs.iter().map(|port| port.id.0.clone()))
        })
        .collect()
}

/// Drops an interface left with no port, so a port added and removed leaves the package as it
/// was.
fn drop_empty_interface(package: &mut ModelPackage) {
    if package
        .scientific_model
        .interface
        .as_ref()
        .is_some_and(|i| i.inputs.is_empty() && i.outputs.is_empty())
    {
        package.scientific_model.interface = None;
    }
}

pub(crate) fn add_output(
    document: &mut Value,
    output: &str,
    unit_symbol: Option<&str>,
    expression: &Expression,
) -> Step<()> {
    with_package(document, |package| {
        if port_ids(package).contains(output) {
            return Err(format!("the interface already has a port `{output}`"));
        }
        package
            .scientific_model
            .interface
            .get_or_insert_with(ModelInterface::default)
            .outputs
            .push(OutputPort {
                id: id(output),
                unit: unit_symbol.map(unit),
                expression: expression.clone(),
            });
        Ok(())
    })
}

pub(crate) fn remove_output(document: &mut Value, output: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        if let Some(endpoint) = model.endpoints.iter().find(|endpoint| {
            matches!(&endpoint.prediction, PredictionSource::Output { id } if id.0 == output)
        }) {
            return Err(format!(
                "endpoint `{}` observes the output `{output}`; remove or repoint it first",
                endpoint.id.0
            ));
        }
        let outputs = &mut model
            .interface
            .as_mut()
            .ok_or_else(|| format!("the model declares no output `{output}`"))?
            .outputs;
        let before = outputs.len();
        outputs.retain(|port| port.id.0 != output);
        if outputs.len() == before {
            return Err(format!("the model declares no output `{output}`"));
        }
        drop_empty_interface(package);
        Ok(())
    })
}

pub(crate) fn add_input(
    document: &mut Value,
    input: &str,
    covariate: &str,
    unit_symbol: &str,
) -> Step<()> {
    with_package(document, |package| {
        if port_ids(package).contains(input) {
            return Err(format!("the interface already has a port `{input}`"));
        }
        let interface = package
            .scientific_model
            .interface
            .get_or_insert_with(ModelInterface::default);
        if let Some(other) = interface.inputs.iter().find(|p| p.covariate.0 == covariate) {
            return Err(format!(
                "the input port `{}` already names the covariate `{covariate}`",
                other.id.0
            ));
        }
        interface.inputs.push(InputPort {
            id: id(input),
            covariate: id(covariate),
            unit: unit(unit_symbol),
        });
        Ok(())
    })
}

pub(crate) fn remove_input(document: &mut Value, input: &str) -> Step<()> {
    with_package(document, |package| {
        let inputs = &mut package
            .scientific_model
            .interface
            .as_mut()
            .ok_or_else(|| format!("the model declares no input `{input}`"))?
            .inputs;
        let before = inputs.len();
        inputs.retain(|port| port.id.0 != input);
        if inputs.len() == before {
            return Err(format!("the model declares no input `{input}`"));
        }
        drop_empty_interface(package);
        Ok(())
    })
}

fn block_mut<'a>(package: &'a mut ModelPackage, block: &str) -> Step<&'a mut RandomEffectBlock> {
    package
        .scientific_model
        .random_effects
        .iter_mut()
        .find(|b| b.id.0 == block)
        .ok_or_else(|| format!("the model declares no random-effect block `{block}`"))
}

pub(crate) fn set_block_structure(
    document: &mut Value,
    block: &str,
    structure: Option<&CovarianceStructure>,
) -> Step<()> {
    with_package(document, |package| {
        let owner = block_mut(package, block)?;
        if structure.is_some() && !owner.level.is_subject() {
            return Err(format!(
                "block `{block}` is not subject level; a covariance structure is declared on a \
                 subject-level block only"
            ));
        }
        owner.structure = structure.cloned();
        owner
            .check_covariance_structure()
            .map_err(|e| e.to_string())
    })
}

pub(crate) fn set_covariate_imputation(
    document: &mut Value,
    covariate: &str,
    imputation: SeriesImputation,
) -> Step<()> {
    with_package(document, |package| {
        let declarations = &mut package.scientific_model.covariates;
        match declarations.iter_mut().find(|d| d.id.0 == covariate) {
            Some(existing) => existing.imputation = imputation,
            None => declarations.push(CovariateDeclaration {
                id: id(covariate),
                imputation,
            }),
        }
        Ok(())
    })
}

pub(crate) fn set_block_level(
    document: &mut Value,
    block: &str,
    level: &RandomEffectLevel,
) -> Step<()> {
    with_package(document, |package| {
        if level.is_occasion_tier() {
            if let Some(other) = package
                .scientific_model
                .random_effects
                .iter()
                .find(|b| b.id.0 != block && b.level.is_occasion_tier())
            {
                return Err(format!(
                    "the model already declares the occasion-level block `{}`; a model has one",
                    other.id.0
                ));
            }
        }
        let owner = block_mut(package, block)?;
        if !level.is_subject() {
            if !owner.same.is_empty() {
                return Err(format!(
                    "block `{block}` declares `same` groups, which are subject level only"
                ));
            }
            if owner.structure.is_some() {
                return Err(format!(
                    "block `{block}` declares a covariance structure, which is subject level only; \
                     remove it first (`set-block-structure --dense`)"
                ));
            }
        }
        owner.level = level.clone();
        Ok(())
    })
}

/// Declares a hidden chain several endpoints share (issues #386, #396).
pub(crate) fn add_hidden_chain(
    document: &mut Value,
    chain: &mantra_model::HiddenMarkovChain,
) -> Step<()> {
    with_package(document, |package| {
        let chains = &mut package.scientific_model.hidden_markov_chains;
        if chains.iter().any(|c| c.id == chain.id) {
            return Err(format!(
                "the model already declares a hidden chain `{}`",
                chain.id.0
            ));
        }
        chains.push(chain.clone());
        Ok(())
    })
}

/// Removes a hidden chain no endpoint is a member of.
pub(crate) fn remove_hidden_chain(document: &mut Value, chain: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        let members: Vec<&str> = model
            .endpoints
            .iter()
            .filter(|endpoint| {
                matches!(&endpoint.likelihood,
                    mantra_model::ObservationLikelihood::HiddenMarkovMember { chain: c, .. }
                        if c.0 == chain)
            })
            .map(|endpoint| endpoint.id.0.as_str())
            .collect();
        if !members.is_empty() {
            return Err(format!(
                "endpoints {} are members of the hidden chain `{chain}`; remove them or give \
                 them another likelihood first",
                members.join(", ")
            ));
        }
        let before = model.hidden_markov_chains.len();
        model.hidden_markov_chains.retain(|c| c.id.0 != chain);
        if model.hidden_markov_chains.len() == before {
            return Err(format!("the model declares no hidden chain `{chain}`"));
        }
        Ok(())
    })
}

/// Declares a spatial field (issue #22, PDE slice 1). Slice 1 lowers one field, the model's
/// one structural component: a second field, or a field beside a component, is refused here.
pub(crate) fn add_spatial_field(
    document: &mut Value,
    field: &mantra_model::spatial_fields::SpatialField,
) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        if let Some(existing) = model.spatial_fields.first() {
            return Err(format!(
                "the model already declares the spatial field `{}`; slice 1 of issue #22 lowers \
                 one",
                existing.id.0
            ));
        }
        if let Some(component) = model.components.first() {
            return Err(format!(
                "the model declares the component `{}`; a spatial field is the model's one \
                 structural component (issue #22)",
                component.id().0
            ));
        }
        field.validate().map_err(|e| e.to_string())?;
        model.spatial_fields.push(field.clone());
        Ok(())
    })
}

/// Removes a spatial field no endpoint names as its component.
pub(crate) fn remove_spatial_field(document: &mut Value, id: &str) -> Step<()> {
    with_package(document, |package| {
        let model = &mut package.scientific_model;
        let readers: Vec<&str> = model
            .endpoints
            .iter()
            .filter(|endpoint| endpoint.component.0 == id)
            .map(|endpoint| endpoint.id.0.as_str())
            .collect();
        if !readers.is_empty() {
            return Err(format!(
                "endpoints {} observe the spatial field `{id}`; remove them first",
                readers.join(", ")
            ));
        }
        let before = model.spatial_fields.len();
        model.spatial_fields.retain(|f| f.id.0 != id);
        if model.spatial_fields.len() == before {
            return Err(format!("the model declares no spatial field `{id}`"));
        }
        Ok(())
    })
}

/// Declares a model-event rule after the rules already declared (issues #194, #396).
pub(crate) fn add_model_event_rule(
    document: &mut Value,
    rule: &mantra_model::model_events::ModelEventRule,
) -> Step<()> {
    with_package(document, |package| {
        let rules = &mut package.scientific_model.model_events;
        if rules.iter().any(|r| r.id == rule.id) {
            return Err(format!(
                "the model already declares a model-event rule `{}`",
                rule.id.0
            ));
        }
        rules.push(rule.clone());
        Ok(())
    })
}

/// Removes a model-event rule no other rule is triggered by.
pub(crate) fn remove_model_event_rule(document: &mut Value, rule: &str) -> Step<()> {
    with_package(document, |package| {
        let rules = &mut package.scientific_model.model_events;
        if let Some(other) = rules.iter().find(|r| {
            matches!(&r.trigger,
                mantra_model::model_events::ModelEventTrigger::Event { rule: source, .. }
                    if source.0 == rule)
        }) {
            return Err(format!(
                "the rule `{}` is triggered by the rule `{rule}`; remove it first",
                other.id.0
            ));
        }
        let before = rules.len();
        rules.retain(|r| r.id.0 != rule);
        if rules.len() == before {
            return Err(format!("the model declares no model-event rule `{rule}`"));
        }
        Ok(())
    })
}

/// Declares a model-event register (issues #326, #396).
pub(crate) fn add_model_event_register(
    document: &mut Value,
    register: &mantra_model::model_events::ModelEventRegister,
) -> Step<()> {
    with_package(document, |package| {
        let registers = &mut package.scientific_model.model_event_registers;
        if registers.iter().any(|r| r.id == register.id) {
            return Err(format!(
                "the model already declares a model-event register `{}`",
                register.id.0
            ));
        }
        registers.push(register.clone());
        Ok(())
    })
}

/// Removes a model-event register.
pub(crate) fn remove_model_event_register(document: &mut Value, register: &str) -> Step<()> {
    with_package(document, |package| {
        let registers = &mut package.scientific_model.model_event_registers;
        let before = registers.len();
        registers.retain(|r| r.id.0 != register);
        if registers.len() == before {
            return Err(format!(
                "the model declares no model-event register `{register}`"
            ));
        }
        Ok(())
    })
}

/// A `generic_ode` component's id, states, derivatives and reactions.
type GenericOdeParts<'a> = (
    &'a SemanticId,
    &'a Vec<SemanticId>,
    &'a mut Vec<mantra_model::Expression>,
    &'a mut Vec<mantra_model::reactions::Reaction>,
);

/// The model's single `generic_ode` component's parts, or a refusal naming what it is.
fn generic_ode_parts(package: &mut ModelPackage) -> Step<GenericOdeParts<'_>> {
    match package.scientific_model.components.as_mut_slice() {
        [mantra_model::StructuralComponent::GenericOde {
            id,
            compartments,
            derivatives,
            reactions,
            ..
        }] => Ok((id, compartments, derivatives, reactions)),
        _ => Err(
            "reactions are declared on a model whose one component is a generic_ode \
                  (issue #329)"
                .into(),
        ),
    }
}

/// Declares a reaction (issue #329) and, unless `declare_only`, adds its terms to the
/// derivatives of the states it changes.
pub(crate) fn add_reaction(
    document: &mut Value,
    reaction: &mantra_model::reactions::Reaction,
    declare_only: bool,
) -> Step<()> {
    with_package(document, |package| {
        let (_, compartments, derivatives, reactions) = generic_ode_parts(package)?;
        if reactions.iter().any(|r| r.id == reaction.id) {
            return Err(format!(
                "the component already declares a reaction `{}`",
                reaction.id.0
            ));
        }
        if let Some(unknown) = reaction
            .stoichiometry
            .keys()
            .find(|state| !compartments.contains(state))
        {
            return Err(format!(
                "reaction `{}` names `{}`, which is not a state of the component",
                reaction.id.0, unknown.0
            ));
        }
        if !declare_only {
            let one = [reaction.clone()];
            for (state, derivative) in compartments.iter().zip(derivatives.iter_mut()) {
                if reaction.stoichiometry.contains_key(state) {
                    let term = mantra_model::reactions::derivative_from_reactions(state, &one);
                    let current = std::mem::replace(
                        derivative,
                        mantra_model::Expression::Constant { value: 0.0 },
                    );
                    let zero = matches!(
                        current,
                        mantra_model::Expression::Constant { value } if value == 0.0
                    );
                    *derivative = match current {
                        _ if zero => term,
                        mantra_model::Expression::Add { mut args } => {
                            args.push(term);
                            mantra_model::Expression::Add { args }
                        }
                        other => mantra_model::Expression::Add {
                            args: vec![other, term],
                        },
                    };
                }
            }
        }
        reactions.push(reaction.clone());
        Ok(())
    })
}

/// Removes a declared reaction (issue #329) and, unless `declare_only`, rewrites the derivatives
/// of the states it changed as `N v` of the reactions that remain.
pub(crate) fn remove_reaction(document: &mut Value, id: &str, declare_only: bool) -> Step<()> {
    with_package(document, |package| {
        let (component, compartments, derivatives, reactions) = generic_ode_parts(package)?;
        let Some(index) = reactions.iter().position(|r| r.id.0 == id) else {
            return Err(format!("the component declares no reaction `{id}`"));
        };
        if !declare_only {
            mantra_model::reactions::verify_reactions(
                component,
                compartments,
                derivatives,
                reactions,
            )
            .map_err(|e| {
                format!(
                    "the derivatives are not proved equal to N v of the declared reactions, so \
                     a reaction's terms cannot be removed from them ({e}); use --declare-only"
                )
            })?;
            let removed = reactions.remove(index);
            for (state, derivative) in compartments.iter().zip(derivatives.iter_mut()) {
                if removed.stoichiometry.contains_key(state) {
                    *derivative =
                        mantra_model::reactions::derivative_from_reactions(state, reactions);
                }
            }
        } else {
            reactions.remove(index);
        }
        Ok(())
    })
}

/// The model's single `generic_ode` component's states and assignments, or a refusal.
fn generic_ode_assignments(
    package: &mut ModelPackage,
) -> Step<(&Vec<SemanticId>, &mut Vec<mantra_model::StateAssignment>)> {
    match package.scientific_model.components.as_mut_slice() {
        [mantra_model::StructuralComponent::GenericOde {
            compartments,
            assignments,
            ..
        }] => Ok((compartments, assignments)),
        _ => Err(
            "state assignments are declared on a model whose one component is a generic_ode \
             (issue #329)"
                .into(),
        ),
    }
}

/// Declares a state assignment (issue #329, slice 3).
pub(crate) fn add_assignment(
    document: &mut Value,
    assignment: &mantra_model::StateAssignment,
) -> Step<()> {
    with_package(document, |package| {
        let (compartments, assignments) = generic_ode_assignments(package)?;
        if assignments.iter().any(|a| a.id == assignment.id) {
            return Err(format!(
                "the component already declares a state assignment `{}`",
                assignment.id.0
            ));
        }
        if let Some(unknown) = assignment
            .values
            .keys()
            .find(|state| !compartments.contains(state))
        {
            return Err(format!(
                "state assignment `{}` names `{}`, which is not a state of the component",
                assignment.id.0, unknown.0
            ));
        }
        assignments.push(assignment.clone());
        Ok(())
    })
}

/// Removes a declared state assignment (issue #329, slice 3).
pub(crate) fn remove_assignment(document: &mut Value, id: &str) -> Step<()> {
    with_package(document, |package| {
        let (_, assignments) = generic_ode_assignments(package)?;
        let before = assignments.len();
        assignments.retain(|a| a.id.0 != id);
        if assignments.len() == before {
            return Err(format!("the component declares no state assignment `{id}`"));
        }
        Ok(())
    })
}

/// Rewrites every derivative of the component as `N v` of its declared reactions (issue #329).
pub(crate) fn derive_derivatives(document: &mut Value) -> Step<()> {
    with_package(document, |package| {
        let (_, compartments, derivatives, reactions) = generic_ode_parts(package)?;
        if reactions.is_empty() {
            return Err(
                "the component declares no reactions to derive its derivatives from".into(),
            );
        }
        for (state, derivative) in compartments.iter().zip(derivatives.iter_mut()) {
            *derivative = mantra_model::reactions::derivative_from_reactions(state, reactions);
        }
        Ok(())
    })
}

/// The model's one `generic_ode` component's process noise (issue #22).
fn process_noise_slot(
    package: &mut ModelPackage,
) -> Step<&mut Option<mantra_model::process_noise::ProcessNoise>> {
    match package.scientific_model.components.as_mut_slice() {
        [mantra_model::StructuralComponent::GenericOde { process_noise, .. }] => Ok(process_noise),
        _ => Err(
            "process noise is declared on a model whose one component is a generic_ode \
             (issue #22)"
                .into(),
        ),
    }
}

/// Declares the `generic_ode` component's process noise (issue #22, the SDE slice).
pub(crate) fn add_process_noise(
    document: &mut Value,
    noise: &mantra_model::process_noise::ProcessNoise,
) -> Step<()> {
    with_package(document, |package| {
        let slot = process_noise_slot(package)?;
        if slot.is_some() {
            return Err(
                "the component already declares process noise; remove it first (issue #22)".into(),
            );
        }
        *slot = Some(noise.clone());
        Ok(())
    })
}

/// Removes the `generic_ode` component's process noise.
pub(crate) fn remove_process_noise(document: &mut Value) -> Step<()> {
    with_package(document, |package| {
        let slot = process_noise_slot(package)?;
        if slot.take().is_none() {
            return Err("the component declares no process noise".into());
        }
        Ok(())
    })
}
