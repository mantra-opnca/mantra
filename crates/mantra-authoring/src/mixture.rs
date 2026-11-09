//! Population mixtures by typed operations (issue #176): introducing a mixture whose classes
//! split named parameters, and removing one by keeping a class. Every read of a split parameter
//! becomes a chain of `mixture_select` nodes over the classes; removing the mixture resolves every
//! such chain (and `mixture_condition`) to the branch the kept class takes. The compiler checks
//! the result as it checks any package.

use serde_json::{json, Value};
use std::collections::BTreeSet;

use crate::apply::{declared_ids, Step};
use crate::operations::MixtureSplit;

/// Every `fixed` id an expression reads under `value`.
fn fixed_reads(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("fixed") {
                if let Some(id) = map.get("id").and_then(Value::as_str) {
                    out.insert(id.to_string());
                }
            }
            for child in map.values() {
                fixed_reads(child, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                fixed_reads(item, out);
            }
        }
        _ => {}
    }
}

/// Every read of the model's expressions, the parameter declarations aside.
fn model_reads(model: &Value) -> BTreeSet<String> {
    let mut reads = BTreeSet::new();
    if let Value::Object(map) = model {
        for (key, value) in map {
            if key != "parameters" {
                fixed_reads(value, &mut reads);
            }
        }
    }
    reads
}

/// Replaces every `{"op": "fixed", "id": parameter}` under `value` with `replacement`; returns how
/// many it replaced.
fn replace_reads(value: &mut Value, parameter: &str, replacement: &Value) -> usize {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("fixed")
                && map.get("id").and_then(Value::as_str) == Some(parameter)
            {
                *value = replacement.clone();
                return 1;
            }
            map.values_mut()
                .map(|child| replace_reads(child, parameter, replacement))
                .sum()
        }
        Value::Array(items) => items
            .iter_mut()
            .map(|item| replace_reads(item, parameter, replacement))
            .sum(),
        _ => 0,
    }
}

fn relation_names(model: &Value, parameter: &str) -> bool {
    model
        .get("parameter_relations")
        .is_some_and(|relations| relations.to_string().contains(&format!("\"{parameter}\"")))
}

pub(crate) fn add_population_mixture(
    document: &mut Value,
    mixture: &str,
    classes: &[String],
    weights: &mantra_model::MixtureWeights,
    split: &[MixtureSplit],
) -> Step<()> {
    let model = &document["scientific_model"];
    if !model["population_mixture"].is_null() {
        return Err("the model already has a population mixture; a model has one".into());
    }
    let distinct: BTreeSet<&str> = classes.iter().map(String::as_str).collect();
    if classes.len() < 2 || distinct.len() != classes.len() || classes.iter().any(|c| c.is_empty())
    {
        return Err("a mixture has at least two distinct, named classes".into());
    }
    if weights.values().len() != classes.len() {
        return Err(format!(
            "{} weights for {} classes",
            weights.values().len(),
            classes.len()
        ));
    }
    if split.is_empty() {
        return Err("a mixture splits at least one parameter".into());
    }
    let declared = declared_ids(document);
    if declared.contains(mixture) {
        return Err(format!("`{mixture}` is already declared in the model"));
    }
    let reads = model_reads(model);
    let mut added = Vec::new();
    for entry in split {
        let parameter = &entry.parameter;
        let declaration = model["parameters"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|p| p["id"].as_str() == Some(parameter.as_str()))
            .cloned()
            .ok_or_else(|| format!("the model has no population parameter `{parameter}`"))?;
        if !reads.contains(parameter) {
            return Err(format!(
                "`{parameter}` is read by no expression: splitting it would change nothing"
            ));
        }
        if relation_names(model, parameter) {
            return Err(format!(
                "`{parameter}` is named by a parameter relation; remove the relation first"
            ));
        }
        if entry.values.len() != classes.len() {
            return Err(format!(
                "`{parameter}` has {} values for {} classes",
                entry.values.len(),
                classes.len()
            ));
        }
        for (class, value) in classes.iter().zip(&entry.values) {
            let id = format!("{parameter}_{class}");
            if declared.contains(&id) || added.iter().any(|(a, _): &(String, Value)| a == &id) {
                return Err(format!("`{id}` is already declared in the model"));
            }
            let mut copy = declaration.clone();
            copy["id"] = json!(id);
            copy["value"] = json!(value);
            added.push((id, copy));
        }
    }
    let model = document["scientific_model"]
        .as_object_mut()
        .ok_or("the scientific model is not an object")?;
    for entry in split {
        let last = format!("{}_{}", entry.parameter, classes[classes.len() - 1]);
        let mut chain = json!({"op": "fixed", "id": last});
        for class in classes[..classes.len() - 1].iter().rev() {
            chain = json!({
                "op": "mixture_select",
                "mixture": mixture,
                "class": class,
                "then": {"op": "fixed", "id": format!("{}_{class}", entry.parameter)},
                "otherwise": chain,
            });
        }
        for (key, value) in model.iter_mut() {
            if key != "parameters" {
                replace_reads(value, &entry.parameter, &chain);
            }
        }
    }
    let parameters = model
        .get_mut("parameters")
        .and_then(Value::as_array_mut)
        .ok_or("the model declares no parameters")?;
    parameters.retain(|p| {
        !split
            .iter()
            .any(|s| p["id"].as_str() == Some(s.parameter.as_str()))
    });
    parameters.extend(added.into_iter().map(|(_, p)| p));
    model.insert(
        "population_mixture".into(),
        json!({
            "id": mixture,
            "classes": classes.iter().map(|c| json!({"id": c})).collect::<Vec<_>>(),
            "weights": serde_json::to_value(weights).map_err(|e| e.to_string())?,
        }),
    );
    Ok(())
}

/// The branch `keep` takes through a mixture node, or `None` for any other node.
fn kept_branch(node: &Value, mixture: &str, keep: &str) -> Step<Option<Value>> {
    let Some(op) = node.get("op").and_then(Value::as_str) else {
        return Ok(None);
    };
    if node.get("mixture").and_then(Value::as_str) != Some(mixture) {
        return Ok(None);
    }
    let takes_then = match op {
        "mixture_select" => node["class"].as_str() == Some(keep),
        "mixture_condition" => match (node["equal_to"].as_str(), node["not_equal_to"].as_str()) {
            (Some(class), None) => class == keep,
            (None, Some(class)) => class != keep,
            _ => {
                return Err(
                    "a mixture_condition names exactly one of equal_to, not_equal_to".into(),
                )
            }
        },
        _ => return Ok(None),
    };
    Ok(Some(
        node[if takes_then { "then" } else { "otherwise" }].clone(),
    ))
}

/// Resolves every node over `mixture` under `value` to the branch `keep` takes.
fn resolve(value: &mut Value, mixture: &str, keep: &str) -> Step<()> {
    while let Some(branch) = kept_branch(value, mixture, keep)? {
        *value = branch;
    }
    match value {
        Value::Object(map) => {
            for child in map.values_mut() {
                resolve(child, mixture, keep)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                resolve(item, mixture, keep)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn remove_population_mixture(document: &mut Value, keep: &str) -> Step<()> {
    let model = &document["scientific_model"];
    let mixture = model["population_mixture"].clone();
    if mixture.is_null() {
        return Err("the model has no population mixture".into());
    }
    let id = mixture["id"]
        .as_str()
        .ok_or("the mixture has no id")?
        .to_string();
    let class = mixture["classes"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|c| c["id"].as_str() == Some(keep))
        .ok_or_else(|| format!("mixture `{id}` has no class `{keep}`"))?;
    for overrides in [
        "random_effect_covariance_overrides",
        "random_effect_covariance_cholesky_overrides",
    ] {
        if class
            .get(overrides)
            .and_then(Value::as_object)
            .is_some_and(|o| !o.is_empty())
        {
            return Err(format!(
                "class `{keep}` overrides a block's covariance; removing the mixture would make \
                 the override the block's own, which this operation does not do"
            ));
        }
    }
    let before = model_reads(model);
    let model = document["scientific_model"]
        .as_object_mut()
        .ok_or("the scientific model is not an object")?;
    model.remove("population_mixture");
    for (key, value) in model.iter_mut() {
        if key != "parameters" {
            resolve(value, &id, keep)?;
        }
    }
    let after = model_reads(&Value::Object(model.clone()));
    let dropped: BTreeSet<&String> = before.difference(&after).collect();
    let relations = Value::Object(model.clone());
    for parameter in &dropped {
        if relation_names(&relations, parameter) {
            return Err(format!(
                "`{parameter}` is read only by another class and named by a parameter relation; \
                 remove the relation first"
            ));
        }
    }
    if let Some(parameters) = model.get_mut("parameters").and_then(Value::as_array_mut) {
        parameters.retain(|p| {
            p["id"]
                .as_str()
                .is_none_or(|id| !dropped.contains(&id.to_string()))
        });
    }
    Ok(())
}
