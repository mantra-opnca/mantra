//! `apply_network` (issue #447): one declared network and every expression that calls it, written
//! together or not at all.
//!
//! The edit names the package it was made against by digest, holds an ordinary
//! [`NetworkDeclaration`], and states what the edit reads, which parameters its slots share and what
//! the network returns at declared points. Each statement is checked against the edited document, so
//! a declaration that says something other than its author meant is refused by name. A network whose
//! slots are all constants is part of the structural model: it has no free coordinate, no drawn
//! start and no initialization recipe.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::networks::{output_values, NetworkDeclaration, WeightSlot, NETWORK_OP};
use mantra_model::{Expression, ModelPackage};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::apply::Step;
use crate::rename::{id_positions, IdClass};
use crate::typed::with_package;

pub const NETWORK_EDIT_SCHEMA: &str = "mantra.network-edit/v1alpha1";

/// One network inserted or replaced with its call sites (issue #447).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkEdit {
    pub schema_version: String,
    /// The SHA-256 of the canonical JSON of the package the edit was made against
    /// (`package_hash` of `mantra model check`). Another package is refused.
    pub base_digest: String,
    pub action: NetworkAction,
    /// The whole declaration, every slot a constant or an existing parameter. A drawn network is
    /// `add_network`'s: an `initialization` is refused here.
    pub network: NetworkDeclaration,
    /// Every expression of the edited model that calls the network, each as it is to read.
    pub calls: Vec<NetworkCallSite>,
    /// What the call sites' expressions read: ids, and `time` or another clock by its operator.
    /// Must hold everything they read that the expressions they replace did not.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    /// The parameters named by a slot and read anywhere else too (another slot, another network,
    /// an expression). Any other sharing is refused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_parameters: Vec<String>,
    /// What the network returns at declared inputs. Required to tell a weight matrix from its
    /// column-major reading wherever the two differ.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<NetworkCheck>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NetworkAction {
    /// The model declares no network of this id.
    Insert,
    /// The model declares one; it is replaced whole, and a parameter that only it read is removed.
    Replace,
}

/// An expression that calls the network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkCallSite {
    pub site: CallSite,
    /// The site's whole expression after the edit.
    pub expression: Expression,
}

/// Where an expression sits.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CallSite {
    IndividualParameter {
        id: String,
    },
    /// The derivative of a `generic_ode` state.
    Derivative {
        state: String,
    },
    /// An output port of the model's interface.
    Output {
        id: String,
    },
}

impl std::fmt::Display for CallSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IndividualParameter { id } => write!(f, "individual parameter `{id}`"),
            Self::Derivative { state } => write!(f, "derivative of `{state}`"),
            Self::Output { id } => write!(f, "output port `{id}`"),
        }
    }
}

/// The network's outputs at one point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkCheck {
    /// Each input's value, in its declared unit.
    pub at: BTreeMap<String, f64>,
    /// Outputs, each in its declared unit.
    pub expect: BTreeMap<String, f64>,
    /// The largest absolute difference accepted, in the output's unit.
    pub tolerance: f64,
}

/// The clocks, which an expression reads without an id.
const CLOCK_OPS: &[&str] = &[
    "time",
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
    "calendar",
];

pub(crate) fn apply_network(document: &mut Value, edit: &NetworkEdit) -> Step<()> {
    let id = &edit.network.id;
    if edit.schema_version != NETWORK_EDIT_SCHEMA {
        return Err(format!(
            "the edit declares schema {:?}, not {NETWORK_EDIT_SCHEMA:?}",
            edit.schema_version
        ));
    }
    let package: ModelPackage = serde_json::from_value(document.clone())
        .map_err(|e| format!("the document is not a model package: {e}"))?;
    let digest = package.canonical_digest().map_err(|e| e.to_string())?;
    if !digest.eq_ignore_ascii_case(&edit.base_digest) {
        return Err(format!(
            "the edit was made against the package with digest {}, and this one's is {digest}: \
             the base is stale",
            edit.base_digest
        ));
    }
    if edit.network.initialization.is_some() {
        return Err(format!(
            "network `{}` declares an initialization: its slots are stated, not drawn; draw a \
             network with `add_network`",
            id.0
        ));
    }
    let model = &package.scientific_model;
    let replaced = model.networks.iter().position(|n| n.id == *id);
    match (edit.action, replaced) {
        (NetworkAction::Insert, Some(_)) => {
            return Err(format!(
                "the model already declares a network `{}`; replacing it is `replace`",
                id.0
            ));
        }
        (NetworkAction::Replace, None) => {
            return Err(format!(
                "the model declares no network `{}` to replace",
                id.0
            ));
        }
        _ => {}
    }
    edit.network
        .validate(&model.parameters)
        .map_err(|e| e.to_string())?;
    let values: BTreeMap<&str, f64> = model
        .parameters
        .iter()
        .map(|p| (p.id.0.as_str(), p.value))
        .collect();
    hold_to_checks(&edit.network, &edit.checks, &|slot| match slot {
        WeightSlot::Constant(value) => *value,
        WeightSlot::Parameter(name) => values[name.0.as_str()],
    })?;

    if edit.calls.is_empty() {
        return Err(format!("no call site reads network `{}`", id.0));
    }
    let mut paths = Vec::with_capacity(edit.calls.len());
    let mut edited = document.clone();
    with_package(&mut edited, |package| {
        for call in &edit.calls {
            let path = place(package, &call.site, &call.expression)?;
            if paths.contains(&path) {
                return Err(format!("the {} is named twice", call.site));
            }
            paths.push(path);
        }
        let networks = &mut package.scientific_model.networks;
        match replaced {
            Some(index) => networks[index] = edit.network.clone(),
            None => networks.push(edit.network.clone()),
        }
        Ok(())
    })?;

    // Every call of the network is at a named site, and every named site calls it.
    let called = network_calls(&edited, &id.0);
    for (path, call) in paths.iter().zip(&edit.calls) {
        if !called.iter().any(|at| under(at, path)) {
            return Err(format!(
                "the {} is named as a call site and does not call network `{}`",
                call.site, id.0
            ));
        }
    }
    if let Some(at) = called
        .iter()
        .find(|at| !paths.iter().any(|path| under(at, path)))
    {
        return Err(format!(
            "network `{}` is also called at `{at}`, which the edit does not name: a shared call \
             changes for every reader",
            id.0
        ));
    }

    let before: BTreeSet<String> = paths.iter().flat_map(|p| reads(document, p, id)).collect();
    let after: BTreeSet<String> = paths.iter().flat_map(|p| reads(&edited, p, id)).collect();
    if let Some(unstated) = after
        .difference(&before)
        .find(|read| !edit.reads.contains(read))
    {
        return Err(format!(
            "a call site reads `{unstated}`, which the replaced expression did not and `reads` \
             does not state"
        ));
    }
    if let Some(unread) = edit.reads.iter().find(|read| !after.contains(*read)) {
        return Err(format!(
            "`reads` states `{unread}`, which no call site reads"
        ));
    }

    if let Some(index) = replaced {
        remove_orphans(&mut edited, &model.networks[index])?;
    }
    hold_to_sharing(&edited, &edit.network, &edit.shared_parameters)?;

    let package: ModelPackage =
        serde_json::from_value(edited.clone()).map_err(|e| e.to_string())?;
    package
        .compile()
        .map_err(|e| format!("the edited model does not compile: {e}"))?;
    *document = edited;
    Ok(())
}

/// Writes `expression` at `site`; the document path it is written at.
fn place(package: &mut ModelPackage, site: &CallSite, expression: &Expression) -> Step<String> {
    let model = &mut package.scientific_model;
    match site {
        CallSite::IndividualParameter { id } => {
            let index = model
                .individual_parameters
                .iter()
                .position(|p| p.id.0 == *id)
                .ok_or_else(|| format!("the model has no {site}"))?;
            model.individual_parameters[index].expression = expression.clone();
            Ok(format!(
                "$.scientific_model.individual_parameters[{index}].expression"
            ))
        }
        CallSite::Derivative { state } => {
            for (c, component) in model.components.iter_mut().enumerate() {
                if let mantra_model::StructuralComponent::GenericOde {
                    compartments,
                    derivatives,
                    ..
                } = component
                {
                    if let Some(index) = compartments.iter().position(|s| s.0 == *state) {
                        if let Some(slot) = derivatives.get_mut(index) {
                            *slot = expression.clone();
                            return Ok(format!(
                                "$.scientific_model.components[{c}].derivatives[{index}]"
                            ));
                        }
                    }
                }
            }
            Err(format!("the model has no {site}"))
        }
        CallSite::Output { id } => {
            let ports = model
                .interface
                .as_mut()
                .map(|interface| &mut interface.outputs)
                .ok_or_else(|| format!("the model has no {site}"))?;
            let index = ports
                .iter()
                .position(|port| port.id.0 == *id)
                .ok_or_else(|| format!("the model has no {site}"))?;
            ports[index].expression = expression.clone();
            Ok(format!(
                "$.scientific_model.interface.outputs[{index}].expression"
            ))
        }
    }
}

/// Whether the position `at` is `path` or inside it.
fn under(at: &str, path: &str) -> bool {
    at.strip_prefix(path)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
}

/// Every object of the document that carries an operator, with its path.
fn nodes(value: &Value, path: String, visit: &mut dyn FnMut(&str, &str, &Value)) {
    match value {
        Value::Object(map) => {
            if let Some(op) = map.get("op").and_then(Value::as_str) {
                visit(&path, op, value);
            }
            for (key, child) in map {
                nodes(child, format!("{path}.{key}"), visit);
            }
        }
        Value::Array(items) => {
            for (i, child) in items.iter().enumerate() {
                nodes(child, format!("{path}[{i}]"), visit);
            }
        }
        _ => {}
    }
}

fn network_calls(document: &Value, network: &str) -> Vec<String> {
    let mut out = Vec::new();
    nodes(document, "$".into(), &mut |path, op, node| {
        if op == NETWORK_OP && node["network"] == network {
            out.push(path.to_string());
        }
    });
    out
}

/// What the expression at `path` reads: every id, the clocks by operator, and other networks.
fn reads(document: &Value, path: &str, network: &mantra_types::SemanticId) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = id_positions(document)
        .into_iter()
        .filter(|position| under(&position.path, path))
        .map(|position| position.id)
        .collect();
    nodes(document, "$".into(), &mut |at, op, node| {
        if !under(at, path) {
            return;
        }
        if CLOCK_OPS.contains(&op) {
            out.insert(op.to_string());
        } else if op == NETWORK_OP {
            if let Some(other) = node["network"].as_str().filter(|n| *n != network.0) {
                out.insert(other.to_string());
            }
        } else if let Some(id) = node["id"].as_str() {
            out.insert(id.to_string());
        }
    });
    out
}

/// Where `parameter` is read: every classified position but its own declaration.
fn readers(positions: &[crate::rename::IdPosition], parameter: &str) -> Vec<String> {
    positions
        .iter()
        .filter(|p| p.class == IdClass::Parameter && p.id == parameter)
        .filter(|p| !p.path.starts_with("$.scientific_model.parameters["))
        .map(|p| p.path.clone())
        .collect()
}

fn remove_orphans(document: &mut Value, replaced: &NetworkDeclaration) -> Step<()> {
    let positions = id_positions(document);
    let orphans: Vec<_> = replaced
        .parameters()
        .into_iter()
        .filter(|p| readers(&positions, &p.0).is_empty())
        .collect();
    if orphans.is_empty() {
        return Ok(());
    }
    with_package(document, |package| {
        package
            .scientific_model
            .parameters
            .retain(|p| !orphans.contains(&p.id));
        Ok(())
    })
}

fn hold_to_sharing(document: &Value, network: &NetworkDeclaration, shared: &[String]) -> Step<()> {
    let positions = id_positions(document);
    let named = network.parameters();
    for parameter in &named {
        let at = readers(&positions, &parameter.0);
        if at.len() > 1 && !shared.contains(&parameter.0) {
            return Err(format!(
                "slot parameter `{}` is read at {} positions ({}) and `shared_parameters` does \
                 not state it",
                parameter.0,
                at.len(),
                at.join(", ")
            ));
        }
        if at.len() == 1 && shared.contains(&parameter.0) {
            return Err(format!(
                "`shared_parameters` states `{}`, which one slot alone reads",
                parameter.0
            ));
        }
    }
    if let Some(other) = shared.iter().find(|s| !named.iter().any(|p| p.0 == **s)) {
        return Err(format!(
            "`shared_parameters` states `{other}`, which no slot names"
        ));
    }
    Ok(())
}

/// Holds the network to its declared values, and the declared values to the one reading of each
/// weight matrix.
fn hold_to_checks(
    network: &NetworkDeclaration,
    checks: &[NetworkCheck],
    slot_value: &dyn Fn(&WeightSlot) -> f64,
) -> Step<()> {
    let id = &network.id.0;
    for (index, check) in checks.iter().enumerate() {
        let declared: BTreeSet<&str> = network.inputs.iter().map(|i| i.id.0.as_str()).collect();
        let given: BTreeSet<&str> = check.at.keys().map(String::as_str).collect();
        if declared != given {
            return Err(format!(
                "check {index} of network `{id}` gives the inputs {given:?}, not {declared:?}"
            ));
        }
        if check.expect.is_empty() || !(check.tolerance.is_finite() && check.tolerance > 0.0) {
            return Err(format!(
                "check {index} of network `{id}` needs an expected output and a positive tolerance"
            ));
        }
        if let Some(unknown) = check
            .expect
            .keys()
            .find(|name| !network.outputs.iter().any(|o| o.id.0 == **name))
        {
            return Err(format!(
                "check {index} names `{unknown}`, no output of network `{id}`"
            ));
        }
        if let Some((name, value)) = first_miss(network, check, slot_value)? {
            return Err(format!(
                "check {index} of network `{id}` expects {name} = {}, and the declared weights \
                 (row-major, one row of inputs per unit) give {value}",
                check.expect[&name]
            ));
        }
    }
    let mut fan_in = network.inputs.len();
    for (index, layer) in network.layers.iter().enumerate() {
        let width = layer.width;
        let mut column_major = network.clone();
        column_major.layers[index].weights = (0..width * fan_in)
            .map(|slot| layer.weights[(slot % fan_in) * width + slot / fan_in].clone())
            .collect();
        let differs = column_major.layers[index]
            .weights
            .iter()
            .zip(&layer.weights)
            .any(|(a, b)| slot_value(a) != slot_value(b));
        fan_in = width;
        if !differs {
            continue;
        }
        let mut told = false;
        for check in checks {
            told |= first_miss(&column_major, check, slot_value)?.is_some();
        }
        if !told {
            return Err(format!(
                "layer {} of network `{id}` has another meaning read column by column, and no \
                 check tells the two apart: state an output at a point where they differ",
                index + 1
            ));
        }
    }
    Ok(())
}

/// The first expected output `network` does not give at the check's point.
fn first_miss(
    network: &NetworkDeclaration,
    check: &NetworkCheck,
    slot_value: &dyn Fn(&WeightSlot) -> f64,
) -> Step<Option<(String, f64)>> {
    let inputs: Vec<f64> = network.inputs.iter().map(|i| check.at[&i.id.0]).collect();
    let outputs = output_values(network, slot_value, &inputs).map_err(|e| e.to_string())?;
    Ok(network
        .outputs
        .iter()
        .zip(outputs)
        .find_map(|(output, value)| {
            let expected = check.expect.get(&output.id.0)?;
            let met = (value - expected).abs() <= check.tolerance;
            (!met).then(|| (output.id.0.clone(), value))
        }))
}

#[cfg(test)]
mod tests;
