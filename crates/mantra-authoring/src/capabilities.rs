//! The derived capability requirements of a package (issue #59). Nothing in production reads
//! `capability_requirements` and the semantic hash leaves it out: the list is a summary of what
//! the scientific model declares, so an authoring operation derives it rather than asking for it.
//! The six original operations keep their own hand edits, so what they recorded stays as it was.

use mantra_model::{ModelPackage, StructuralComponent};
use serde_json::Value;
use std::collections::BTreeSet;

/// One documented word per structural kind, route, random-effect presence and covariate use.
pub fn derived_capability_requirements(package: &ModelPackage) -> Vec<String> {
    let model = &package.scientific_model;
    let value = serde_json::to_value(model).expect("a model serializes");
    let mut out = BTreeSet::new();
    for component in &model.components {
        let kind = match component {
            StructuralComponent::OneCompartmentLinear { .. } => "pk.one_compartment",
            StructuralComponent::MammillaryLinear { .. } => "pk.mammillary_linear",
            StructuralComponent::OneCompartmentMichaelisMenten { .. } => {
                "pk.one_compartment_michaelis_menten"
            }
            StructuralComponent::OneCompartmentZeroOrderElimination { .. } => {
                "pk.one_compartment_zero_order_elimination"
            }
            StructuralComponent::TransitAbsorptionLinear { .. } => "pk.transit_absorption",
            StructuralComponent::MatrixExponential { .. } => "pk.matrix_exponential",
            StructuralComponent::GenericOde { .. } => "pk.generic_ode",
        };
        out.insert(kind.to_string());
        let component = serde_json::to_value(component).expect("a component serializes");
        if let Some(administration) = component.get("administration").and_then(Value::as_str) {
            out.insert(format!("route.{administration}"));
        }
        for routes in [
            component.get("routes"),
            component.get("dosing").and_then(|d| d.get("routes")),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(map) = routes.as_object() {
                for route in map.keys() {
                    out.insert(format!("route.{route}"));
                }
            }
        }
    }
    if model.random_effects.iter().any(|b| !b.effects.is_empty()) {
        out.insert("iiv.lognormal".to_string());
    }
    if reads_covariate(&value) {
        out.insert("covariate.time_invariant".to_string());
    }
    if reads_op(&value, "time") {
        out.insert("clock.event_time".to_string());
    }
    // Issue #303: a clock measured from a typed anchor.
    if ["time_since", "time_until", "has_time_anchor"]
        .iter()
        .any(|op| reads_op(&value, op))
    {
        out.insert("clock.anchored".to_string());
    }
    // Issue #317: a summary metric over a finite window, held as a scalar the model reads.
    if !model.processed_values.is_empty() {
        out.insert("processed.window_metric".to_string());
    }
    // Issue #194: events the model's rules generate at times it computes.
    if !model.model_events.is_empty() {
        out.insert("events.model_generated".to_string());
    }
    // Issue #240: units read under declared substances, molar masses and equivalences.
    if model.unit_definitions.is_some() {
        out.insert("units.declared_definitions".to_string());
    }
    if reads_op(&value, "nominal_time") {
        out.insert("clock.nominal_time".to_string());
    }
    if reads_op(&value, "regimen_cycle_time") {
        out.insert("clock.regimen_cycle".to_string());
    }
    if reads_op(&value, "calendar") {
        out.insert("clock.calendar".to_string());
    }
    if reads_op(&value, "phase") {
        out.insert("clock.phase".to_string());
    }
    out.into_iter().collect()
}

fn reads_covariate(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            matches!(
                map.get("op").and_then(Value::as_str),
                Some(
                    "covariate"
                        | "has_covariate_occurred"
                        | "categorical_covariate_equals"
                        | "categorical_select"
                        | "categorical_condition"
                )
            ) || map.values().any(reads_covariate)
        }
        Value::Array(items) => items.iter().any(reads_covariate),
        _ => false,
    }
}

fn reads_op(value: &Value, op: &str) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some(op)
                || map.values().any(|child| reads_op(child, op))
        }
        Value::Array(items) => items.iter().any(|child| reads_op(child, op)),
        _ => false,
    }
}
