//! Which names an expression may read, from a whole package or an unfinished one.

use std::collections::BTreeSet;

use mantra_authoring::expression_text::Declarations;
use serde_json::{json, Value};

use super::placeholder;
use crate::rows::Names;

/// The names bare identifiers are looked up in: what the model declares, and never a covariate
/// that is only read. The assembler and the exporter share it, so what one writes bare the other
/// reads as the same leaf.
pub(crate) fn names_of(model: &Value) -> Names {
    let mut declarations = Declarations::of_value(&json!({
        "parameters": model["parameters"],
        "random_effects": model["random_effects"],
        "individual_parameters": model["individual_parameters"],
        "components": open_components(model),
        "spatial_fields": model["spatial_fields"],
    }));
    declarations.covariates = declared_covariates(model);
    declarations.states.extend(closed_form_states(model));
    let ids = |list: &Value| -> Vec<String> {
        let items = list.as_array().into_iter().flatten();
        items
            .filter_map(|e| e["id"].as_str().map(String::from))
            .collect()
    };
    let mixture = &model["population_mixture"];
    if let Some(id) = mixture["id"].as_str() {
        let classes = ids(&mixture["classes"]);
        declarations.mixtures.insert(id.into(), classes);
    }
    let residuals = model["parameters"].as_array().into_iter().flatten();
    Names {
        declarations,
        residuals: residuals
            .filter(|p| p["role"] == "residual")
            .filter_map(|p| p["id"].as_str().map(String::from))
            .collect(),
    }
}

/// The covariates the model declares: by an imputation, or as an input.
fn declared_covariates(model: &Value) -> BTreeSet<String> {
    let of = |list: &Value, key: &str| -> Vec<String> {
        list.as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e[key].as_str().map(String::from))
            .collect()
    };
    let mut out: BTreeSet<String> = of(&model["covariates"], "id").into_iter().collect();
    out.extend(of(&model["interface"]["inputs"], "covariate"));
    out
}

/// The components whose states are written out, `generic_ode`.
fn open_components(model: &Value) -> Value {
    model["components"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] == "generic_ode")
        .cloned()
        .collect()
}

/// The states of a closed-form component: those of the `generic_ode` it solves, which depend on
/// its kind and slots alone, so every expression is a placeholder here.
pub(super) fn closed_form_states(model: &Value) -> BTreeSet<String> {
    let closed: Vec<&Value> = model["components"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] != "generic_ode")
        .collect();
    if closed.is_empty() {
        return BTreeSet::new();
    }
    let individuals: Vec<Value> = model["individual_parameters"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|p| json!({"id": p["id"], "unit": p["unit"], "expression": placeholder()}))
        .collect();
    let states = Declarations::of_value(&json!({
        "id": "model", "parameters": [], "random_effects": [], "endpoints": [],
        "individual_parameters": individuals, "components": closed,
    }))
    .states;
    if !states.is_empty() {
        return states;
    }
    // A component still being written: the names its finished form could have.
    [
        "central",
        "depot",
        "peripheral_1",
        "peripheral_2",
        "peripheral_3",
    ]
    .map(String::from)
    .into()
}
