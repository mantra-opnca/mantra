//! A model package as a reader sees it (issue #59): a fixed-width text, and a JSON view that
//! carries every expression's text form beside the package. Neither depends on a terminal, and
//! both are deterministic: the same package renders to the same bytes.

use mantra_model::ModelPackage;
use serde_json::{json, Map, Value};
use std::fmt::Write as _;

use crate::expression_text::{node, print_value, Declarations};
use crate::{grammar_text, spec_text};

/// What compiling the package says.
pub struct Compilation {
    pub compile_error: Option<String>,
    pub semantic_hash: Option<String>,
    pub notices: Vec<String>,
}

/// Compiles the package and reads what a rendering reports of it.
pub fn compilation(package: &ModelPackage) -> Compilation {
    match package.compile() {
        Ok(plan) => Compilation {
            compile_error: None,
            semantic_hash: package.semantic_hash().ok(),
            notices: plan
                .compilation_notices()
                .iter()
                .map(|n| {
                    serde_json::to_value(n)
                        .map(|v| v.to_string())
                        .unwrap_or_default()
                })
                .collect(),
        },
        Err(e) => Compilation {
            compile_error: Some(e.to_string()),
            semantic_hash: None,
            notices: Vec::new(),
        },
    }
}

/// Every expression root of the model, by JSON pointer, with its text.
pub fn expression_texts(model: &Value, declarations: &Declarations) -> Vec<(String, String)> {
    fn walk(value: &Value, pointer: &str, d: &Declarations, out: &mut Vec<(String, String)>) {
        match value {
            Value::Object(map) => {
                if map
                    .get("op")
                    .and_then(Value::as_str)
                    .is_some_and(|op| node(op).is_some())
                {
                    out.push((pointer.to_string(), print_value(value, d)));
                    return;
                }
                for (key, child) in map {
                    walk(child, &format!("{pointer}/{key}"), d, out);
                }
            }
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    walk(item, &format!("{pointer}/{i}"), d, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(model, "", declarations, &mut out);
    out
}

/// The JSON view: the package, the compilation, and `text`, every expression's text form keyed
/// by its JSON pointer within `scientific_model`.
pub fn describe(package: &ModelPackage) -> Value {
    let compilation = compilation(package);
    let model = serde_json::to_value(&package.scientific_model).expect("a model serializes");
    let declarations = Declarations::of_value(&model);
    let text: Map<String, Value> = expression_texts(&model, &declarations)
        .into_iter()
        .map(|(pointer, text)| (pointer, Value::String(text)))
        .collect();
    json!({
        "schema_version": package.schema_version,
        "scientific_model": package.scientific_model.id.0,
        "compiles": compilation.compile_error.is_none(),
        "compile_error": compilation.compile_error,
        "semantic_hash": compilation.semantic_hash,
        "notices": compilation.notices,
        "status": crate::status::package_status(package),
        "package": serde_json::to_value(package).expect("a package serializes"),
        "text": text,
    })
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "-".into(),
        other => other.to_string(),
    }
}

fn table(rows: &[Vec<String>]) -> String {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..columns)
        .map(|c| {
            rows.iter()
                .map(|r| r.get(c).map_or(0, |s| s.chars().count()))
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut out = String::new();
    for row in rows {
        let mut line = String::from("  ");
        for (c, cell) in row.iter().enumerate() {
            if c > 0 {
                line.push_str("  ");
            }
            if c + 1 == row.len() {
                line.push_str(cell);
            } else {
                let _ = write!(line, "{cell:<width$}", width = widths[c]);
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// The text view.
pub fn render(package: &ModelPackage) -> String {
    let compilation = compilation(package);
    let model = serde_json::to_value(&package.scientific_model).expect("a model serializes");
    let d = Declarations::of_value(&model);
    let text = |value: &Value| print_value(value, &d);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "model {} ({})",
        package.scientific_model.id.0, package.schema_version
    );
    match &compilation.compile_error {
        None => {
            let _ = writeln!(out, "compiles: yes");
            if let Some(hash) = &compilation.semantic_hash {
                let _ = writeln!(out, "semantic hash: {hash}");
            }
        }
        Some(error) => {
            let _ = writeln!(out, "compiles: no — {error}");
        }
    }

    let parameters = model["parameters"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(out, "\nparameters ({})", parameters.len());
    // A network's weights (issue #56) are counted under their network, not listed one by one.
    let networks = model["networks"].as_array().cloned().unwrap_or_default();
    let weight_ids: std::collections::BTreeSet<String> = networks
        .iter()
        .flat_map(|network| network["layers"].as_array().cloned().unwrap_or_default())
        .flat_map(|layer| {
            let mut slots = layer["weights"].as_array().cloned().unwrap_or_default();
            slots.extend(layer["bias"].as_array().cloned().unwrap_or_default());
            slots
        })
        .filter_map(|slot| slot["parameter"].as_str().map(str::to_string))
        .collect();
    let rows: Vec<Vec<String>> = parameters
        .iter()
        .filter(|p| !p["id"].as_str().is_some_and(|id| weight_ids.contains(id)))
        .map(|p| {
            vec![
                scalar(&p["id"]),
                scalar(&p["value"]),
                scalar(&p["unit"]["symbol"]),
                scalar(&p["domain"]),
                scalar(&p["role"]),
            ]
        })
        .collect();
    out.push_str(&table(&rows));

    let blocks = model["random_effects"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let _ = writeln!(out, "\nrandom effects ({} blocks)", blocks.len());
    for (index, block) in blocks.iter().enumerate() {
        let typed = &package.scientific_model.random_effects[index];
        let effects: Vec<String> = block["effects"]
            .as_array()
            .into_iter()
            .flatten()
            .map(scalar)
            .collect();
        let level = match &block["level"] {
            Value::Null => "subject".to_string(),
            Value::String(s) => s.clone(),
            Value::Object(map) => map.keys().next().cloned().unwrap_or_default(),
            other => other.to_string(),
        };
        let _ = writeln!(
            out,
            "  {} ({level}): {}",
            scalar(&block["id"]),
            effects.join(" ")
        );
        for (key, label) in [
            ("covariance", "covariance"),
            ("covariance_cholesky", "cholesky factor"),
        ] {
            if let Some(rows) = block[key].as_array() {
                if !rows.is_empty() {
                    let _ = writeln!(out, "    {label}:");
                    let cells: Vec<Vec<String>> = rows
                        .iter()
                        .map(|r| r.as_array().into_iter().flatten().map(scalar).collect())
                        .collect();
                    for line in table(&cells).lines() {
                        let _ = writeln!(out, "    {line}");
                    }
                }
            }
        }
        // A level and a structure in the form their leaves take (issue #396).
        if !typed.level.is_subject() {
            let _ = writeln!(
                out,
                "    level: {}",
                spec_text::print_level(&typed.level).line()
            );
        }
        if !block["same"].is_null() {
            let _ = writeln!(out, "    same: {}", block["same"]);
        }
        if let Some(structure) = &typed.structure {
            let _ = writeln!(
                out,
                "    structure: {}",
                spec_text::structure_flags(Some(structure))
            );
        }
    }

    let individuals = model["individual_parameters"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let _ = writeln!(out, "\nindividual parameters ({})", individuals.len());
    for p in &individuals {
        let _ = writeln!(
            out,
            "  {} = {}  [{}]",
            scalar(&p["id"]),
            text(&p["expression"]),
            scalar(&p["unit"]["symbol"])
        );
    }

    let components = model["components"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(out, "\ncomponents ({})", components.len());
    for component in &components {
        let _ = writeln!(
            out,
            "  {}: {}",
            scalar(&component["id"]),
            scalar(&component["kind"])
        );
        if let Some(states) = component["compartments"].as_array() {
            let names: Vec<String> = states.iter().map(scalar).collect();
            let _ = writeln!(out, "    states: {}", names.join(" "));
            if let Some(derivatives) = component["derivatives"].as_array() {
                for (state, derivative) in names.iter().zip(derivatives) {
                    let _ = writeln!(out, "    d({state})/dt = {}", text(derivative));
                }
            }
        }
        if let Some(map) = component.as_object() {
            for (key, value) in map {
                if matches!(key.as_str(), "id" | "kind" | "compartments" | "derivatives") {
                    continue;
                }
                let _ = writeln!(out, "    {key} = {}", scalar(value));
            }
        }
    }

    let endpoints = model["endpoints"].as_array().cloned().unwrap_or_default();
    let _ = writeln!(out, "\nendpoints ({})", endpoints.len());
    // Each likelihood in the text form `add-endpoint --likelihood` takes (issue #396).
    for endpoint in &endpoints {
        let _ = writeln!(
            out,
            "  {}: {} {} — {}",
            scalar(&endpoint["id"]),
            scalar(&endpoint["component"]),
            prediction(&endpoint["prediction"]),
            grammar_text::print_value("ObservationLikelihood", &endpoint["likelihood"], &d)
        );
    }
    // Shared hidden chains (issue #386) and model-event rules and registers (issue #194), in the
    // form `add-hidden-chain --chain`, `add-model-event --rule` and `add-model-event-register`
    // take (issue #396).
    for (key, title, definition) in [
        ("hidden_markov_chains", "hidden chains", "HiddenMarkovChain"),
        ("model_events", "model-event rules", "ModelEventRule"),
    ] {
        if let Some(entries) = model[key].as_array().filter(|e| !e.is_empty()) {
            let _ = writeln!(out, "\n{title} ({})", entries.len());
            for entry in entries {
                let _ = writeln!(
                    out,
                    "  {}: {}",
                    scalar(&entry["id"]),
                    grammar_text::print_value(definition, entry, &d)
                );
            }
        }
    }
    if let Some(registers) = model["model_event_registers"]
        .as_array()
        .filter(|e| !e.is_empty())
    {
        let _ = writeln!(out, "\nmodel-event registers ({})", registers.len());
        for register in registers {
            let _ = writeln!(
                out,
                "  {}: --initial {}",
                scalar(&register["id"]),
                scalar(&register["initial"])
            );
        }
    }

    // Networks (issue #56), one line each and a line per layer.
    if !networks.is_empty() {
        let _ = writeln!(
            out,
            "\nnetworks ({}, {} weight parameters listed here, not above)",
            networks.len(),
            weight_ids.len()
        );
        for network in &networks {
            let names = |key: &str| {
                network[key]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|entry| {
                        format!(
                            "{} [{}]",
                            scalar(&entry["id"]),
                            scalar(&entry["unit"]["symbol"])
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                out,
                "  {}: ({}) -> ({})",
                scalar(&network["id"]),
                names("inputs"),
                names("outputs")
            );
            for (index, layer) in network["layers"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                let bias = layer["bias"].as_array().is_some_and(|b| !b.is_empty());
                let skip = layer["skip_from"]
                    .as_u64()
                    .map(|from| format!(", skip from {from}"))
                    .unwrap_or_default();
                let _ = writeln!(
                    out,
                    "    layer {}: {} x {}{}{skip}",
                    index + 1,
                    scalar(&layer["width"]),
                    scalar(&layer["activation"]),
                    if bias { " + bias" } else { "" }
                );
            }
            if let Some(recipe) = network["initialization"].as_object() {
                let _ = writeln!(
                    out,
                    "    initialization: {} seed {}",
                    scalar(&recipe["method"]),
                    scalar(&recipe["seed"])
                );
            }
        }
    }

    // Parameter relations (issue #98), one line each: `ID: B gt A by D (ratio)`.
    if let Some(relations) = model["parameter_relations"]
        .as_array()
        .filter(|relations| !relations.is_empty())
    {
        let _ = writeln!(out, "\nparameter relations");
        let list = |value: &Value| -> String {
            value
                .as_array()
                .into_iter()
                .flatten()
                .map(scalar)
                .collect::<Vec<_>>()
                .join(", ")
        };
        for relation in relations {
            let mut line = format!(
                "  {}: [{}] {} [{}]",
                scalar(&relation["id"]),
                list(&relation["dependent"]),
                scalar(&relation["kind"]),
                list(&relation["source"])
            );
            if !relation["block"].is_null() {
                line.push_str(&format!(" in block {}", scalar(&relation["block"])));
            }
            if !relation["auxiliary"].is_null() {
                line.push_str(&format!(" by {}", scalar(&relation["auxiliary"])));
            }
            if !relation["form"].is_null() {
                line.push_str(&format!(" ({})", scalar(&relation["form"])));
            }
            let _ = writeln!(out, "{line}");
        }
    }

    // Covariate imputations and the interface in the form their leaves take (issue #396).
    let covariates = &package.scientific_model.covariates;
    if !covariates.is_empty() {
        let _ = writeln!(out, "\ncovariates");
        for declaration in covariates {
            let _ = writeln!(
                out,
                "  {}: {}",
                declaration.id.0,
                spec_text::print_imputation(&declaration.imputation)
            );
        }
    }
    if let Some(interface) = &package.scientific_model.interface {
        let _ = writeln!(out, "\ninterface");
        for port in &interface.inputs {
            let _ = writeln!(
                out,
                "  input {} <- {}  [{}]",
                port.id.0, port.covariate.0, port.unit.symbol
            );
        }
        for (port, value) in interface.outputs.iter().zip(
            model["interface"]["outputs"]
                .as_array()
                .into_iter()
                .flatten(),
        ) {
            let unit = port
                .unit
                .as_ref()
                .map(|unit| format!("  [{}]", unit.symbol))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  output {} = {}{unit}",
                port.id.0,
                text(&value["expression"])
            );
        }
    }

    for (key, title) in [
        ("dose_values", "dose values"),
        ("iov_lumped", "iov_lumped"),
        ("random_effect_transforms", "random-effect transforms"),
        ("population_mixture", "population mixture"),
        ("gauss_hermite_cohort", "Gauss-Hermite cohort"),
        ("residual_effects", "residual effects"),
        ("bounded_variability", "bounded variability"),
        ("frem", "FREM covariates and trajectories"),
    ] {
        let value = &model[key];
        let empty = value.is_null()
            || value.as_array().is_some_and(Vec::is_empty)
            || value.as_object().is_some_and(Map::is_empty);
        if !empty {
            let _ = writeln!(out, "\n{title}");
            let _ = writeln!(out, "  {value}");
        }
    }

    if !compilation.notices.is_empty() {
        let _ = writeln!(out, "\nnotices ({})", compilation.notices.len());
        for notice in &compilation.notices {
            let _ = writeln!(out, "  {notice}");
        }
    }
    out
}

/// An endpoint's prediction in the form `mantra model add-endpoint --prediction` takes:
/// `central_concentration`, `compartment=ID` or `output=ID` (issue #396).
pub(crate) fn prediction(value: &Value) -> String {
    for key in ["compartment", "output"] {
        if let Some(id) = value.get(key).and_then(|v| v["id"].as_str()) {
            return format!("{key}={id}");
        }
    }
    scalar(value)
}
