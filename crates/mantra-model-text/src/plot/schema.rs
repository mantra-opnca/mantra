//! The figure format's own schema, by which every row that is not a name or a table is read: a
//! field or word added to the format can be written in a document the day it exists.

use std::sync::LazyLock;

use mantra_plot_spec::Figure;
use serde_json::{json, Map, Value};

/// The schema of a figure with every `$ref` replaced by what it names. The format nests and never
/// recurs, so this ends.
static FIGURE: LazyLock<Value> = LazyLock::new(|| {
    let schema = serde_json::to_value(schemars::schema_for!(Figure)).expect("a schema serializes");
    inline(&schema, &schema["$defs"])
});

fn inline(schema: &Value, definitions: &Value) -> Value {
    match schema {
        // Any value at all (a recorded parameter): one number, word, string or truth value.
        Value::Bool(true) => json!({"anyOf": [
            {"type": "number"}, {"type": "boolean"}, {"type": "string"},
        ]}),
        Value::Array(items) => items.iter().map(|s| inline(s, definitions)).collect(),
        Value::Object(object) => {
            let mut out = Map::new();
            if let Some(name) = object.get("$ref").and_then(Value::as_str) {
                let name = name.rsplit('/').next().unwrap_or_default();
                if let Value::Object(named) = inline(&definitions[name], definitions) {
                    out = named;
                }
            }
            for (key, value) in object {
                let value = match key.as_str() {
                    "$ref" | "$defs" | "description" | "title" => continue,
                    // What is no schema.
                    "required" | "enum" | "const" | "default" | "type" => value.clone(),
                    // A pair of one kind is a list of it; its length is the format's to check.
                    "prefixItems" => {
                        out.insert("items".into(), inline(&value[0], definitions));
                        continue;
                    }
                    "properties" => value
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(field, s)| (field.clone(), inline(s, definitions)))
                        .collect(),
                    _ if value.is_object() || value.is_array() => inline(value, definitions),
                    "additionalProperties" if value == &Value::Bool(true) => {
                        inline(value, definitions)
                    }
                    _ => value.clone(),
                };
                out.insert(key.clone(), value);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// The schema of a field of the figure.
pub(super) fn of_figure(field: &str) -> &'static Value {
    known(&FIGURE["properties"][field], field)
}

/// The schema of one item of a list field of the figure.
pub(super) fn item_of(field: &str) -> &'static Value {
    known(&FIGURE["properties"][field]["items"], field)
}

/// The schema of a field of a layer.
pub(super) fn of_layer(field: &str) -> &'static Value {
    known(
        &FIGURE["properties"]["layers"]["items"]["properties"][field],
        field,
    )
}

/// The schema of a field of a layer's interval.
pub(super) fn of_interval(field: &str) -> &'static Value {
    let interval = of_layer("interval");
    let either = interval["anyOf"].as_array().into_iter().flatten();
    let object = either
        .chain([interval])
        .find(|s| s["properties"].is_object())
        .expect("an interval has fields");
    known(&object["properties"][field], field)
}

/// The schema of a field of a facet with one way of laying panels out.
pub(super) fn of_facet(kind: &str, field: &str) -> &'static Value {
    let facet = of_figure("facet");
    let options = |s: &'static Value| s["oneOf"].as_array().or(s["anyOf"].as_array());
    let all = options(facet).into_iter().flatten();
    let all = all.flat_map(|s| match options(s) {
        Some(inner) => inner.iter().collect::<Vec<_>>(),
        None => vec![s],
    });
    let object = all
        .into_iter()
        .find(|s| s["properties"]["kind"]["const"] == kind)
        .expect("a facet has the kind");
    known(&object["properties"][field], field)
}

/// The schema of a column's role.
pub(super) fn of_column(field: &str) -> &'static Value {
    let column = &item_of("tables")["properties"]["columns"]["items"];
    known(&column["properties"][field], field)
}

fn known(schema: &'static Value, field: &str) -> &'static Value {
    assert!(!schema.is_null(), "a figure has the field `{field}`");
    schema
}

/// The aesthetics a layer may map, as the format spells them.
pub(super) fn aesthetics() -> impl Iterator<Item = &'static str> {
    let mapping = of_layer("mapping")["properties"].as_object();
    mapping.into_iter().flatten().map(|(name, _)| name.as_str())
}

/// Every word and tag a schema takes at its own level.
pub(super) fn words(schema: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    out.extend(schema["const"].as_str());
    let listed = schema["enum"].as_array().into_iter().flatten();
    out.extend(listed.filter_map(Value::as_str));
    out.extend(schema["properties"]["kind"]["const"].as_str());
    out.extend(schema["properties"]["state"]["const"].as_str());
    for key in ["oneOf", "anyOf"] {
        for alternative in schema[key].as_array().into_iter().flatten() {
            out.extend(words(alternative));
        }
    }
    out
}

/// Whether a schema is a list's.
pub(super) fn is_list(schema: &Value) -> bool {
    match &schema["type"] {
        Value::String(t) => t == "array",
        Value::Array(types) => types.iter().any(|t| t == "array"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_left_by_reference_and_every_field_is_found() {
        assert!(!FIGURE.to_string().contains("$ref"));
        for field in ["x", "y", "z", "fill", "aspect", "scene", "frame"] {
            of_figure(field);
        }
        assert!(words(of_layer("geom")).contains(&"error_bar"));
        assert!(words(of_interval("qualification")).contains(&"not_stated"));
        assert!(words(of_facet("wrap", "scales")).contains(&"free_x"));
        assert!(words(of_column("role")).contains(&"source_row"));
        assert!(aesthetics().any(|a| a == "x_offset"));
    }
}
