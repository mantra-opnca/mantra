//! The `conversion_factor` leaf (issue #240, `docs/unit-definitions.md`): a declared unit
//! conversion read inside a model's own equations.
//!
//! The leaf is typed by the unit check (`to / from`, the conversion required to exist under the
//! model's `unit_definitions`), then lowered here to the literal factor before anything else
//! compiles, so no evaluator, derivative or kernel sees it: a definition is a fixed constant with
//! no derivative (the issue's Q1). The plan keeps the authored model, leaf included.

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::{MantraError, Result};
use serde_json::Value;

use crate::ScientificModel;

const OP: &str = "conversion_factor";

/// Whether any expression of `model` reads a `conversion_factor`.
pub(crate) fn has_conversion_factors(model: &ScientificModel) -> Result<bool> {
    let value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    Ok(contains(&value))
}

fn contains(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some(OP) || map.values().any(contains)
        }
        Value::Array(items) => items.iter().any(contains),
        _ => false,
    }
}

/// `model` with every `conversion_factor` replaced by its declared factor as a literal.
pub(crate) fn lower_conversion_factors(model: &ScientificModel) -> Result<ScientificModel> {
    let definitions = ResolvedUnitDefinitions::from_optional(model.unit_definitions.as_ref())?;
    let mut value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    lower(&mut value, &definitions)?;
    serde_json::from_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

fn lower(value: &mut Value, definitions: &ResolvedUnitDefinitions) -> Result<()> {
    match value {
        Value::Object(map) if map.get("op").and_then(Value::as_str) == Some(OP) => {
            let symbol = |key: &str| {
                map.get(key)
                    .and_then(|unit| unit.get("symbol"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        MantraError::Validation(format!("conversion_factor has no `{key}` unit"))
                    })
            };
            let (from, to) = (symbol("from")?, symbol("to")?);
            let factor = definitions
                .conversion(&from, &to)
                .map_err(|e| MantraError::Validation(format!("conversion_factor: {e}")))?
                .factor;
            *value = serde_json::json!({"op": "constant", "value": factor});
            Ok(())
        }
        Value::Object(map) => map.values_mut().try_for_each(|v| lower(v, definitions)),
        Value::Array(items) => items.iter_mut().try_for_each(|v| lower(v, definitions)),
        _ => Ok(()),
    }
}
