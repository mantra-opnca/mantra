//! Presentation hints: labels, groups, order, explanations and suggestion sources.
//!
//! A hint never changes what is valid and never supplies a value: it is how a field is presented
//! in guided entry and `show`. Each hint names its field by an instance pointer pattern (`*` for
//! any element or map key), and a test holds every pattern to a field its schema declares.

use crate::pointer;
use crate::schema::SchemaGraph;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Where guided entry may offer values from, read from a supplied context artifact. A suggestion
/// is offered for the author to pick; it is never written without that pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Suggest {
    /// The header of the CSV supplied as context `data`.
    CsvHeader,
    /// The endpoint ids of the model supplied as context `model`.
    ModelEndpoints,
}

/// The hint for one field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldHint {
    /// The field, as an instance pointer pattern (`/columns/id`, `/layers/*/geometry`).
    pub at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Lower first among a node's fields; fields without an order follow in schema order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggest: Option<Suggest>,
}

/// An entry's hints.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Hints {
    pub fields: Vec<FieldHint>,
}

impl Hints {
    pub fn field(mut self, hint: FieldHint) -> Self {
        self.fields.push(hint);
        self
    }

    /// The hint for an instance pointer, matching `*` to any one token.
    pub fn for_pointer(&self, instance_pointer: &str) -> Option<&FieldHint> {
        let tokens = pointer::parse(instance_pointer).ok()?;
        self.fields.iter().find(|hint| {
            pointer::parse(&hint.at).is_ok_and(|pattern| {
                pattern.len() == tokens.len()
                    && pattern.iter().zip(&tokens).all(|(p, t)| p == "*" || p == t)
            })
        })
    }

    /// Every hint whose pattern names no field of `graph`.
    pub fn dangling(&self, graph: &SchemaGraph) -> Vec<String> {
        let declared: Vec<String> = graph
            .described_properties()
            .into_iter()
            .map(|(pointer, _)| pointer)
            .collect();
        self.fields
            .iter()
            .filter(|hint| !hint.at.is_empty() && !declared.contains(&hint.at))
            .map(|hint| hint.at.clone())
            .collect()
    }
}
