//! A draft's status: the required fields it lacks, the unions it leaves unresolved, every check
//! layer, and the commands that would move it on. Also the pointer-level diff an edit reports and
//! the edit and export reports.

use crate::catalog::{Context, Entry, IdentifiedBy};
use crate::check::{self, CheckReport};
use crate::draft::{Applied, Draft, Operation};
use crate::pointer;
use crate::schema::{json_type, scalar_text, LocateError, SchemaGraph};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const DOCUMENT_EDIT_SCHEMA: &str = "mantra.document-edit/v1alpha1";
pub const DOCUMENT_STATUS_SCHEMA: &str = "mantra.document-status/v1alpha1";
pub const DOCUMENT_EXPORT_SCHEMA: &str = "mantra.document-export/v1alpha1";

/// A required field the draft lacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Missing {
    pub pointer: String,
    /// What the field takes (`string`, `integer`, `object`, `choice`).
    pub kind: String,
    /// The alternatives, where the field is a union.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
    /// The values allowed, where the schema lists them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub repair: String,
}

/// A union whose alternative the draft does not settle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Unresolved {
    pub pointer: String,
    pub candidates: Vec<String>,
    pub repair: String,
}

/// `mantra.document-status/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Status {
    pub schema_version: String,
    pub key: String,
    pub schema_id: String,
    /// No required field missing, no union unresolved, and the export gate passed (schema, typed
    /// and standalone layers; context where supplied).
    pub complete: bool,
    pub missing: Vec<Missing>,
    pub unresolved: Vec<Unresolved>,
    /// The choices recorded, by pointer.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub choices: BTreeMap<String, String>,
    pub check: CheckReport,
    /// Commands that move the draft on, most pressing first.
    pub next: Vec<String>,
}

/// The status of `draft` against `entry`, its checks run with `context`. `name` is how repairs
/// name the draft.
pub fn status(entry: &Entry, draft: &Draft, context: &Context, name: &str) -> Status {
    let graph = entry.graph();
    let mut missing = Vec::new();
    let mut unresolved = Vec::new();
    walk(
        graph,
        &draft.instance,
        &draft.choices,
        "",
        name,
        &mut missing,
        &mut unresolved,
    );
    let check = check::check_value(
        entry,
        &draft.instance,
        IdentifiedBy::Requested,
        check::sha256_hex(&serialize(&draft.instance)),
        Vec::new(),
        context,
    );
    let mut next: Vec<String> = unresolved.iter().map(|u| u.repair.clone()).collect();
    next.extend(missing.iter().map(|m| m.repair.clone()));
    if missing.is_empty() && unresolved.is_empty() {
        for layer in &check.layers {
            for diagnostic in &layer.diagnostics {
                if diagnostic.is_error() {
                    next.push(match &diagnostic.repair {
                        Some(repair) => repair.replace("DRAFT", name),
                        None => format!(
                            "fix {}: {}",
                            if diagnostic.instance_pointer.is_empty() {
                                "(document)"
                            } else {
                                &diagnostic.instance_pointer
                            },
                            diagnostic.message
                        ),
                    });
                }
            }
        }
    }
    if next.is_empty() {
        next.push(format!("mantra document export {name} --output FILE"));
    }
    next.truncate(12);
    Status {
        schema_version: DOCUMENT_STATUS_SCHEMA.into(),
        key: entry.key.clone(),
        schema_id: entry.schema_id.clone(),
        complete: missing.is_empty() && unresolved.is_empty() && check.gate(),
        missing,
        unresolved,
        choices: draft.choices.clone(),
        check,
        next,
    }
}

fn shell_quote(pointer_text: &str) -> String {
    format!("'{}'", pointer_text.replace('\'', "'\\''"))
}

fn walk(
    graph: &SchemaGraph,
    instance: &Value,
    choices: &BTreeMap<String, String>,
    at: &str,
    name: &str,
    missing: &mut Vec<Missing>,
    unresolved: &mut Vec<Unresolved>,
) {
    let located = match graph.locate(instance, at, choices) {
        Ok(located) => located,
        Err(LocateError::Unresolved {
            instance_pointer,
            candidates,
            ..
        }) => {
            if !unresolved.iter().any(|u| u.pointer == instance_pointer) {
                unresolved.push(Unresolved {
                    repair: format!(
                        "mantra document choose {name} {} {}",
                        shell_quote(&instance_pointer),
                        candidates.first().cloned().unwrap_or_default()
                    ),
                    pointer: instance_pointer,
                    candidates,
                });
            }
            return;
        }
        Err(_) => return,
    };
    let Some(facets) = located.facets else {
        return;
    };
    let Some(tokens) = pointer::parse(at).ok() else {
        return;
    };
    let Some(value) = pointer::get(instance, &tokens) else {
        return;
    };
    match value {
        Value::Object(map) => {
            // Depth first, in the order the contract declares its fields, so a field's own parts
            // come straight after it.
            for property in &facets.properties {
                let child = pointer::child(at, &property.name);
                if map.contains_key(&property.name) {
                    walk(graph, instance, choices, &child, name, missing, unresolved);
                } else if property.required {
                    missing.push(missing_field(graph, &property.pointer, &child, name));
                }
            }
            for key in map.keys().filter(|key| facets.property(key).is_none()) {
                walk(
                    graph,
                    instance,
                    choices,
                    &pointer::child(at, key),
                    name,
                    missing,
                    unresolved,
                );
            }
        }
        Value::Array(items) => {
            for index in 0..items.len() {
                walk(
                    graph,
                    instance,
                    choices,
                    &pointer::child(at, &index.to_string()),
                    name,
                    missing,
                    unresolved,
                );
            }
        }
        _ => {}
    }
}

fn missing_field(graph: &SchemaGraph, schema_pointer: &str, at: &str, name: &str) -> Missing {
    let facets = graph.facets(schema_pointer).unwrap_or_default();
    let quoted = shell_quote(at);
    if let Some((_, union)) = &facets.union {
        let alternatives: Vec<String> = graph
            .leaf_alternatives(union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        return Missing {
            pointer: at.into(),
            kind: "choice".into(),
            repair: format!(
                "mantra document choose {name} {quoted} {}",
                alternatives.first().cloned().unwrap_or_default()
            ),
            alternatives,
            allowed: Vec::new(),
            description: facets.description,
        };
    }
    let allowed: Vec<String> = facets
        .enumeration
        .iter()
        .flatten()
        .chain(facets.constant.iter())
        .map(scalar_text)
        .collect();
    let kind = facets.type_name();
    let repair = if facets.is_object() {
        format!("mantra document set {name} {quoted} --object")
    } else if facets.is_array() {
        let flag = item_flag(graph, &facets);
        let value = if matches!(flag, "object" | "array") {
            ""
        } else {
            " VALUE"
        };
        format!(
            "mantra document insert {name} {} --{flag}{value}",
            shell_quote(&format!("{at}/-"))
        )
    } else {
        let flag = scalar_flag(&kind);
        let value = facets
            .constant
            .as_ref()
            .or(facets.enumeration.as_ref().and_then(|e| e.first()))
            .map(scalar_text)
            .unwrap_or_else(|| "VALUE".into());
        format!("mantra document set {name} {quoted} --{flag} {value}")
    };
    Missing {
        pointer: at.into(),
        kind,
        alternatives: Vec::new(),
        allowed,
        description: facets.description,
        repair,
    }
}

fn scalar_flag(kind: &str) -> &'static str {
    if kind.starts_with("integer") {
        "integer"
    } else if kind.starts_with("number") {
        "number"
    } else if kind.starts_with("boolean") {
        "boolean"
    } else {
        "string"
    }
}

fn item_flag(graph: &SchemaGraph, facets: &crate::schema::Facets) -> &'static str {
    match graph.item_schema(facets, 0) {
        Some(crate::schema::ChildSchema::Declared(p)) => match graph.facets(&p) {
            Ok(f) if f.is_object() => "object",
            Ok(f) if f.union.is_some() => "object",
            Ok(f) => scalar_flag(&f.type_name()),
            Err(_) => "string",
        },
        _ => "string",
    }
}

/// A document's bytes as exported: sorted keys, two-space indent, a final newline.
pub fn serialize(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec_pretty(value).unwrap_or_default();
    bytes.push(b'\n');
    bytes
}

/// One pointer-level change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Change {
    /// `add`, `remove` or `replace`.
    pub op: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
}

/// The changes from `before` to `after`, deepest first where a container is kept.
pub fn diff(before: &Value, after: &Value) -> Vec<Change> {
    let mut out = Vec::new();
    diff_at(before, after, "", &mut out);
    out
}

fn diff_at(before: &Value, after: &Value, at: &str, out: &mut Vec<Change>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                let here = pointer::child(at, key);
                match b.get(key) {
                    Some(other) => diff_at(value, other, &here, out),
                    None => out.push(Change {
                        op: "remove".into(),
                        path: here,
                        before: Some(value.clone()),
                        after: None,
                    }),
                }
            }
            for (key, value) in b {
                if !a.contains_key(key) {
                    out.push(Change {
                        op: "add".into(),
                        path: pointer::child(at, key),
                        before: None,
                        after: Some(value.clone()),
                    });
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            let shared = a.len().min(b.len());
            for index in 0..shared {
                diff_at(
                    &a[index],
                    &b[index],
                    &pointer::child(at, &index.to_string()),
                    out,
                );
            }
            for (index, value) in a.iter().enumerate().skip(shared).rev() {
                out.push(Change {
                    op: "remove".into(),
                    path: pointer::child(at, &index.to_string()),
                    before: Some(value.clone()),
                    after: None,
                });
            }
            for (index, value) in b.iter().enumerate().skip(shared) {
                out.push(Change {
                    op: "add".into(),
                    path: pointer::child(at, &index.to_string()),
                    before: None,
                    after: Some(value.clone()),
                });
            }
        }
        _ => out.push(Change {
            op: "replace".into(),
            path: at.into(),
            before: Some(before.clone()),
            after: Some(after.clone()),
        }),
    }
}

/// `mantra.document-edit/v1alpha1`: what an editing leaf did to a draft.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditReport {
    pub schema_version: String,
    /// The draft file.
    pub draft: String,
    pub key: String,
    /// The operations this invocation applied, in order.
    pub operations: Vec<Operation>,
    pub applied: Applied,
    /// The instance's changes, pointer by pointer.
    pub changes: Vec<Change>,
    /// SHA-256 of the draft bytes this edit writes (or would write): `--expect-digest` holds a
    /// commit to it.
    pub result_digest: String,
    /// Whether the draft file was written (not under `--dry-run` or `--preview`).
    pub written: bool,
    pub status: Status,
}

/// `mantra.document-export/v1alpha1`: what an export wrote or would write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportReport {
    pub schema_version: String,
    pub output: String,
    pub key: String,
    pub schema_id: String,
    /// SHA-256 of the exported bytes.
    pub sha256: String,
    /// `source` (the opened file's own bytes: the instance is unchanged) or `serialized`.
    pub bytes: String,
    /// Changes against the file already at the destination, where there is one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replaces: Vec<Change>,
    pub written: bool,
    pub check: CheckReport,
}

/// A value's type as a status line names it.
pub fn kind_of(value: &Value) -> &'static str {
    json_type(value)
}
