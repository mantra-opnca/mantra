//! The structural diff between two package documents.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

use crate::apply::id_of;

/// What a change did at one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Removed,
    Changed,
}

/// One entry of a structural diff. Paths name array members by their `id` where they have one
/// (`scientific_model.parameters[id=CL].value`), by index otherwise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiffEntry {
    pub path: String,
    pub change: ChangeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
}

/// A structural diff between two model packages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelDiff {
    pub changes: Vec<DiffEntry>,
}

// ---- the structural diff ----------------------------------------------------------------------

/// The structural diff from `before` to `after`.
pub fn diff(before: &Value, after: &Value) -> ModelDiff {
    let mut changes = Vec::new();
    walk("", before, after, &mut changes);
    ModelDiff { changes }
}

fn join(path: &str, segment: &str) -> String {
    if path.is_empty() {
        segment.to_string()
    } else if segment.starts_with('[') {
        format!("{path}{segment}")
    } else {
        format!("{path}.{segment}")
    }
}

fn walk(path: &str, before: &Value, after: &Value, out: &mut Vec<DiffEntry>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let here = join(path, key);
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => walk(&here, x, y, out),
                    (Some(x), None) => out.push(entry(here, ChangeKind::Removed, Some(x), None)),
                    (None, Some(y)) => out.push(entry(here, ChangeKind::Added, None, Some(y))),
                    (None, None) => {}
                }
            }
        }
        (Value::Array(a), Value::Array(b))
            if a.iter().chain(b.iter()).all(|v| id_of(v).is_some()) =>
        {
            let ids: Vec<&str> = {
                let mut seen = BTreeSet::new();
                a.iter()
                    .chain(b.iter())
                    .filter_map(id_of)
                    .filter(|id| seen.insert(*id))
                    .collect()
            };
            for id in ids {
                let here = join(path, &format!("[id={id}]"));
                let x = a.iter().find(|v| id_of(v) == Some(id));
                let y = b.iter().find(|v| id_of(v) == Some(id));
                match (x, y) {
                    (Some(x), Some(y)) => walk(&here, x, y, out),
                    (Some(x), None) => out.push(entry(here, ChangeKind::Removed, Some(x), None)),
                    (None, Some(y)) => out.push(entry(here, ChangeKind::Added, None, Some(y))),
                    (None, None) => {}
                }
            }
        }
        // A list of strings (capability requirements, effect names) is read as a set: what was
        // added and what was removed, not every index that shifted.
        (Value::Array(a), Value::Array(b)) if a.iter().chain(b.iter()).all(Value::is_string) => {
            for x in a.iter().filter(|x| !b.contains(x)) {
                out.push(entry(join(path, "[]"), ChangeKind::Removed, Some(x), None));
            }
            for y in b.iter().filter(|y| !a.contains(y)) {
                out.push(entry(join(path, "[]"), ChangeKind::Added, None, Some(y)));
            }
            if a.iter().all(|x| b.contains(x)) && b.iter().all(|y| a.contains(y)) {
                out.push(entry(
                    path.to_string(),
                    ChangeKind::Changed,
                    Some(before),
                    Some(after),
                ));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                walk(&join(path, &format!("[{index}]")), x, y, out);
            }
        }
        _ => out.push(entry(
            path.to_string(),
            ChangeKind::Changed,
            Some(before),
            Some(after),
        )),
    }
}

fn entry(
    path: String,
    change: ChangeKind,
    before: Option<&Value>,
    after: Option<&Value>,
) -> DiffEntry {
    DiffEntry {
        path,
        change,
        before: before.cloned(),
        after: after.cloned(),
    }
}
