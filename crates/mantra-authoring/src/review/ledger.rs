//! The review's coverage ledger (issue #407): every field the scientific model declares, each
//! either `interpreted` by a section of the review, rendered `generic` (its value shown as it is,
//! without specialized prose), or `unavailable` (a string the reference walk does not classify, so
//! its role cannot be stated). The ledger is computed from the package's own JSON, so a field the
//! grammar gains appears here without an edit to the review, and it is generic until a section
//! claims it: a summarized parent never claims a child it did not render.
//!
//! What a section renders it claims by JSON pointer (within `scientific_model`): a leaf is
//! interpreted when a claim is the leaf or an ancestor of it. An ancestor claim is made only for a
//! value its renderer prints whole: an expression (printed by `expression_text`, every node) or a
//! typed value its renderer destructures without `..`.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expression_text::{print_value, Declarations};

use super::references::{is_expression, ReferenceCoverage};

/// How a field is accounted for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum FieldState {
    /// A section of the review states what it means.
    Interpreted { by: String },
    /// Its value is shown as declared, with no specialized interpretation.
    Generic,
    /// Its value is shown, but its role cannot be stated.
    Unavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldCoverage {
    /// The field's JSON pointer within `scientific_model`.
    pub path: String,
    /// Its value as text (an expression as expression text).
    pub value: String,
    #[serde(flatten)]
    pub state: FieldState,
}

/// What the review accounts for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    /// What the counts are of; never a statement that the model is the intended one.
    pub notice: String,
    pub fields: usize,
    pub interpreted: usize,
    pub generic: usize,
    pub unavailable: usize,
    /// Every field, in document order.
    pub entries: Vec<FieldCoverage>,
    /// What the reference walk covered: an empty reader listing is `unused` only when complete.
    pub references: ReferenceCoverage,
}

pub const COVERAGE_NOTICE: &str = "Counts of the declared fields this review restates: \
     `interpreted` by a section, `generic` (shown as declared), `unavailable` (its role cannot be \
     stated). Coverage describes the review, never the model's scientific validity.";

/// The claims sections make, by pointer, with the section that makes each.
#[derive(Debug, Default, Clone)]
pub struct Claims {
    claims: BTreeMap<String, String>,
}

impl Claims {
    pub fn claim(&mut self, pointer: impl Into<String>, by: &str) {
        self.claims
            .entry(pointer.into())
            .or_insert_with(|| by.to_string());
    }

    pub fn extend(&mut self, pointers: impl IntoIterator<Item = String>, by: &str) {
        for pointer in pointers {
            self.claim(pointer, by);
        }
    }

    /// The section that claims `path` or an ancestor of it.
    fn of(&self, path: &str) -> Option<&String> {
        let mut at = path;
        loop {
            if let Some(by) = self.claims.get(at) {
                return Some(by);
            }
            match at.rfind('/') {
                Some(i) if i > 0 => at = &at[..i],
                _ => return None,
            }
        }
    }

    /// Every pointer claimed (for a test that each names a field that exists).
    pub fn pointers(&self) -> impl Iterator<Item = &String> {
        self.claims.keys()
    }
}

/// A JSON pointer's escape of one key.
fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// Every leaf of `model` (a scalar, an empty container, or an expression), by pointer.
fn leaves(
    value: &Value,
    pointer: &str,
    declarations: &Declarations,
    out: &mut Vec<(String, String)>,
) {
    if is_expression(value) {
        out.push((pointer.to_string(), print_value(value, declarations)));
        return;
    }
    match value {
        Value::Object(map) if !map.is_empty() => {
            for (key, child) in map {
                leaves(
                    child,
                    &format!("{pointer}/{}", escape(key)),
                    declarations,
                    out,
                );
            }
        }
        Value::Array(items) if !items.is_empty() => {
            for (i, item) in items.iter().enumerate() {
                leaves(item, &format!("{pointer}/{i}"), declarations, out);
            }
        }
        Value::String(s) => out.push((pointer.to_string(), s.clone())),
        other => out.push((pointer.to_string(), other.to_string())),
    }
}

/// The `$.scientific_model.a[0].b` path of the reference walk as a pointer within `model`. A map
/// key may itself hold a dot (a composed state `pd.R`), so each key is matched against the keys
/// the document has, the longest first; `None` where the path does not resolve.
pub(crate) fn pointer_of(model: &Value, path: &str) -> Option<String> {
    let mut rest = path
        .trim_start_matches('$')
        .strip_prefix(".scientific_model")
        .unwrap_or(path);
    let mut at = model;
    let mut out = String::new();
    while !rest.is_empty() {
        if let Some(tail) = rest.strip_prefix('[') {
            let close = tail.find(']')?;
            let index: usize = tail[..close].parse().ok()?;
            at = at.get(index)?;
            out.push_str(&format!("/{index}"));
            rest = &tail[close + 1..];
            continue;
        }
        let tail = rest.strip_prefix('.')?;
        let key = at
            .as_object()?
            .keys()
            .filter(|key| {
                tail.starts_with(key.as_str())
                    && matches!(
                        tail[key.len()..].chars().next(),
                        None | Some('.') | Some('[')
                    )
            })
            .max_by_key(|key| key.len())?
            .clone();
        at = &at[key.as_str()];
        out.push('/');
        out.push_str(&escape(&key));
        rest = &tail[key.len()..];
    }
    Some(out)
}

/// The ledger of `model` (a scientific model's JSON) under `claims`.
pub fn coverage(model: &Value, claims: &Claims, references: ReferenceCoverage) -> Coverage {
    let declarations = Declarations::of_value(model);
    let mut found = Vec::new();
    leaves(model, "", &declarations, &mut found);
    let unclassified: BTreeMap<String, ()> = references
        .unclassified_positions
        .iter()
        .filter_map(|path| pointer_of(model, path))
        .map(|pointer| (pointer, ()))
        .collect();
    let entries: Vec<FieldCoverage> = found
        .into_iter()
        .map(|(path, value)| {
            let state = if unclassified.contains_key(&path) {
                FieldState::Unavailable {
                    reason: "a string the reference walk does not classify: it may name a \
                             declaration, so its role is not stated"
                        .into(),
                }
            } else {
                match claims.of(&path) {
                    Some(by) => FieldState::Interpreted { by: by.clone() },
                    None => FieldState::Generic,
                }
            };
            FieldCoverage { path, value, state }
        })
        .collect();
    let count = |f: fn(&FieldState) -> bool| entries.iter().filter(|e| f(&e.state)).count();
    Coverage {
        notice: COVERAGE_NOTICE.into(),
        fields: entries.len(),
        interpreted: count(|s| matches!(s, FieldState::Interpreted { .. })),
        generic: count(|s| matches!(s, FieldState::Generic)),
        unavailable: count(|s| matches!(s, FieldState::Unavailable { .. })),
        entries,
        references,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_walk_path_reads_as_the_pointer_of_the_same_field() {
        let model = serde_json::json!({
            "endpoints": [{ "likelihood": { "states": [{}, { "emission": { "family": "normal" } }] } }],
            "components": [{ "initial_state": { "pd.R": { "op": "individual", "id": "R0" } } }]
        });
        assert_eq!(
            pointer_of(
                &model,
                "$.scientific_model.endpoints[0].likelihood.states[1].emission.family"
            )
            .as_deref(),
            Some("/endpoints/0/likelihood/states/1/emission/family")
        );
        // A key holding a dot is read whole.
        assert_eq!(
            pointer_of(
                &model,
                "$.scientific_model.components[0].initial_state.pd.R.id"
            )
            .as_deref(),
            Some("/components/0/initial_state/pd.R/id")
        );
        assert_eq!(pointer_of(&model, "$.scientific_model.nothing"), None);
    }

    #[test]
    fn a_claim_covers_its_descendants_and_nothing_beside_them() {
        let mut claims = Claims::default();
        claims.claim("/endpoints/0/likelihood/parameters/sigma", "endpoint law");
        assert_eq!(
            claims
                .of("/endpoints/0/likelihood/parameters/sigma/residual/id")
                .map(String::as_str),
            Some("endpoint law")
        );
        assert_eq!(claims.of("/endpoints/0/likelihood/parameters/sigmax"), None);
        assert_eq!(claims.of("/endpoints/0/likelihood/family"), None);
    }
}
