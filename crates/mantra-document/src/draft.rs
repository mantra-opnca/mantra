//! Drafts (`mantra.document-draft/v1alpha1`) and the typed operations that build them.
//!
//! A draft is a sidecar envelope: the catalog key, the partial instance, the author's choices
//! at unions, the operations applied in order, and where it was opened from. The instance never
//! carries any of that; exporting a draft writes the instance alone.
//!
//! Each operation is checked against the schema where it lands: its JSON type, constants,
//! enumerations, numeric formats and bounds. Values are never coerced: a string stays a string
//! however numeric it looks, and a number becomes an integer only where the slot is integral and
//! the number whole. Missing, `null`, `false`, zero and empty stay distinct. Nothing is defaulted
//! but a required constant of an object the operation creates (`schema_version`, a union's tag),
//! and each such fill is reported. A choice that would leave values its new alternative does not
//! admit is refused until the author accepts the discard, which names every pointer it drops.

use crate::diagnostic::{Diagnostic, Layer};
use crate::pointer;
use crate::schema::{
    format_range, json_type, Additional, ChildSchema, Facets, LocateError, SchemaGraph,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;

pub const DOCUMENT_DRAFT_SCHEMA: &str = "mantra.document-draft/v1alpha1";

/// A literal an operation writes. Its kind is the author's, never inferred from text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum Literal {
    String(String),
    /// A JSON number; written as an integer where the slot is integral and the number whole.
    Number(f64),
    /// An exact integer within the signed or unsigned 64-bit range.
    Integer(Number),
    Boolean(bool),
    Null,
    /// An empty object, with the required constants its schema fixes.
    Object,
    /// An empty array.
    Array,
}

impl Literal {
    fn kind(&self) -> &'static str {
        match self {
            Literal::String(_) => "string",
            Literal::Number(_) => "number",
            Literal::Integer(_) => "integer",
            Literal::Boolean(_) => "boolean",
            Literal::Null => "null",
            Literal::Object => "object",
            Literal::Array => "array",
        }
    }
}

/// One edit of a draft, at RFC 6901 pointers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    /// Write a value at a field or an existing element.
    Set { path: String, value: Literal },
    /// Remove an object's field.
    Unset { path: String },
    /// Choose an alternative of the union at `path`. `discarded` lists what the choice removed,
    /// each pointer accepted by the author.
    Choose {
        path: String,
        alternative: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        discarded: Vec<String>,
    },
    /// Insert an element into an array at an index, or at the end (`-`).
    Insert { path: String, value: Literal },
    /// Remove an array element or an object's field.
    Remove { path: String },
    /// Move a value from one pointer to another.
    Move { from: String, to: String },
    /// Place a JSON value whole: the expert's escape hatch, recorded as such.
    Import { path: String, json: Value },
}

impl Operation {
    pub fn word(&self) -> &'static str {
        match self {
            Operation::Set { .. } => "set",
            Operation::Unset { .. } => "unset",
            Operation::Choose { .. } => "choose",
            Operation::Insert { .. } => "insert",
            Operation::Remove { .. } => "remove",
            Operation::Move { .. } => "move",
            Operation::Import { .. } => "import",
        }
    }
}

/// Where a draft was opened from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub path: String,
    /// SHA-256 of the file's bytes when opened.
    pub sha256: String,
    /// The instance's digest when opened: an export of an unchanged instance writes the source's
    /// own bytes.
    pub instance_sha256: String,
}

/// `mantra.document-draft/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    pub schema_version: String,
    /// The catalog key of the contract being built.
    pub key: String,
    pub schema_id: String,
    /// The document so far.
    pub instance: Value,
    /// The author's choice at each union, by instance pointer.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub choices: BTreeMap<String, String>,
    /// Every operation applied, in order; replaying them on the starting instance gives this one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    /// The instance the operations started from (an opened document), absent for a new draft.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<Value>,
    /// Guided entry's place: the pointers already answered or skipped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visited: Vec<String>,
    /// Guided entry: the arrays being filled, innermost last.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cursor: Vec<String>,
    /// Guided entry: the pointers the author asked to fill or edit next (`:include`, `:edit`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<String>,
}

/// What an applied operation did beyond its own write.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Applied {
    /// Required constants written into objects the operation created, by pointer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub filled: Vec<String>,
    /// Containers the operation created on the way to its pointer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub created: Vec<String>,
    /// Values a choice removed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discarded: Vec<String>,
}

/// SHA-256 of a value's serialization (sorted keys, compact).
pub fn digest(value: &Value) -> String {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    format!("{:x}", Sha256::digest(&bytes))
}

impl Draft {
    /// A new draft: an object with the required constants the root fixes.
    pub fn new(key: &str, schema_id: &str, graph: &SchemaGraph) -> (Self, Applied) {
        let mut applied = Applied::default();
        let instance = match graph.facets("") {
            Ok(facets) if facets.is_object() => new_object(graph, &facets, "", &mut applied),
            Ok(facets) if facets.is_array() => Value::Array(Vec::new()),
            _ => Value::Object(Map::new()),
        };
        (
            Draft {
                schema_version: DOCUMENT_DRAFT_SCHEMA.into(),
                key: key.into(),
                schema_id: schema_id.into(),
                instance,
                choices: BTreeMap::new(),
                operations: Vec::new(),
                source: None,
                start: None,
                visited: Vec::new(),
                cursor: Vec::new(),
                pending: Vec::new(),
            },
            applied,
        )
    }

    /// A draft of an existing document.
    pub fn open(key: &str, schema_id: &str, instance: Value, path: &str, sha256: &str) -> Self {
        Draft {
            schema_version: DOCUMENT_DRAFT_SCHEMA.into(),
            key: key.into(),
            schema_id: schema_id.into(),
            source: Some(Source {
                path: path.into(),
                sha256: sha256.into(),
                instance_sha256: digest(&instance),
            }),
            start: Some(instance.clone()),
            instance,
            choices: BTreeMap::new(),
            operations: Vec::new(),
            visited: Vec::new(),
            cursor: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// The draft with its last operation taken back: the operations before it replayed on the
    /// instance the draft started from. `None` when there is no operation to take back.
    pub fn undo(&self, graph: &SchemaGraph) -> Result<Option<(Draft, Operation)>, Vec<Diagnostic>> {
        let Some((last, kept)) = self.operations.split_last() else {
            return Ok(None);
        };
        let mut replayed = match &self.start {
            Some(start) => {
                let mut opened = self.clone();
                opened.instance = start.clone();
                opened.choices = BTreeMap::new();
                opened.operations = Vec::new();
                opened
            }
            None => {
                let (fresh, _) = Draft::new(&self.key, &self.schema_id, graph);
                Draft {
                    source: self.source.clone(),
                    visited: self.visited.clone(),
                    cursor: self.cursor.clone(),
                    pending: self.pending.clone(),
                    ..fresh
                }
            }
        };
        for operation in kept {
            replayed.apply(graph, operation.clone())?;
        }
        Ok(Some((replayed, last.clone())))
    }

    /// Chooses an alternative. Where the choice would drop values, it is refused unless
    /// `discard`, the author's acceptance of exactly what the refusal names.
    pub fn choose(
        &mut self,
        graph: &SchemaGraph,
        path: &str,
        alternative: &str,
        discard: bool,
    ) -> Result<Applied, Vec<Diagnostic>> {
        let operation = |discarded| Operation::Choose {
            path: path.into(),
            alternative: alternative.into(),
            discarded,
        };
        match self.clone().apply(graph, operation(Vec::new())) {
            Err(refused) if discard && refused[0].code == "choice_discards" => {
                self.apply(graph, operation(refused[0].pointers.clone()))
            }
            Err(refused) => Err(refused),
            Ok(_) => self.apply(graph, operation(Vec::new())),
        }
    }

    /// Whether the instance is the one the draft was opened with.
    pub fn unchanged(&self) -> bool {
        self.source
            .as_ref()
            .is_some_and(|s| s.instance_sha256 == digest(&self.instance))
    }

    /// Applies one operation, or changes nothing and says why.
    pub fn apply(
        &mut self,
        graph: &SchemaGraph,
        operation: Operation,
    ) -> Result<Applied, Vec<Diagnostic>> {
        let mut instance = self.instance.clone();
        let mut choices = self.choices.clone();
        let mut applied = Applied::default();
        let recorded = apply_to(graph, &mut instance, &mut choices, operation, &mut applied)
            .map_err(|d| vec![d])?;
        self.instance = instance;
        self.choices = choices;
        self.operations.push(recorded);
        Ok(applied)
    }
}

fn op_error(code: &str, at: &str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, Layer::Operation, at, message)
}

fn locate_error(error: LocateError) -> Diagnostic {
    error.diagnostic(Layer::Operation)
}

/// Applies `operation` to `instance`; returns the operation as recorded.
fn apply_to(
    graph: &SchemaGraph,
    instance: &mut Value,
    choices: &mut BTreeMap<String, String>,
    operation: Operation,
    applied: &mut Applied,
) -> Result<Operation, Diagnostic> {
    match operation {
        Operation::Set { path, value } => {
            let tokens = parse(&path)?;
            let Some((last, parents)) = tokens.split_last() else {
                return Err(op_error(
                    "root_not_settable",
                    "",
                    "the document itself is not set; set its fields",
                ));
            };
            ensure_containers(graph, instance, choices, parents, false, applied)?;
            let target = target_schema(graph, instance, choices, parents, last)?;
            let written = literal_for(graph, &target, &path, &value, choices, applied)?;
            let parent = at_mut(instance, &pointer::join(parents)).expect("ensured above");
            match parent {
                Value::Object(map) => {
                    if let Some(existing) = map.get(last.as_str()) {
                        refuse_overwrite(existing, &path)?;
                    }
                    map.insert(last.clone(), written);
                }
                Value::Array(items) => {
                    let index = pointer::array_index(last, items.len(), false).map_err(|e| {
                        op_error(
                            e.code,
                            &path,
                            format!("{}; add an element with `insert`", e.message),
                        )
                    })?;
                    refuse_overwrite(&items[index], &path)?;
                    items[index] = written;
                }
                other => {
                    return Err(op_error(
                        "not_a_container",
                        &pointer::join(parents),
                        format!("a {} has no fields", json_type(other)),
                    ))
                }
            }
            Ok(Operation::Set { path, value })
        }
        Operation::Unset { path } => {
            let tokens = parse(&path)?;
            let Some((last, parents)) = tokens.split_last() else {
                return Err(op_error(
                    "root_not_settable",
                    "",
                    "the document itself is not unset",
                ));
            };
            match at_mut(instance, &pointer::join(parents)) {
                Some(Value::Object(map)) => {
                    if map.remove(last.as_str()).is_none() {
                        return Err(op_error("absent", &path, "there is no value here to unset"));
                    }
                }
                Some(Value::Array(_)) => {
                    return Err(op_error(
                        "array_element",
                        &path,
                        "an array element is removed with `remove`",
                    ))
                }
                _ => return Err(op_error("absent", &path, "there is no value here to unset")),
            }
            drop_choices_below(choices, &path);
            Ok(Operation::Unset { path })
        }
        Operation::Remove { path } => {
            let tokens = parse(&path)?;
            let Some((last, parents)) = tokens.split_last() else {
                return Err(op_error(
                    "root_not_settable",
                    "",
                    "the document itself is not removed",
                ));
            };
            match at_mut(instance, &pointer::join(parents)) {
                Some(Value::Object(map)) => {
                    if map.remove(last.as_str()).is_none() {
                        return Err(op_error(
                            "absent",
                            &path,
                            "there is no value here to remove",
                        ));
                    }
                    drop_choices_below(choices, &path);
                }
                Some(Value::Array(items)) => {
                    let index = pointer::array_index(last, items.len(), false)
                        .map_err(|e| op_error(e.code, &path, e.message))?;
                    items.remove(index);
                    shift_choices(choices, &pointer::join(parents), index, -1);
                }
                _ => {
                    return Err(op_error(
                        "absent",
                        &path,
                        "there is no value here to remove",
                    ))
                }
            }
            Ok(Operation::Remove { path })
        }
        Operation::Insert { path, value } => {
            let tokens = parse(&path)?;
            let Some((last, parents)) = tokens.split_last() else {
                return Err(op_error(
                    "not_an_element",
                    "",
                    "insert addresses an array element",
                ));
            };
            ensure_containers(graph, instance, choices, parents, true, applied)?;
            let parent_pointer = pointer::join(parents);
            let length = match at(instance, &parent_pointer) {
                Some(Value::Array(items)) => items.len(),
                Some(other) => {
                    return Err(op_error(
                        "not_an_array",
                        &parent_pointer,
                        format!("insert adds array elements; this is a {}", json_type(other)),
                    ))
                }
                None => unreachable!("ensured above"),
            };
            let index = pointer::array_index(last, length, true)
                .map_err(|e| op_error(e.code, &path, e.message))?;
            let index = index.min(length);
            let located = graph
                .locate(instance, &parent_pointer, choices)
                .map_err(locate_error)?;
            if let Some(facets) = &located.facets {
                if facets.max_items.is_some_and(|max| length as u64 >= max) {
                    return Err(op_error(
                        "max_items",
                        &parent_pointer,
                        format!(
                            "the array holds at most {} elements",
                            facets.max_items.unwrap()
                        ),
                    ));
                }
            }
            let element = pointer::child(&parent_pointer, &index.to_string());
            let target = match &located.facets {
                None => None,
                Some(facets) => match graph.item_schema(facets, index) {
                    Some(ChildSchema::Declared(p)) => Some(p),
                    Some(ChildSchema::Any) => None,
                    None => {
                        return Err(op_error(
                            "not_allowed",
                            &element,
                            "the array allows no element here",
                        ))
                    }
                },
            };
            shift_choices(choices, &parent_pointer, index, 1);
            let written = literal_for(graph, &target, &element, &value, choices, applied)?;
            if let Some(Value::Array(items)) = at_mut(instance, &parent_pointer) {
                items.insert(index, written);
            }
            Ok(Operation::Insert { path, value })
        }
        Operation::Move { from, to } => {
            let moved = at(instance, &from)
                .cloned()
                .ok_or_else(|| op_error("absent", &from, "there is no value here to move"))?;
            let mut trial = instance.clone();
            let mut trial_choices = choices.clone();
            let mut scratch = Applied::default();
            apply_to(
                graph,
                &mut trial,
                &mut trial_choices,
                Operation::Remove { path: from.clone() },
                &mut scratch,
            )?;
            apply_to(
                graph,
                &mut trial,
                &mut trial_choices,
                Operation::Import {
                    path: to.clone(),
                    json: moved,
                },
                &mut scratch,
            )?;
            *instance = trial;
            *choices = trial_choices;
            Ok(Operation::Move { from, to })
        }
        Operation::Import { path, json } => {
            let tokens = parse(&path)?;
            let Some((last, parents)) = tokens.split_last() else {
                if !graph.compatible("", &json) {
                    return Err(op_error(
                        "incompatible",
                        "",
                        "the value cannot become this contract's document",
                    ));
                }
                *instance = json.clone();
                choices.clear();
                return Ok(Operation::Import { path, json });
            };
            ensure_containers(graph, instance, choices, parents, true, applied)?;
            let target = target_schema(graph, instance, choices, parents, last)?;
            if let Some(schema_pointer) = &target {
                if !graph.compatible(schema_pointer, &json) {
                    let detail = graph
                        .errors_at(schema_pointer, &json)
                        .ok()
                        .and_then(|e| e.into_iter().next())
                        .map(|e| {
                            format!(
                                ": {} at {}",
                                e.message,
                                if e.instance_pointer.is_empty() {
                                    "(value)".into()
                                } else {
                                    e.instance_pointer
                                }
                            )
                        })
                        .unwrap_or_default();
                    return Err(op_error(
                        "incompatible",
                        &path,
                        format!("the value cannot become what the schema allows here{detail}"),
                    ));
                }
            }
            let parent = at_mut(instance, &pointer::join(parents)).expect("ensured");
            match parent {
                Value::Object(map) => {
                    if let Some(existing) = map.get(last.as_str()) {
                        refuse_overwrite(existing, &path)?;
                    }
                    map.insert(last.clone(), json.clone());
                }
                Value::Array(items) => {
                    let index = pointer::array_index(last, items.len(), true)
                        .map_err(|e| op_error(e.code, &path, e.message))?
                        .min(items.len());
                    items.insert(index, json.clone());
                }
                other => {
                    return Err(op_error(
                        "not_a_container",
                        &pointer::join(parents),
                        format!("a {} has no fields", json_type(other)),
                    ))
                }
            }
            Ok(Operation::Import { path, json })
        }
        Operation::Choose {
            path,
            alternative,
            discarded: accepted,
        } => {
            let mut tokens = parse(&path)?;
            let mut path = path;
            // A choice at an array's end (`-`, or the index one past the last) appends an element
            // of the chosen alternative, the array created if the schema declares it.
            let mut appending = false;
            if let Some((last, parents)) = tokens.split_last() {
                if last == "-" || last.parse::<usize>().is_ok() {
                    ensure_containers(graph, instance, choices, parents, true, applied)?;
                    if let Some(Value::Array(items)) = at(instance, &pointer::join(parents)) {
                        let len = items.len();
                        if last == "-" || last.parse::<usize>() == Ok(len) {
                            appending = true;
                            let parents = parents.to_vec();
                            tokens = parents.clone();
                            tokens.push(len.to_string());
                            path = pointer::join(&tokens);
                        }
                    }
                }
            }
            let (target, here) = match tokens.split_last() {
                None => (Some(String::new()), None),
                Some((last, parents)) => {
                    ensure_containers(graph, instance, choices, parents, false, applied)?;
                    (
                        target_schema(graph, instance, choices, parents, last)?,
                        Some((last.clone(), pointer::join(parents))),
                    )
                }
            };
            let Some(schema_pointer) = target else {
                return Err(op_error(
                    "no_choice",
                    &path,
                    "the schema declares nothing here to choose",
                ));
            };
            let facets = graph.facets(&schema_pointer).map_err(locate_error)?;
            let Some((_, union)) = &facets.union else {
                return Err(op_error(
                    "no_choice",
                    &path,
                    format!("this field is a {}, not a choice", facets.type_name()),
                ));
            };
            let leaves = graph.leaf_alternatives(union);
            let Some(chosen) = leaves.iter().find(|a| a.label == alternative) else {
                return Err(op_error(
                    "unknown_alternative",
                    &path,
                    format!(
                        "{alternative:?} is not an alternative here; they are: {}",
                        leaves
                            .iter()
                            .map(|a| a.label.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
            };
            let chosen_facets = graph.facets(&chosen.pointer).map_err(locate_error)?;
            let current = at(instance, &path).cloned();
            let mut dropped = Vec::new();
            let mut retagged = Vec::new();
            let replacement = match &current {
                Some(value) if graph.compatible(&chosen.pointer, value) => None,
                Some(value) => {
                    (dropped, retagged) = incompatible_parts(graph, &chosen_facets, value, &path);
                    Some(())
                }
                None => None,
            };
            if replacement.is_some() {
                let mut wanted = dropped.clone();
                wanted.sort();
                let mut given = accepted.clone();
                given.sort();
                if given != wanted {
                    return Err(op_error(
                        "choice_discards",
                        &path,
                        format!(
                            "choosing {alternative} drops values it does not admit: {}",
                            dropped.join(", ")
                        ),
                    )
                    .with_repair(format!(
                        "mantra document choose DRAFT '{path}' {alternative} --discard"
                    ))
                    .with_pointers(dropped));
                }
            }
            let mut fresh = Applied::default();
            let value = match current {
                Some(value) if replacement.is_none() => with_constants(
                    graph,
                    &chosen.pointer,
                    &chosen_facets,
                    value,
                    &path,
                    &mut fresh,
                ),
                Some(value) => {
                    // A rewritten tag is removed here and written again as this alternative's.
                    let removed: Vec<String> = dropped.iter().chain(&retagged).cloned().collect();
                    let kept = without(value, &path, &removed);
                    match kept {
                        Some(kept) if graph.compatible(&chosen.pointer, &kept) => with_constants(
                            graph,
                            &chosen.pointer,
                            &chosen_facets,
                            kept,
                            &path,
                            &mut fresh,
                        ),
                        _ => initial_value(graph, &chosen_facets, &path, &mut fresh),
                    }
                }
                None => initial_value(graph, &chosen_facets, &path, &mut fresh),
            };
            applied.filled.extend(fresh.filled);
            applied.discarded.extend(dropped.iter().cloned());
            match here {
                None => *instance = value.unwrap_or(Value::Object(Map::new())),
                Some((last, parent_pointer)) => {
                    let in_array = matches!(at(instance, &parent_pointer), Some(Value::Array(_)));
                    let value = match value {
                        // An alternative with no structure of its own (an untyped one) starts
                        // as an empty object, which it admits.
                        None if appending && chosen_facets.admits("object") => {
                            Some(Value::Object(Map::new()))
                        }
                        // A value alternative (a string, a number) has no empty form: an element
                        // is written with its value, never as a placeholder of another kind.
                        None if appending || (in_array && replacement.is_some()) => {
                            return Err(op_error(
                                "choice_needs_value",
                                &path,
                                format!(
                                    "{alternative} is a {}, written with its value",
                                    chosen_facets.type_name()
                                ),
                            )
                            .with_repair(format!(
                                "mantra document {} DRAFT '{path}' --{} VALUE",
                                if appending { "insert" } else { "set" },
                                chosen_facets
                                    .types
                                    .as_ref()
                                    .and_then(|t| t.iter().next().cloned())
                                    .unwrap_or_else(|| "string".into())
                            )));
                        }
                        // The value the choice drops goes; the field waits for its new value.
                        None if replacement.is_some() => {
                            if let Some(Value::Object(map)) = at_mut(instance, &parent_pointer) {
                                map.remove(&last);
                            }
                            None
                        }
                        value => value,
                    };
                    if let Some(value) = value {
                        match at_mut(instance, &parent_pointer) {
                            Some(Value::Object(map)) => {
                                map.insert(last, value);
                            }
                            Some(Value::Array(items)) if appending => items.push(value),
                            Some(Value::Array(items)) => {
                                let index = pointer::array_index(&last, items.len(), false)
                                    .map_err(|e| {
                                        op_error(
                                            e.code,
                                            &path,
                                            format!(
                                                "{}; add the element with `insert` first",
                                                e.message
                                            ),
                                        )
                                    })?;
                                items[index] = value;
                            }
                            _ => {}
                        }
                    }
                }
            }
            drop_choices_below(choices, &path);
            choices.insert(path.clone(), alternative.clone());
            Ok(Operation::Choose {
                path,
                alternative,
                discarded: dropped,
            })
        }
    }
}

fn at<'v>(value: &'v Value, text: &str) -> Option<&'v Value> {
    pointer::get(value, &pointer::parse(text).ok()?)
}

fn at_mut<'v>(value: &'v mut Value, text: &str) -> Option<&'v mut Value> {
    pointer::get_mut(value, &pointer::parse(text).ok()?)
}

fn parse(path: &str) -> Result<Vec<String>, Diagnostic> {
    pointer::parse(path).map_err(|e| op_error(e.code, path, e.message))
}

/// A set never replaces a non-empty object or array: that loses what it holds.
fn refuse_overwrite(existing: &Value, path: &str) -> Result<(), Diagnostic> {
    let holds = match existing {
        Value::Object(map) => !map.is_empty(),
        Value::Array(items) => !items.is_empty(),
        _ => false,
    };
    if holds {
        Err(op_error(
            "would_overwrite",
            path,
            format!(
                "this {} holds values; unset or remove it first",
                json_type(existing)
            ),
        )
        .with_repair(format!("mantra document unset DRAFT '{path}'")))
    } else {
        Ok(())
    }
}

/// Creates the objects (and, where `array_last`, a final array) missing on the way to `tokens`,
/// each only where its schema is unambiguous.
fn ensure_containers(
    graph: &SchemaGraph,
    instance: &mut Value,
    choices: &BTreeMap<String, String>,
    tokens: &[String],
    array_last: bool,
    applied: &mut Applied,
) -> Result<(), Diagnostic> {
    for depth in 0..tokens.len() {
        let here = pointer::join(&tokens[..=depth]);
        if at(instance, &here).is_some() {
            continue;
        }
        let parent = pointer::join(&tokens[..depth]);
        let token = &tokens[depth];
        let located = graph
            .locate(instance, &here, choices)
            .map_err(locate_error)?;
        let value = match &located.facets {
            None => Value::Object(Map::new()),
            Some(facets) if facets.is_object() && !facets.is_array() => {
                new_object(graph, facets, &here, applied)
            }
            Some(facets) if facets.is_array() && array_last && depth + 1 == tokens.len() => {
                Value::Array(Vec::new())
            }
            Some(facets) if facets.is_array() => {
                return Err(op_error(
                    "absent",
                    &here,
                    "this array is absent; add its elements with `insert` first",
                ))
            }
            Some(facets) => {
                return Err(op_error(
                    "not_a_container",
                    &here,
                    format!(
                        "this field is a {}, which has no fields",
                        facets.type_name()
                    ),
                ))
            }
        };
        match at_mut(instance, &parent) {
            Some(Value::Object(map)) => {
                map.insert(token.clone(), value);
            }
            Some(Value::Array(items)) => {
                return Err(op_error(
                    "absent",
                    &here,
                    format!(
                        "the array has {} elements; add one with `insert` first",
                        items.len()
                    ),
                ))
            }
            _ => return Err(op_error("absent", &parent, "there is no container here")),
        }
        applied.created.push(here);
    }
    Ok(())
}

/// The schema node of child `last` of the container at `parents`, or `None` where anything is
/// allowed and nothing declared.
fn target_schema(
    graph: &SchemaGraph,
    instance: &Value,
    choices: &BTreeMap<String, String>,
    parents: &[String],
    last: &str,
) -> Result<Option<String>, Diagnostic> {
    let parent_pointer = pointer::join(parents);
    let located = graph
        .locate(instance, &parent_pointer, choices)
        .map_err(locate_error)?;
    let Some(facets) = located.facets else {
        return Ok(None);
    };
    let child = match at(instance, &parent_pointer) {
        Some(Value::Array(items)) => {
            let index = pointer::array_index(last, items.len(), true)
                .map_err(|e| op_error(e.code, &pointer::child(&parent_pointer, last), e.message))?;
            graph.item_schema(&facets, index)
        }
        _ => graph.child_schema(&facets, last),
    };
    match child {
        Some(ChildSchema::Declared(p)) => Ok(Some(p)),
        Some(ChildSchema::Any) => Ok(None),
        None => Err(op_error(
            "not_allowed",
            &pointer::child(&parent_pointer, last),
            format!(
                "{last:?} is not a field here; the fields are: {}",
                facets
                    .properties
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
    }
}

/// The alternatives a value written at `instance_pointer` may take: the node itself, or each
/// leaf of its union (only the chosen one where a choice is recorded).
fn slots(
    graph: &SchemaGraph,
    schema_pointer: &str,
    instance_pointer: &str,
    choices: &BTreeMap<String, String>,
) -> Result<Vec<(String, Facets)>, Diagnostic> {
    let facets = graph.facets(schema_pointer).map_err(locate_error)?;
    match &facets.union {
        None => Ok(vec![(schema_pointer.to_string(), facets)]),
        Some((_, union)) => {
            let leaves = graph.leaf_alternatives(union);
            let chosen: Vec<_> = match choices.get(instance_pointer) {
                Some(label) => leaves.into_iter().filter(|a| &a.label == label).collect(),
                None => leaves,
            };
            let mut out = Vec::new();
            for alternative in chosen {
                let mut leaf = graph.facets(&alternative.pointer).map_err(locate_error)?;
                if leaf.types.is_none() {
                    leaf.types = facets.types.clone();
                }
                out.push((alternative.pointer, leaf));
            }
            Ok(out)
        }
    }
}

/// The JSON value `literal` writes at a node, checked against it.
fn literal_for(
    graph: &SchemaGraph,
    target: &Option<String>,
    at: &str,
    literal: &Literal,
    choices: &BTreeMap<String, String>,
    applied: &mut Applied,
) -> Result<Value, Diagnostic> {
    let Some(schema_pointer) = target else {
        // The schema declares nothing here: the literal as it is, which JSON must be able to say
        // (a NaN is refused, never written as null).
        if let Literal::Number(x) = literal {
            if !x.is_finite() {
                return Err(op_error("wrong_value", at, "a JSON number is finite"));
            }
        }
        return Ok(natural(literal));
    };
    let mut fitting: Vec<Value> = Vec::new();
    let mut objects = 0;
    let mut reasons: Vec<String> = Vec::new();
    let mut expected: Vec<String> = Vec::new();
    for (pointer_of, facets) in slots(graph, schema_pointer, at, choices)? {
        expected.push(facets.type_name());
        let mut scratch = Applied::default();
        match convert(graph, &pointer_of, &facets, literal, at, &mut scratch) {
            Ok(value) => {
                if matches!(value, Value::Object(_)) {
                    objects += 1;
                }
                if !fitting.contains(&value) {
                    fitting.push(value);
                }
            }
            Err(reason) => reasons.push(reason),
        }
    }
    match fitting.len() {
        0 => {
            expected.sort();
            expected.dedup();
            let kind = literal.kind();
            let same_kind = expected
                .iter()
                .any(|e| e.split(" or ").any(|t| t.starts_with(kind)));
            // "expected ..." already names the kinds the field takes.
            reasons.retain(|r| !r.starts_with("this field takes"));
            let reasons = if reasons.is_empty() {
                String::new()
            } else {
                format!(": {}", reasons.join("; "))
            };
            let mut diagnostic = op_error(
                "wrong_value",
                at,
                if same_kind {
                    format!("this {kind} is not allowed here{reasons}")
                } else {
                    format!(
                        "a {kind} cannot go here (expected {}){reasons}",
                        expected.join(" or ")
                    )
                },
            );
            if let Some(Literal::String(text)) = Some(literal) {
                if text.parse::<f64>().is_ok()
                    && expected
                        .iter()
                        .any(|e| e.contains("number") || e.contains("integer"))
                {
                    diagnostic = diagnostic.with_repair(format!(
                        "give it as a number: mantra document set DRAFT '{at}' --number {text}"
                    ));
                }
            }
            Err(diagnostic)
        }
        1 => {
            let value = fitting.remove(0);
            if let Value::Object(_) = &value {
                // Recompute to record the constants this object carries.
                for (pointer_of, facets) in slots(graph, schema_pointer, at, choices)? {
                    if let Ok(v) = convert(graph, &pointer_of, &facets, literal, at, applied) {
                        if v == value {
                            break;
                        }
                    }
                }
            }
            Ok(value)
        }
        _ if objects > 1 => {
            let candidates: Vec<String> = slots(graph, schema_pointer, at, choices)?
                .iter()
                .filter(|(_, f)| f.is_object())
                .map(|(p, _)| p.clone())
                .collect();
            Err(op_error(
                "choice_unresolved",
                at,
                format!(
                    "{} kinds of object can go here; choose one first",
                    candidates.len()
                ),
            )
            .with_repair(format!("mantra document choose DRAFT '{at}' ALTERNATIVE")))
        }
        _ => Ok(fitting.remove(0)),
    }
}

/// The literal as JSON where the schema says nothing.
fn natural(literal: &Literal) -> Value {
    match literal {
        Literal::String(s) => Value::String(s.clone()),
        Literal::Number(x) => Number::from_f64(*x)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Literal::Integer(n) => Value::Number(n.clone()),
        Literal::Boolean(b) => Value::Bool(*b),
        Literal::Null => Value::Null,
        Literal::Object => Value::Object(Map::new()),
        Literal::Array => Value::Array(Vec::new()),
    }
}

/// The literal at one node, or why not.
fn convert(
    graph: &SchemaGraph,
    schema_pointer: &str,
    facets: &Facets,
    literal: &Literal,
    at: &str,
    applied: &mut Applied,
) -> Result<Value, String> {
    let value = match literal {
        Literal::String(s) => {
            if !facets.admits("string") {
                return Err(format!("this field takes {}", facets.type_name()));
            }
            Value::String(s.clone())
        }
        Literal::Number(x) => {
            if !x.is_finite() {
                return Err("a JSON number is finite".into());
            }
            if facets.admits("number") && !integral_only(facets) {
                Value::Number(Number::from_f64(*x).ok_or("not representable")?)
            } else if facets.admits("integer") || facets.admits("number") {
                if x.fract() != 0.0 {
                    return Err(format!("{x} is not a whole number"));
                }
                if x.abs() > 9_007_199_254_740_992.0 {
                    return Err(format!(
                        "{x} is beyond the integers a double holds exactly; give it with --integer"
                    ));
                }
                if *x < 0.0 {
                    Value::Number(Number::from(*x as i64))
                } else {
                    Value::Number(Number::from(*x as u64))
                }
            } else {
                return Err(format!("this field takes {}", facets.type_name()));
            }
        }
        Literal::Integer(n) => {
            if !(facets.admits("integer") || facets.admits("number")) || n.is_f64() {
                return Err(format!("this field takes {}", facets.type_name()));
            }
            if number_only(facets) {
                // A field that holds a double reads a whole number as one (`720.0`), as its
                // owner writes it; past 2^53 the integer has no exact double.
                let exact = n
                    .as_i64()
                    .map(|i| i.unsigned_abs() <= 1 << 53)
                    .or_else(|| n.as_u64().map(|u| u <= 1 << 53))
                    .unwrap_or(false);
                if !exact {
                    return Err(format!("{n} has no exact double, and this field holds one"));
                }
                let x = n.as_f64().ok_or("not representable")?;
                Value::Number(Number::from_f64(x).ok_or("not representable")?)
            } else {
                Value::Number(n.clone())
            }
        }
        Literal::Boolean(b) => {
            if !facets.admits("boolean") {
                return Err(format!("this field takes {}", facets.type_name()));
            }
            Value::Bool(*b)
        }
        Literal::Null => {
            if !facets.admits("null") {
                return Err("this field is not nullable; unset it to leave it out".into());
            }
            Value::Null
        }
        Literal::Object => {
            if !facets.admits("object") || facets.types.is_none() && !facets.is_object() {
                return Err(format!("this field takes {}", facets.type_name()));
            }
            return Ok(new_object(graph, facets, at, applied));
        }
        Literal::Array => {
            if !facets.admits("array") {
                return Err(format!("this field takes {}", facets.type_name()));
            }
            Value::Array(Vec::new())
        }
    };
    if let Some(constant) = &facets.constant {
        if constant != &value {
            return Err(format!("the value here is fixed: {constant}"));
        }
    }
    if let Some(values) = &facets.enumeration {
        if !values.contains(&value) {
            return Err(format!(
                "one of: {}",
                values
                    .iter()
                    .map(crate::schema::scalar_text)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    if let (Value::Number(number), Some(format)) = (&value, &facets.format) {
        if let Some((low, high)) = format_range(format) {
            let x = number.as_f64().unwrap_or_default();
            let (lo, hi) = (
                low.as_f64().unwrap_or(f64::MIN),
                high.as_f64().unwrap_or(f64::MAX),
            );
            if x < lo
                || x > hi
                || (format != "double" && format != "float" && !number.is_i64() && !number.is_u64())
            {
                return Err(format!("format {format} holds {low} to {high}"));
            }
        }
    }
    if !graph.valid_at(schema_pointer, &value) && !matches!(value, Value::Array(_)) {
        let message = graph
            .errors_at(schema_pointer, &value)
            .ok()
            .and_then(|e| e.into_iter().next())
            .map(|e| e.message)
            .unwrap_or_else(|| "not valid here".into());
        return Err(message);
    }
    Ok(value)
}

/// Whether a node takes integers only.
/// A field whose only numeric type is `number`: it holds a double.
fn number_only(facets: &Facets) -> bool {
    facets
        .types
        .as_ref()
        .is_some_and(|t| t.contains("number") && !t.contains("integer"))
}

fn integral_only(facets: &Facets) -> bool {
    facets
        .types
        .as_ref()
        .is_some_and(|t| t.contains("integer") && !t.contains("number"))
}

/// An empty object for a node, with every required property its schema fixes by `const`.
fn new_object(graph: &SchemaGraph, facets: &Facets, at: &str, applied: &mut Applied) -> Value {
    let mut map = Map::new();
    for property in facets.properties.iter().filter(|p| p.required) {
        if let Some(constant) = graph
            .facets(&property.pointer)
            .ok()
            .and_then(|f| f.constant)
        {
            map.insert(property.name.clone(), constant);
            applied.filled.push(pointer::child(at, &property.name));
        }
    }
    Value::Object(map)
}

/// A value of a chosen alternative written where nothing was.
fn initial_value(
    graph: &SchemaGraph,
    facets: &Facets,
    at: &str,
    applied: &mut Applied,
) -> Option<Value> {
    if facets.is_object() {
        Some(new_object(graph, facets, at, applied))
    } else if facets
        .types
        .as_ref()
        .is_some_and(|t| t.len() == 1 && t.contains("null"))
    {
        Some(Value::Null)
    } else if let Some(constant) = &facets.constant {
        Some(constant.clone())
    } else if facets.is_array() {
        Some(Value::Array(Vec::new()))
    } else {
        None
    }
}

/// `value` with the required constants of the chosen object alternative added.
fn with_constants(
    graph: &SchemaGraph,
    _schema_pointer: &str,
    facets: &Facets,
    value: Value,
    at: &str,
    applied: &mut Applied,
) -> Option<Value> {
    match value {
        Value::Object(mut map) => {
            for property in facets.properties.iter().filter(|p| p.required) {
                if map.contains_key(&property.name) {
                    continue;
                }
                if let Some(constant) = graph
                    .facets(&property.pointer)
                    .ok()
                    .and_then(|f| f.constant)
                {
                    map.insert(property.name.clone(), constant);
                    applied.filled.push(pointer::child(at, &property.name));
                }
            }
            Some(Value::Object(map))
        }
        other => Some(other),
    }
}

/// The pointers of `value` an alternative does not admit: the whole value where its type or
/// constant differs, else each field it forbids or whose value it cannot take.
/// What choosing the alternative at `schema_pointer` does to the value there: the parts it drops
/// (values it does not admit), and the fixed fields it rewrites (another alternative's tag, replaced
/// by this one's; never a loss). With nothing dropped and nothing rewritten, the value as a whole
/// does not fit and is dropped.
fn incompatible_parts(
    graph: &SchemaGraph,
    facets: &Facets,
    value: &Value,
    at: &str,
) -> (Vec<String>, Vec<String>) {
    let Value::Object(map) = value else {
        return (vec![at.to_string()], Vec::new());
    };
    if !facets.admits("object") {
        return (vec![at.to_string()], Vec::new());
    }
    let mut dropped = Vec::new();
    let mut retagged = Vec::new();
    for (key, child) in map {
        let here = pointer::child(at, key);
        match graph.child_schema(facets, key) {
            None => dropped.push(here),
            Some(ChildSchema::Any) => {}
            Some(ChildSchema::Declared(p)) => {
                let fixed = graph.facets(&p).ok().and_then(|f| f.constant);
                match fixed {
                    Some(constant) if &constant != child => retagged.push(here),
                    _ if !graph.compatible(&p, child) => dropped.push(here),
                    _ => {}
                }
            }
        }
    }
    if dropped.is_empty() && retagged.is_empty() {
        dropped.push(at.to_string());
    }
    (dropped, retagged)
}

/// `value` (at `at`) with the fields `dropped` names removed; `None` where the whole goes.
fn without(value: Value, at: &str, dropped: &[String]) -> Option<Value> {
    if dropped.iter().any(|d| d == at) {
        return None;
    }
    match value {
        Value::Object(mut map) => {
            for d in dropped {
                if let Ok(tokens) = pointer::parse(d) {
                    if let Some(last) = tokens.last() {
                        map.remove(last);
                    }
                }
            }
            Some(Value::Object(map))
        }
        other => Some(other),
    }
}

fn drop_choices_below(choices: &mut BTreeMap<String, String>, path: &str) {
    let prefix = format!("{path}/");
    choices.retain(|pointer, _| !pointer.starts_with(&prefix));
}

/// Moves the choices recorded under array elements at or after `index` by `delta`.
fn shift_choices(choices: &mut BTreeMap<String, String>, array: &str, index: usize, delta: i64) {
    let prefix = format!("{array}/");
    let mut moved = BTreeMap::new();
    let mut kept = BTreeMap::new();
    for (pointer_text, label) in std::mem::take(choices) {
        let Some(rest) = pointer_text.strip_prefix(&prefix) else {
            kept.insert(pointer_text, label);
            continue;
        };
        let (head, tail) = rest
            .split_once('/')
            .map(|(h, t)| (h, format!("/{t}")))
            .unwrap_or((rest, String::new()));
        match head.parse::<usize>() {
            Ok(i) if i >= index => {
                if delta < 0 && i == index {
                    continue;
                }
                let j = (i as i64 + delta) as usize;
                moved.insert(format!("{prefix}{j}{tail}"), label);
            }
            _ => {
                kept.insert(pointer_text, label);
            }
        }
    }
    kept.extend(moved);
    *choices = kept;
}

/// The fields a node's object alternative declares, for prompting: unused here but kept beside
/// the operations that read the same facets.
pub fn declared_fields(facets: &Facets) -> Vec<String> {
    let mut names: Vec<String> = facets.properties.iter().map(|p| p.name.clone()).collect();
    if matches!(facets.additional, Some(Additional::Schema(_))) {
        names.push("*".into());
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn graph() -> SchemaGraph {
        SchemaGraph::new(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "required": ["schema_version", "name", "binning"],
            "properties": {
                "schema_version": {"const": "test/v1", "type": "string"},
                "name": {"type": "string"},
                "count": {"type": "integer", "format": "uint8", "minimum": 0},
                "scale": {"type": "number", "format": "double"},
                "flag": {"type": ["boolean", "null"]},
                "kind": {"enum": ["a", "b"], "type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                "binning": {"oneOf": [
                    {"type": "object", "additionalProperties": false, "required": ["kind", "edges"],
                     "properties": {"kind": {"const": "edges", "type": "string"},
                                    "edges": {"type": "array", "items": {"type": "number"}}}},
                    {"type": "object", "additionalProperties": false, "required": ["kind", "bins"],
                     "properties": {"kind": {"const": "equal_count", "type": "string"},
                                    "bins": {"type": "integer", "minimum": 1}}}
                ]},
                "a~b/c": {"type": "string"},
                "offset": {"type": "integer"},
                "window": {"type": "object", "additionalProperties": false,
                           "properties": {"low": {"type": "number"}, "high": {"type": "number"}}},
                "extra": {"type": "object"},
                "anything": {"type": "array"},
                "pair": {"type": "array", "prefixItems": [{"type": "string"}], "items": false},
                "points": {"type": "array", "items": {
                    "type": "object", "additionalProperties": false,
                    "properties": {"x": {"type": "number"}}}},
                "stages": {"type": "array", "items": {"oneOf": [
                    {"type": "object", "additionalProperties": false, "required": ["kind"],
                     "properties": {"kind": {"const": "fixed", "type": "string"},
                                    "value": {"type": "number"}}},
                    {"type": "object", "additionalProperties": false, "required": ["kind"],
                     "properties": {"kind": {"const": "free", "type": "string"}}}
                ]}},
                "mode": {"anyOf": [
                    {"type": "string", "title": "text"},
                    {"type": "object", "title": "spec", "additionalProperties": false,
                     "properties": {"level": {"type": "integer"}}},
                    {"type": "null"},
                    {"const": "auto"},
                    {"type": "array", "title": "list", "items": {"type": "string"}}
                ]},
                "amount": {"anyOf": [{"type": "integer"}, {"type": "number"}]},
                "level": {"type": "string", "oneOf": [{"const": "low"}, {"const": "high"}]},
                "labels": {"type": "object", "additionalProperties": {"type": "string"}},
                "notes": {"type": "array", "items": {"anyOf": [
                    {"type": "string", "title": "text"},
                    {"title": "loose"}
                ]}}
            }
        }))
    }

    fn set_op(path: &str, value: Literal) -> Operation {
        Operation::Set {
            path: path.into(),
            value,
        }
    }

    fn insert_op(path: &str, value: Literal) -> Operation {
        Operation::Insert {
            path: path.into(),
            value,
        }
    }

    fn import_op(path: &str, json: Value) -> Operation {
        Operation::Import {
            path: path.into(),
            json,
        }
    }

    fn choose_op(path: &str, alternative: &str, discarded: &[&str]) -> Operation {
        Operation::Choose {
            path: path.into(),
            alternative: alternative.into(),
            discarded: discarded.iter().map(|d| d.to_string()).collect(),
        }
    }

    /// Applies an operation that must be refused: one diagnostic, and the draft untouched.
    fn refuse(d: &mut Draft, g: &SchemaGraph, operation: Operation) -> Diagnostic {
        let before = d.clone();
        let mut refused = d.apply(g, operation).expect_err("the operation is refused");
        assert_eq!(*d, before, "a refused operation changes nothing");
        assert_eq!(refused.len(), 1, "{refused:?}");
        assert_eq!(refused[0].layer, Layer::Operation);
        refused.remove(0)
    }

    fn draft() -> (Draft, SchemaGraph) {
        let g = graph();
        (Draft::new("test", "test/v1", &g).0, g)
    }

    fn set(
        d: &mut Draft,
        g: &SchemaGraph,
        path: &str,
        value: Literal,
    ) -> Result<Applied, Vec<Diagnostic>> {
        d.apply(
            g,
            Operation::Set {
                path: path.into(),
                value,
            },
        )
    }

    #[test]
    fn a_new_draft_carries_only_its_fixed_version() {
        let (d, _) = draft();
        assert_eq!(d.instance, json!({"schema_version": "test/v1"}));
    }

    #[test]
    fn a_numeric_looking_string_stays_a_string_and_a_string_is_not_a_number() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/name", Literal::String("007".into())).unwrap();
        assert_eq!(d.instance["name"], json!("007"));
        let refused = set(&mut d, &g, "/scale", Literal::String("1.5".into())).unwrap_err();
        assert_eq!(refused[0].code, "wrong_value");
        assert!(refused[0]
            .repair
            .as_deref()
            .unwrap()
            .contains("--number 1.5"));
    }

    #[test]
    fn a_whole_number_in_an_integer_slot_is_an_integer_and_a_fraction_is_refused() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/count", Literal::Number(3.0)).unwrap();
        assert_eq!(serde_json::to_string(&d.instance["count"]).unwrap(), "3");
        assert!(set(&mut d, &g, "/count", Literal::Number(3.5)).is_err());
        // uint8 holds 0..255.
        assert!(set(&mut d, &g, "/count", Literal::Integer(Number::from(300))).is_err());
        set(&mut d, &g, "/scale", Literal::Number(2.0)).unwrap();
        assert_eq!(serde_json::to_string(&d.instance["scale"]).unwrap(), "2.0");
        // A whole number into a double is written as a double, as its owner writes it.
        set(&mut d, &g, "/scale", Literal::Integer(Number::from(720))).unwrap();
        assert_eq!(
            serde_json::to_string(&d.instance["scale"]).unwrap(),
            "720.0"
        );
        assert!(set(
            &mut d,
            &g,
            "/scale",
            Literal::Integer(Number::from(1u64 << 60))
        )
        .is_err());
    }

    #[test]
    fn null_false_zero_and_empty_are_kept_apart() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/flag", Literal::Null).unwrap();
        assert_eq!(d.instance["flag"], Value::Null);
        set(&mut d, &g, "/flag", Literal::Boolean(false)).unwrap();
        assert_eq!(d.instance["flag"], json!(false));
        set(&mut d, &g, "/name", Literal::String(String::new())).unwrap();
        assert_eq!(d.instance["name"], json!(""));
        set(&mut d, &g, "/tags", Literal::Array).unwrap();
        assert_eq!(d.instance["tags"], json!([]));
        assert!(
            set(&mut d, &g, "/name", Literal::Null).is_err(),
            "name is not nullable"
        );
        d.apply(
            &g,
            Operation::Unset {
                path: "/flag".into(),
            },
        )
        .unwrap();
        assert!(d.instance.get("flag").is_none());
    }

    #[test]
    fn enumerations_and_constants_are_held() {
        let (mut d, g) = draft();
        assert!(set(&mut d, &g, "/kind", Literal::String("c".into())).is_err());
        set(&mut d, &g, "/kind", Literal::String("b".into())).unwrap();
        assert!(set(
            &mut d,
            &g,
            "/schema_version",
            Literal::String("test/v2".into())
        )
        .is_err());
    }

    #[test]
    fn an_escaped_key_is_one_field() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/a~0b~1c", Literal::String("x".into())).unwrap();
        assert_eq!(d.instance["a~b/c"], json!("x"));
    }

    #[test]
    fn a_union_needs_a_choice_and_a_switch_that_drops_values_needs_its_discard() {
        let (mut d, g) = draft();
        let refused = set(&mut d, &g, "/binning/bins", Literal::Integer(4.into())).unwrap_err();
        assert_eq!(refused[0].code, "choice_unresolved");
        let applied = d
            .apply(
                &g,
                Operation::Choose {
                    path: "/binning".into(),
                    alternative: "equal_count".into(),
                    discarded: vec![],
                },
            )
            .unwrap();
        assert_eq!(applied.filled, vec!["/binning/kind".to_string()]);
        set(&mut d, &g, "/binning/bins", Literal::Integer(4.into())).unwrap();
        let refused = d
            .apply(
                &g,
                Operation::Choose {
                    path: "/binning".into(),
                    alternative: "edges".into(),
                    discarded: vec![],
                },
            )
            .unwrap_err();
        assert_eq!(refused[0].code, "choice_discards");
        assert!(refused[0].message.contains("/binning/bins"));
        // The tag is rewritten, never a value the switch drops.
        assert!(
            !refused[0].message.contains("/binning/kind"),
            "{}",
            refused[0].message
        );
        assert_eq!(
            d.instance["binning"],
            json!({"kind": "equal_count", "bins": 4}),
            "nothing changed"
        );
        d.apply(
            &g,
            Operation::Choose {
                path: "/binning".into(),
                alternative: "edges".into(),
                discarded: vec!["/binning/bins".into()],
            },
        )
        .unwrap();
        assert_eq!(d.instance["binning"], json!({"kind": "edges"}));
        // A switch that changes only the tag drops nothing and needs no discard.
        let applied = d
            .apply(
                &g,
                Operation::Choose {
                    path: "/binning".into(),
                    alternative: "equal_count".into(),
                    discarded: vec![],
                },
            )
            .unwrap();
        assert!(applied.discarded.is_empty());
        assert_eq!(d.instance["binning"], json!({"kind": "equal_count"}));
    }

    #[test]
    fn arrays_take_insert_remove_and_move_in_order() {
        let (mut d, g) = draft();
        for (path, text) in [("/tags/-", "x"), ("/tags/0", "y")] {
            d.apply(
                &g,
                Operation::Insert {
                    path: path.into(),
                    value: Literal::String(text.into()),
                },
            )
            .unwrap();
        }
        assert_eq!(d.instance["tags"], json!(["y", "x"]));
        assert_eq!(
            d.apply(
                &g,
                Operation::Insert {
                    path: "/tags/-".into(),
                    value: Literal::String("z".into())
                }
            )
            .unwrap_err()[0]
                .code,
            "max_items"
        );
        d.apply(
            &g,
            Operation::Move {
                from: "/tags/0".into(),
                to: "/tags/-".into(),
            },
        )
        .unwrap();
        assert_eq!(d.instance["tags"], json!(["x", "y"]));
        d.apply(
            &g,
            Operation::Remove {
                path: "/tags/0".into(),
            },
        )
        .unwrap();
        assert_eq!(d.instance["tags"], json!(["y"]));
        assert!(
            d.apply(
                &g,
                Operation::Remove {
                    path: "/tags/01".into()
                }
            )
            .is_err(),
            "leading zero"
        );
        assert!(
            d.apply(
                &g,
                Operation::Unset {
                    path: "/tags/0".into()
                }
            )
            .is_err(),
            "unset is for fields"
        );
    }

    #[test]
    fn a_set_never_replaces_a_container_that_holds_values() {
        let (mut d, g) = draft();
        d.apply(
            &g,
            Operation::Insert {
                path: "/tags/-".into(),
                value: Literal::String("x".into()),
            },
        )
        .unwrap();
        assert_eq!(
            set(&mut d, &g, "/tags", Literal::Array).unwrap_err()[0].code,
            "would_overwrite"
        );
    }

    #[test]
    fn an_unknown_field_is_refused_with_the_fields_there() {
        let (mut d, g) = draft();
        let refused = set(&mut d, &g, "/nmae", Literal::String("x".into())).unwrap_err();
        assert_eq!(refused[0].code, "not_allowed");
        assert!(refused[0].message.contains("name"));
    }

    #[test]
    fn a_refused_operation_changes_nothing_and_is_not_recorded() {
        let (mut d, g) = draft();
        let before = d.clone();
        assert!(set(&mut d, &g, "/count", Literal::String("1".into())).is_err());
        assert_eq!(d, before);
    }

    #[test]
    fn the_draft_envelope_round_trips_and_refuses_unknown_fields() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        let text = serde_json::to_string(&d).unwrap();
        let back: Draft = serde_json::from_str(&text).unwrap();
        assert_eq!(back, d);
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value["operations"][0]["extra"] = json!(1);
        assert!(serde_json::from_value::<Draft>(value).is_err());
    }

    #[test]
    fn each_operation_names_its_own_word() {
        let words: Vec<&str> = [
            set_op("/name", Literal::Null),
            Operation::Unset { path: "/a".into() },
            choose_op("/a", "x", &[]),
            insert_op("/a/-", Literal::Null),
            Operation::Remove { path: "/a".into() },
            Operation::Move {
                from: "/a".into(),
                to: "/b".into(),
            },
            import_op("/a", json!(1)),
        ]
        .iter()
        .map(Operation::word)
        .collect();
        assert_eq!(
            words,
            ["set", "unset", "choose", "insert", "remove", "move", "import"]
        );
    }

    #[test]
    fn a_new_draft_of_an_array_or_scalar_root_starts_from_its_kind() {
        let g = SchemaGraph::new(json!({"type": "array", "items": {"type": "string"}}));
        let (mut d, applied) = Draft::new("list", "list/v1", &g);
        assert_eq!(d.instance, json!([]));
        assert_eq!(applied, Applied::default());
        d.apply(&g, insert_op("/-", Literal::String("x".into())))
            .unwrap();
        assert_eq!(d.instance, json!(["x"]));
        let g = SchemaGraph::new(json!({"type": "string"}));
        assert_eq!(Draft::new("s", "s/v1", &g).0.instance, json!({}));
    }

    #[test]
    fn undo_with_nothing_applied_is_none_and_an_opened_draft_replays_from_its_file() {
        let (d, g) = draft();
        assert_eq!(d.undo(&g).unwrap(), None);
        let start = json!({
            "schema_version": "test/v1",
            "name": "a",
            "binning": {"kind": "edges", "edges": []}
        });
        let mut d = Draft::open("test", "test/v1", start.clone(), "doc.json", "abc");
        assert!(d.unchanged());
        set(&mut d, &g, "/count", Literal::Integer(1.into())).unwrap();
        let applied = d.choose(&g, "/binning", "equal_count", true).unwrap();
        assert_eq!(applied.discarded, vec!["/binning/edges".to_string()]);
        assert!(!d.unchanged());
        let (once, taken) = d.undo(&g).unwrap().unwrap();
        assert_eq!(
            taken,
            choose_op("/binning", "equal_count", &["/binning/edges"])
        );
        assert_eq!(once.instance["binning"], start["binning"]);
        assert_eq!(once.instance["count"], json!(1));
        assert!(
            once.choices.is_empty(),
            "the choice went with its operation"
        );
        assert_eq!(
            once.operations,
            vec![set_op("/count", Literal::Integer(1.into()))]
        );
        assert_eq!(once.source, d.source, "the source is kept");
        let (twice, taken) = once.undo(&g).unwrap().unwrap();
        assert_eq!(taken, set_op("/count", Literal::Integer(1.into())));
        assert_eq!(twice.instance, start);
        assert!(twice.operations.is_empty());
        assert!(twice.unchanged());
    }

    #[test]
    fn the_document_itself_is_not_set_unset_removed_or_inserted() {
        let (mut d, g) = draft();
        for (operation, code) in [
            (set_op("", Literal::Object), "root_not_settable"),
            (Operation::Unset { path: "".into() }, "root_not_settable"),
            (Operation::Remove { path: "".into() }, "root_not_settable"),
            (insert_op("", Literal::Null), "not_an_element"),
        ] {
            let refused = refuse(&mut d, &g, operation);
            assert_eq!(refused.code, code);
            assert_eq!(refused.instance_pointer, "");
        }
        // A move from the whole document is refused by its removal.
        let refused = refuse(
            &mut d,
            &g,
            Operation::Move {
                from: "".into(),
                to: "/extra/copy".into(),
            },
        );
        assert_eq!(refused.code, "root_not_settable");
    }

    #[test]
    fn a_set_at_an_element_overwrites_a_scalar_but_never_writes_past_the_end() {
        let (mut d, g) = draft();
        d.apply(&g, insert_op("/tags/-", Literal::String("x".into())))
            .unwrap();
        set(&mut d, &g, "/tags/0", Literal::String("z".into())).unwrap();
        assert_eq!(d.instance["tags"], json!(["z"]));
        for path in ["/tags/1", "/tags/-"] {
            let refused = refuse(&mut d, &g, set_op(path, Literal::String("y".into())));
            assert_eq!(refused.code, "pointer_index");
            assert_eq!(refused.instance_pointer, path);
            assert!(refused.message.contains("`insert`"), "{}", refused.message);
        }
        let refused = refuse(&mut d, &g, set_op("/tags/5", Literal::String("y".into())));
        assert_eq!(refused.code, "pointer_index");
        assert_eq!(refused.instance_pointer, "/tags/5");
    }

    #[test]
    fn a_set_through_a_scalar_or_an_absent_array_is_refused_where_it_stops() {
        let (mut d, g) = draft();
        // Through an absent scalar field: no container is created for it.
        let refused = refuse(&mut d, &g, set_op("/name/x", Literal::Null));
        assert_eq!(refused.code, "not_a_container");
        assert_eq!(refused.instance_pointer, "/name");
        assert!(refused.message.contains("string"), "{}", refused.message);
        // Through a present scalar.
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        let refused = refuse(&mut d, &g, set_op("/name/x", Literal::Null));
        assert_eq!(refused.code, "not_a_container");
        assert_eq!(refused.instance_pointer, "/name");
        assert_eq!(refused.message, "a string has no fields");
        // Into an absent array: its elements come by `insert`.
        let refused = refuse(&mut d, &g, set_op("/tags/0", Literal::String("x".into())));
        assert_eq!(refused.code, "absent");
        assert_eq!(refused.instance_pointer, "/tags");
        // Into an element one past the end of a present array.
        set(&mut d, &g, "/points", Literal::Array).unwrap();
        let refused = refuse(&mut d, &g, set_op("/points/0/x", Literal::Number(1.0)));
        assert_eq!(refused.code, "absent");
        assert_eq!(refused.instance_pointer, "/points/0");
        assert!(
            refused.message.contains("0 elements"),
            "{}",
            refused.message
        );
        // Through a scalar the schema says nothing about.
        set(&mut d, &g, "/extra/s", Literal::String("text".into())).unwrap();
        let refused = refuse(&mut d, &g, set_op("/extra/s/y/z", Literal::Null));
        assert_eq!(refused.code, "absent");
        assert_eq!(refused.instance_pointer, "/extra/s");
    }

    #[test]
    fn a_set_creates_the_objects_on_its_way_and_refuses_to_replace_one_that_holds_values() {
        let (mut d, g) = draft();
        let applied = set(&mut d, &g, "/window/low", Literal::Number(1.0)).unwrap();
        assert_eq!(applied.created, vec!["/window".to_string()]);
        assert_eq!(d.instance["window"], json!({"low": 1.0}));
        let refused = refuse(&mut d, &g, set_op("/window", Literal::Object));
        assert_eq!(refused.code, "would_overwrite");
        assert_eq!(refused.instance_pointer, "/window");
        assert!(refused.message.contains("object"), "{}", refused.message);
        d.apply(
            &g,
            Operation::Unset {
                path: "/window".into(),
            },
        )
        .unwrap();
        let applied = set(&mut d, &g, "/window", Literal::Object).unwrap();
        assert!(applied.filled.is_empty());
        assert_eq!(d.instance["window"], json!({}));
    }

    #[test]
    fn an_object_at_an_unsettled_union_is_unresolved_and_a_settled_one_carries_its_tag() {
        let (mut d, g) = draft();
        let refused = refuse(&mut d, &g, set_op("/binning", Literal::Object));
        assert_eq!(refused.code, "choice_unresolved");
        assert_eq!(refused.instance_pointer, "/binning");
        assert!(
            refused.message.starts_with("2 kinds"),
            "{}",
            refused.message
        );
        d.apply(&g, choose_op("/binning", "equal_count", &[]))
            .unwrap();
        d.apply(
            &g,
            Operation::Unset {
                path: "/binning".into(),
            },
        )
        .unwrap();
        // The choice outlives the value it settled, so the object is of the chosen kind.
        let applied = set(&mut d, &g, "/binning", Literal::Object).unwrap();
        assert_eq!(applied.filled, vec!["/binning/kind".to_string()]);
        assert_eq!(d.instance["binning"], json!({"kind": "equal_count"}));
    }

    #[test]
    fn each_kind_that_a_field_does_not_take_is_refused_by_name() {
        let (mut d, g) = draft();
        for (path, literal, message) in [
            (
                "/name",
                Literal::Integer(5.into()),
                "a integer cannot go here (expected string)",
            ),
            (
                "/name",
                Literal::Number(1.0),
                "a number cannot go here (expected string)",
            ),
            (
                "/name",
                Literal::Boolean(true),
                "a boolean cannot go here (expected string)",
            ),
            (
                "/name",
                Literal::Object,
                "a object cannot go here (expected string)",
            ),
            (
                "/name",
                Literal::Array,
                "a array cannot go here (expected string)",
            ),
            (
                "/count",
                Literal::Null,
                "a null cannot go here (expected integer): this field is not nullable; \
                 unset it to leave it out",
            ),
            (
                "/count",
                Literal::Integer(Number::from_f64(1.5).unwrap()),
                "this integer is not allowed here",
            ),
        ] {
            let refused = refuse(&mut d, &g, set_op(path, literal));
            assert_eq!(refused.code, "wrong_value");
            assert_eq!(refused.instance_pointer, path);
            assert_eq!(refused.message, message);
        }
    }

    #[test]
    fn numbers_are_refused_where_they_are_not_finite_exact_or_in_bounds() {
        let (mut d, g) = draft();
        let refused = refuse(&mut d, &g, set_op("/scale", Literal::Number(f64::NAN)));
        assert_eq!(refused.code, "wrong_value");
        assert!(refused.message.contains("finite"), "{}", refused.message);
        let refused = refuse(&mut d, &g, set_op("/offset", Literal::Number(1e17)));
        assert_eq!(refused.code, "wrong_value");
        assert!(
            refused.message.contains("give it with --integer"),
            "{}",
            refused.message
        );
        // A negative whole number is an integer of its own sign.
        set(&mut d, &g, "/offset", Literal::Number(-3.0)).unwrap();
        assert_eq!(serde_json::to_string(&d.instance["offset"]).unwrap(), "-3");
        // A bound the schema states is checked by its validator.
        d.apply(&g, choose_op("/binning", "equal_count", &[]))
            .unwrap();
        let refused = refuse(
            &mut d,
            &g,
            set_op("/binning/bins", Literal::Integer(0.into())),
        );
        assert_eq!(refused.code, "wrong_value");
        assert_eq!(refused.instance_pointer, "/binning/bins");
        assert!(refused.message.contains("minimum"), "{}", refused.message);
        set(&mut d, &g, "/binning/bins", Literal::Integer(1.into())).unwrap();
        assert_eq!(
            d.instance["binning"],
            json!({"kind": "equal_count", "bins": 1})
        );
    }

    #[test]
    fn a_scalar_union_takes_the_first_alternative_that_admits_the_value() {
        let (mut d, g) = draft();
        // Both alternatives admit 720, as 720 and 720.0: the first, the integer, is written.
        set(&mut d, &g, "/amount", Literal::Integer(720.into())).unwrap();
        assert_eq!(serde_json::to_string(&d.instance["amount"]).unwrap(), "720");
        d.apply(
            &g,
            Operation::Unset {
                path: "/amount".into(),
            },
        )
        .unwrap();
        set(&mut d, &g, "/amount", Literal::Number(2.5)).unwrap();
        assert_eq!(d.instance["amount"], json!(2.5));
        // Alternatives with no type of their own take the union's.
        set(&mut d, &g, "/level", Literal::String("low".into())).unwrap();
        assert_eq!(d.instance["level"], json!("low"));
        let refused = refuse(&mut d, &g, set_op("/level", Literal::String("mid".into())));
        assert_eq!(refused.code, "wrong_value");
        let refused = refuse(&mut d, &g, set_op("/level", Literal::Integer(1.into())));
        assert_eq!(refused.code, "wrong_value");
    }

    #[test]
    fn where_the_schema_declares_nothing_each_literal_is_written_as_it_is() {
        let (mut d, g) = draft();
        let applied = set(&mut d, &g, "/extra/s", Literal::String("007".into())).unwrap();
        assert_eq!(applied.created, vec!["/extra".to_string()]);
        for (key, literal) in [
            ("n", Literal::Number(1.5)),
            ("i", Literal::Integer(u64::MAX.into())),
            ("b", Literal::Boolean(false)),
            ("z", Literal::Null),
            ("o", Literal::Object),
            ("a", Literal::Array),
        ] {
            set(&mut d, &g, &format!("/extra/{key}"), literal).unwrap();
        }
        // Below a free value, nothing is declared either.
        set(&mut d, &g, "/extra/o/deep", Literal::Integer(2.into())).unwrap();
        assert_eq!(
            d.instance["extra"],
            json!({"s": "007", "n": 1.5, "i": u64::MAX, "b": false, "z": null,
                   "o": {"deep": 2}, "a": []})
        );
        // An object created on the way through a free value is a plain object.
        let applied = set(&mut d, &g, "/extra/p/q", Literal::Boolean(true)).unwrap();
        assert_eq!(applied.created, vec!["/extra/p".to_string()]);
        assert_eq!(d.instance["extra"]["p"], json!({"q": true}));
    }

    #[test]
    fn unset_and_remove_refuse_what_is_not_there() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        for path in ["/count", "/name/x", "/missing/x"] {
            let refused = refuse(&mut d, &g, Operation::Unset { path: path.into() });
            assert_eq!(refused.code, "absent");
            assert_eq!(refused.instance_pointer, path);
            let refused = refuse(&mut d, &g, Operation::Remove { path: path.into() });
            assert_eq!(refused.code, "absent");
            assert_eq!(refused.instance_pointer, path);
        }
        d.apply(
            &g,
            Operation::Remove {
                path: "/name".into(),
            },
        )
        .unwrap();
        assert_eq!(d.instance, json!({"schema_version": "test/v1"}));
        assert_eq!(d.operations.len(), 2, "refusals are not recorded");
    }

    #[test]
    fn insert_refuses_a_non_array_a_full_prefix_and_an_index_past_the_end() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        let refused = refuse(&mut d, &g, insert_op("/name/0", Literal::Null));
        assert_eq!(refused.code, "not_an_array");
        assert_eq!(refused.instance_pointer, "/name");
        assert!(refused.message.contains("string"), "{}", refused.message);
        d.apply(&g, insert_op("/pair/-", Literal::String("a".into())))
            .unwrap();
        let refused = refuse(
            &mut d,
            &g,
            insert_op("/pair/-", Literal::String("b".into())),
        );
        assert_eq!(refused.code, "not_allowed");
        assert_eq!(refused.instance_pointer, "/pair/1");
        assert_eq!(d.instance["pair"], json!(["a"]));
        let refused = refuse(
            &mut d,
            &g,
            insert_op("/pair/5", Literal::String("b".into())),
        );
        assert_eq!(refused.code, "pointer_index");
        assert_eq!(refused.instance_pointer, "/pair/5");
    }

    #[test]
    fn insert_writes_any_literal_where_the_array_declares_no_items() {
        let (mut d, g) = draft();
        let applied = d
            .apply(&g, insert_op("/anything/-", Literal::Integer(3.into())))
            .unwrap();
        assert_eq!(applied.created, vec!["/anything".to_string()]);
        d.apply(&g, insert_op("/anything/0", Literal::String("s".into())))
            .unwrap();
        assert_eq!(d.instance["anything"], json!(["s", 3]));
        // An array inside a free value: nothing is declared about it or its elements.
        set(&mut d, &g, "/extra/list", Literal::Array).unwrap();
        d.apply(&g, insert_op("/extra/list/-", Literal::Boolean(true)))
            .unwrap();
        d.apply(&g, insert_op("/extra/list/-", Literal::Object))
            .unwrap();
        assert_eq!(d.instance["extra"]["list"], json!([true, {}]));
    }

    #[test]
    fn a_move_that_cannot_land_changes_nothing() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        set(&mut d, &g, "/window/low", Literal::Number(1.0)).unwrap();
        let moving = |from: &str, to: &str| Operation::Move {
            from: from.into(),
            to: to.into(),
        };
        let refused = refuse(&mut d, &g, moving("/count", "/offset"));
        assert_eq!(refused.code, "absent");
        assert_eq!(refused.instance_pointer, "/count");
        // A string cannot become an integer.
        let refused = refuse(&mut d, &g, moving("/name", "/count"));
        assert_eq!(refused.code, "incompatible");
        assert_eq!(refused.instance_pointer, "/count");
        // Into itself: the object cannot become its own number field.
        let refused = refuse(&mut d, &g, moving("/window", "/window/low"));
        assert_eq!(refused.code, "incompatible");
        assert_eq!(refused.instance_pointer, "/window/low");
        // A move that lands is recorded as one operation.
        d.apply(&g, moving("/name", "/extra/name")).unwrap();
        assert_eq!(d.instance.get("name"), None);
        assert_eq!(d.instance["extra"], json!({"name": "n"}));
        assert_eq!(d.operations.last(), Some(&moving("/name", "/extra/name")));
    }

    #[test]
    fn import_at_the_root_replaces_the_document_only_when_it_can_become_one() {
        let (mut d, g) = draft();
        d.apply(&g, choose_op("/binning", "equal_count", &[]))
            .unwrap();
        let refused = refuse(&mut d, &g, import_op("", json!([1])));
        assert_eq!(refused.code, "incompatible");
        assert_eq!(refused.instance_pointer, "");
        let document = json!({
            "schema_version": "test/v1",
            "name": "x",
            "binning": {"kind": "edges", "edges": [1.0]}
        });
        d.apply(&g, import_op("", document.clone())).unwrap();
        assert_eq!(d.instance, document);
        assert!(
            d.choices.is_empty(),
            "the old choices went with the old document"
        );
    }

    #[test]
    fn import_names_what_the_schema_refuses_and_never_overwrites_a_container() {
        let (mut d, g) = draft();
        let refused = refuse(&mut d, &g, import_op("/count", json!("x")));
        assert_eq!(refused.code, "incompatible");
        assert_eq!(refused.instance_pointer, "/count");
        assert!(
            refused.message.ends_with("at (value)"),
            "{}",
            refused.message
        );
        let refused = refuse(&mut d, &g, import_op("/window", json!({"low": "x"})));
        assert_eq!(refused.code, "incompatible");
        assert!(refused.message.ends_with("at /low"), "{}", refused.message);
        d.apply(&g, import_op("/window", json!({"high": 2.0})))
            .unwrap();
        assert_eq!(d.instance["window"], json!({"high": 2.0}));
        let refused = refuse(&mut d, &g, import_op("/window", json!({"low": 1.0})));
        assert_eq!(refused.code, "would_overwrite");
        assert_eq!(refused.instance_pointer, "/window");
        // Into an array, at an index: the element is inserted there.
        d.apply(&g, insert_op("/tags/-", Literal::String("x".into())))
            .unwrap();
        d.apply(&g, import_op("/tags/0", json!("q"))).unwrap();
        assert_eq!(d.instance["tags"], json!(["q", "x"]));
        // Through a scalar.
        set(&mut d, &g, "/name", Literal::String("n".into())).unwrap();
        let refused = refuse(&mut d, &g, import_op("/name/x", json!(1)));
        assert_eq!(refused.code, "not_a_container");
        assert_eq!(refused.instance_pointer, "/name");
        // Where nothing is declared, the value is placed whole.
        let applied = d
            .apply(&g, import_op("/extra/x", json!({"a": [1, "b"]})))
            .unwrap();
        assert_eq!(applied.created, vec!["/extra".to_string()]);
        assert_eq!(d.instance["extra"], json!({"x": {"a": [1, "b"]}}));
    }

    #[test]
    fn choose_refuses_where_there_is_no_choice_or_no_such_alternative() {
        let (mut d, g) = draft();
        for (path, alternative, code, message) in [
            ("", "x", "no_choice", "this field is a object, not a choice"),
            (
                "/name",
                "x",
                "no_choice",
                "this field is a string, not a choice",
            ),
            (
                "/extra/x",
                "x",
                "no_choice",
                "the schema declares nothing here to choose",
            ),
            // An index below an object is a field name, not an append.
            (
                "/extra/0",
                "x",
                "no_choice",
                "the schema declares nothing here to choose",
            ),
            (
                "/binning",
                "nope",
                "unknown_alternative",
                "\"nope\" is not an alternative here; they are: edges, equal_count",
            ),
        ] {
            let refused = refuse(&mut d, &g, choose_op(path, alternative, &[]));
            assert_eq!(refused.code, code, "{path}");
            assert_eq!(refused.instance_pointer, path);
            assert_eq!(refused.message, message);
        }
    }

    #[test]
    fn choose_at_an_array_end_appends_and_at_an_element_replaces_it() {
        let (mut d, g) = draft();
        let applied = d.apply(&g, choose_op("/stages/-", "fixed", &[])).unwrap();
        assert_eq!(applied.created, vec!["/stages".to_string()]);
        assert_eq!(applied.filled, vec!["/stages/0/kind".to_string()]);
        // Recorded at the index it landed on, not at `-`.
        assert_eq!(
            d.operations.last(),
            Some(&choose_op("/stages/0", "fixed", &[]))
        );
        // The index one past the last appends too.
        d.apply(&g, choose_op("/stages/1", "free", &[])).unwrap();
        assert_eq!(
            d.instance["stages"],
            json!([{"kind": "fixed"}, {"kind": "free"}])
        );
        assert_eq!(
            d.choices.get("/stages/0").map(String::as_str),
            Some("fixed")
        );
        assert_eq!(d.choices.get("/stages/1").map(String::as_str), Some("free"));
        set(&mut d, &g, "/stages/0/value", Literal::Number(2.0)).unwrap();
        // Past the end is refused.
        let refused = refuse(&mut d, &g, choose_op("/stages/5", "free", &[]));
        assert_eq!(refused.code, "pointer_index");
        assert_eq!(refused.instance_pointer, "/stages/5");
        // An element's switch names what it drops, and replaces the element in place.
        let refused = refuse(&mut d, &g, choose_op("/stages/0", "free", &[]));
        assert_eq!(refused.code, "choice_discards");
        assert_eq!(refused.pointers, vec!["/stages/0/value".to_string()]);
        let applied = d
            .apply(&g, choose_op("/stages/0", "free", &["/stages/0/value"]))
            .unwrap();
        assert_eq!(applied.discarded, vec!["/stages/0/value".to_string()]);
        assert_eq!(
            d.instance["stages"],
            json!([{"kind": "free"}, {"kind": "free"}])
        );
        // Removing an element drops its choice and moves those after it; the choices before
        // it and outside the array stay.
        d.apply(&g, choose_op("/stages/0", "fixed", &[])).unwrap();
        d.apply(&g, choose_op("/stages/-", "fixed", &[])).unwrap();
        d.apply(&g, choose_op("/binning", "edges", &[])).unwrap();
        d.apply(
            &g,
            Operation::Remove {
                path: "/stages/1".into(),
            },
        )
        .unwrap();
        assert_eq!(
            d.instance["stages"],
            json!([{"kind": "fixed"}, {"kind": "fixed"}])
        );
        let choices = |d: &Draft| {
            d.choices
                .iter()
                .map(|(p, l)| format!("{p}={l}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            choices(&d),
            ["/binning=edges", "/stages/0=fixed", "/stages/1=fixed"]
        );
        d.apply(
            &g,
            Operation::Remove {
                path: "/stages/0".into(),
            },
        )
        .unwrap();
        assert_eq!(d.instance["stages"], json!([{"kind": "fixed"}]));
        assert_eq!(choices(&d), ["/binning=edges", "/stages/0=fixed"]);
        // An appended alternative with nothing to write starts as an empty object.
        d.apply(&g, choose_op("/notes/-", "loose", &[])).unwrap();
        assert_eq!(d.instance["notes"], json!([{}]));
        assert_eq!(d.choices.get("/notes/0").map(String::as_str), Some("loose"));
    }

    #[test]
    fn choose_keeps_a_value_its_alternative_admits_and_writes_each_kinds_initial_value() {
        let (mut d, g) = draft();
        // A string alternative where nothing is: the choice is recorded, nothing written.
        let applied = d.apply(&g, choose_op("/mode", "text", &[])).unwrap();
        assert_eq!(applied, Applied::default());
        assert_eq!(d.instance.get("mode"), None);
        assert_eq!(d.choices.get("/mode").map(String::as_str), Some("text"));
        set(&mut d, &g, "/mode", Literal::String("abc".into())).unwrap();
        // The value already fits: kept as it is.
        d.apply(&g, choose_op("/mode", "text", &[])).unwrap();
        assert_eq!(d.instance["mode"], json!("abc"));
        // A scalar under an object alternative is dropped whole, by name.
        let refused = refuse(&mut d, &g, choose_op("/mode", "spec", &[]));
        assert_eq!(refused.code, "choice_discards");
        assert_eq!(refused.pointers, vec!["/mode".to_string()]);
        let applied = d.apply(&g, choose_op("/mode", "spec", &["/mode"])).unwrap();
        assert_eq!(applied.discarded, vec!["/mode".to_string()]);
        assert_eq!(d.instance["mode"], json!({}));
        // An object under the null alternative is dropped whole; null is written.
        let refused = refuse(&mut d, &g, choose_op("/mode", "null", &[]));
        assert_eq!(refused.pointers, vec!["/mode".to_string()]);
        d.apply(&g, choose_op("/mode", "null", &["/mode"])).unwrap();
        assert_eq!(d.instance["mode"], Value::Null);
        // A constant alternative writes its constant, and an array alternative an empty array.
        d.apply(&g, choose_op("/mode", "auto", &["/mode"])).unwrap();
        assert_eq!(d.instance["mode"], json!("auto"));
        d.apply(&g, choose_op("/mode", "list", &["/mode"])).unwrap();
        assert_eq!(d.instance["mode"], json!([]));
        // An object that already carries the tag keeps it, and nothing is filled.
        d.apply(&g, choose_op("/binning", "edges", &[])).unwrap();
        set(&mut d, &g, "/binning/edges", Literal::Array).unwrap();
        let applied = d.apply(&g, choose_op("/binning", "edges", &[])).unwrap();
        assert!(applied.filled.is_empty());
        assert_eq!(d.instance["binning"], json!({"kind": "edges", "edges": []}));
    }

    #[test]
    fn choose_at_a_root_union_writes_and_retags_the_document() {
        let tagged = |tag: &str| {
            json!({"type": "object", "additionalProperties": false, "required": ["kind"],
                   "properties": {"kind": {"const": tag, "type": "string"},
                                  "n": {"type": "integer"}}})
        };
        // `b` declares only its tag and allows any other field.
        let open = json!({"type": "object", "required": ["kind"],
                          "properties": {"kind": {"const": "b", "type": "string"}}});
        let g = SchemaGraph::new(json!({"oneOf": [tagged("a"), open]}));
        let (mut d, _) = Draft::new("root", "root/v1", &g);
        assert_eq!(d.instance, json!({}));
        let applied = d.apply(&g, choose_op("", "a", &[])).unwrap();
        assert_eq!(applied.filled, vec!["/kind".to_string()]);
        assert_eq!(d.instance, json!({"kind": "a"}));
        set(&mut d, &g, "/n", Literal::Integer(4.into())).unwrap();
        // A switch rewrites the tag and keeps what the other alternative admits, declared or
        // not.
        for (alternative, tag) in [("b", "b"), ("a", "a")] {
            let applied = d.apply(&g, choose_op("", alternative, &[])).unwrap();
            assert!(applied.discarded.is_empty());
            assert_eq!(d.instance, json!({"kind": tag, "n": 4}));
            assert_eq!(d.choices.get("").map(String::as_str), Some(alternative));
        }
    }

    #[test]
    fn an_object_literal_at_a_mixed_union_goes_to_its_one_object_alternative() {
        let (mut d, g) = draft();
        let applied = set(&mut d, &g, "/mode", Literal::Object).unwrap();
        assert_eq!(applied, Applied::default());
        assert_eq!(d.instance["mode"], json!({}));
        set(&mut d, &g, "/mode/level", Literal::Integer(2.into())).unwrap();
        assert_eq!(d.instance["mode"], json!({"level": 2}));
    }

    #[test]
    fn a_map_field_takes_any_key_with_its_declared_value() {
        let (mut d, g) = draft();
        set(&mut d, &g, "/labels/any key", Literal::String("v".into())).unwrap();
        assert_eq!(d.instance["labels"], json!({"any key": "v"}));
        let refused = refuse(
            &mut d,
            &g,
            set_op("/labels/other", Literal::Integer(1.into())),
        );
        assert_eq!(refused.code, "wrong_value");
        assert_eq!(refused.instance_pointer, "/labels/other");
        assert_eq!(
            declared_fields(&g.facets("/properties/labels").unwrap()),
            ["*"]
        );
        let root = declared_fields(&g.facets("").unwrap());
        assert_eq!(root[..3], ["schema_version", "name", "binning"]);
        assert!(root.contains(&"stages".to_string()));
        assert!(!root.contains(&"*".to_string()), "no map of the root's own");
    }

    #[test]
    fn a_choice_that_drops_a_value_removes_it_and_a_value_alternative_is_never_a_placeholder() {
        let (mut d, g) = draft();
        // A switch to a string alternative drops the object, and the field waits for its string.
        d.apply(&g, import_op("/mode", json!({"level": 1})))
            .unwrap();
        let applied = d.apply(&g, choose_op("/mode", "text", &["/mode"])).unwrap();
        assert_eq!(applied.discarded, vec!["/mode".to_string()]);
        assert!(d.instance.get("mode").is_none(), "{}", d.instance);
        assert_eq!(d.choices.get("/mode").map(String::as_str), Some("text"));
        // A string alternative appended to an array has no empty form: insert its value instead.
        let refused = refuse(&mut d, &g, choose_op("/notes/-", "text", &[]));
        assert_eq!(refused.code, "choice_needs_value");
        assert!(refused.repair.as_deref().unwrap_or("").contains("insert"));
        // An untyped alternative admits an empty object, so it may start as one.
        d.apply(&g, choose_op("/notes/-", "loose", &[])).unwrap();
        assert_eq!(d.instance["notes"], json!([{}]));
    }

    #[test]
    fn a_number_json_cannot_write_is_refused_where_the_schema_declares_nothing() {
        let (mut d, g) = draft();
        for x in [f64::NAN, f64::INFINITY] {
            let refused = refuse(&mut d, &g, set_op("/extra/n", Literal::Number(x)));
            assert_eq!(refused.code, "wrong_value");
            assert_eq!(refused.instance_pointer, "/extra/n");
        }
    }

    #[test]
    fn import_checks_every_element_and_field_at_any_depth() {
        let (mut d, g) = draft();
        let refused = refuse(&mut d, &g, import_op("/tags", json!([1, 2])));
        assert_eq!(refused.code, "incompatible");
        assert_eq!(refused.instance_pointer, "/tags");
        d.apply(&g, import_op("/tags", json!(["a", "b"]))).unwrap();
        assert_eq!(d.instance["tags"], json!(["a", "b"]));
    }
}
