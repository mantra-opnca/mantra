//! `mantra.document-view/v1alpha1`: a contract's fields, or a document's values, as a tree.
//!
//! A schema view explains: each field's type, whether it is required, its constraints, its
//! alternatives by name, its description and the annotations the schema carries, each labelled by
//! where it comes from. A file view shows what a document says: each value, the alternative it
//! selects and how that was decided, the declared fields it leaves out, the required ones it lacks
//! and the choices still open. Neither writes, normalizes or fills anything.

use crate::catalog::{Authoring, Consumer, ContextRole, Entry};
use crate::check::CheckReport;
use crate::hints::Hints;
use crate::pointer;
use crate::schema::{
    format_range, scalar_text, Additional, ChoiceSource, Combinator, Facets, LocateError,
    SchemaGraph,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const DOCUMENT_VIEW_SCHEMA: &str = "mantra.document-view/v1alpha1";

/// Whether the view explains a contract or shows a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ViewMode {
    Schema,
    File,
}

/// Where an annotation comes from: never confused with a value the document holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationSource {
    /// The schema's `default`: generated from the owning type, it is the value the type's reader
    /// takes when the field is absent. Offered, never inserted.
    SchemaDefault,
    /// One of the schema's `examples`: an illustration, never a recommendation.
    Example,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    pub source: AnnotationSource,
    pub value: Value,
}

/// What a field holds in a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Presence {
    /// The document holds a value (which may be `false`, `0`, `""`, `[]` or `{}`).
    Present,
    /// The document holds an explicit `null`.
    Null,
    /// The document leaves the field out.
    Absent,
}

/// One alternative of a union.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlternativeView {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<Box<Node>>,
}

/// A union: `oneOf` (exactly one alternative holds) or `anyOf` (one or more).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Alternatives {
    pub combinator: String,
    /// The field whose constant names each alternative, where every alternative has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// The alternative a document selects (file views), and how that was decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_by: Option<ChoiceSource>,
    /// Set where a document's value fits several alternatives or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unresolved: Option<String>,
    pub options: Vec<AlternativeView>,
}

/// One node of the tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// The instance pointer (`*` for any element or map key in a schema view).
    pub pointer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_pointer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The hint's explanation, kept apart from the schema's description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nullable: bool,
    /// As a field of its parent object: whether the parent requires it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant: Option<Value>,
    /// The values an enumeration allows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<Annotation>,
    /// File views: what the document holds here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence: Option<Presence>,
    /// File views: the value, for a scalar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<Node>,
    /// File views: the elements of an array or the entries of a map.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<Node>,
    /// Schema views: what each element or map value is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<Box<Node>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternatives: Option<Alternatives>,
    /// File views: required fields the document lacks here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_required: Vec<String>,
    /// Why children are not shown: the depth limit, or a definition already being shown above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<String>,
}

/// `mantra.document-view/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub schema_version: String,
    pub mode: ViewMode,
    pub key: String,
    pub schema_id: String,
    pub title: String,
    pub role: crate::catalog::Role,
    pub authoring: Authoring,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub consumers: Vec<Consumer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context: Vec<ContextRole>,
    pub at: String,
    /// File views: the SHA-256 of the bytes shown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// File views: the document's layers, with no context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<CheckReport>,
    pub node: Node,
}

/// What a view is built with.
pub struct ViewOptions<'a> {
    pub at: &'a str,
    /// Levels of children shown below `at`.
    pub depth: usize,
    pub choices: &'a BTreeMap<String, String>,
}

impl View {
    fn frame(entry: &Entry, mode: ViewMode, at: &str, node: Node) -> Self {
        View {
            schema_version: DOCUMENT_VIEW_SCHEMA.into(),
            mode,
            key: entry.key.clone(),
            schema_id: entry.schema_id.clone(),
            title: entry.title.clone(),
            role: entry.role,
            authoring: entry.authoring(),
            consumers: entry.consumers.clone(),
            context: entry.context.clone(),
            at: at.into(),
            sha256: None,
            check: None,
            node,
        }
    }
}

/// The schema view of an entry at an instance pointer.
pub fn schema_view(entry: &Entry, options: &ViewOptions) -> Result<View, LocateError> {
    let graph = entry.graph();
    // The union at `--at` itself is shown as its alternatives; only a field below one needs the
    // choice made.
    let facets = match graph.locate_schema(options.at, options.choices) {
        Ok(located) => located.facets,
        Err(LocateError::Unresolved {
            instance_pointer,
            schema_pointer,
            ..
        }) if instance_pointer == options.at => Some(graph.facets(&schema_pointer)?),
        Err(error) => return Err(error),
    };
    let mut builder = Builder {
        graph,
        hints: &entry.hints,
        stack: Vec::new(),
        nodes: 0,
    };
    let node = match &facets {
        Some(facets) => builder.schema_node(facets, options.at, None, options.depth),
        None => free_node(options.at),
    };
    Ok(View::frame(entry, ViewMode::Schema, options.at, node))
}

/// The file view of a document at an instance pointer.
pub fn file_view(
    entry: &Entry,
    document: &Value,
    options: &ViewOptions,
    sha256: String,
    check: CheckReport,
) -> Result<View, LocateError> {
    let graph = entry.graph();
    let tokens = pointer::parse(options.at).map_err(|e| LocateError::NotAllowed {
        instance_pointer: options.at.into(),
        schema_pointer: String::new(),
        message: e.to_string(),
    })?;
    let value = pointer::get(document, &tokens);
    let mut builder = Builder {
        graph,
        hints: &entry.hints,
        stack: Vec::new(),
        nodes: 0,
    };
    let node = match graph.locate(document, options.at, options.choices) {
        Ok(located) => match &located.facets {
            Some(facets) => builder.file_node(
                facets,
                document,
                value,
                options.at,
                None,
                options.depth,
                options.choices,
            ),
            None => {
                let mut node = free_node(options.at);
                fill_value(&mut node, value);
                node
            }
        },
        Err(LocateError::Unresolved {
            instance_pointer,
            candidates,
            schema_pointer,
        }) if instance_pointer == options.at => {
            let mut node = free_node(options.at);
            node.kind = "choice".into();
            // A declared union, not a free region: its own description, if any, is the schema's.
            node.description = graph
                .facets(&schema_pointer)
                .ok()
                .and_then(|f| f.description.clone());
            node.schema_pointer = Some(schema_pointer.clone());
            fill_value(&mut node, value);
            node.alternatives = Some(Alternatives {
                combinator: union_keyword(graph, &schema_pointer),
                tag: None,
                selected: None,
                selected_by: None,
                unresolved: Some("the value fits several alternatives or none".into()),
                options: candidates
                    .into_iter()
                    .map(|label| AlternativeView {
                        label,
                        description: None,
                        node: None,
                    })
                    .collect(),
            });
            node
        }
        Err(other) => return Err(other),
    };
    let mut view = View::frame(entry, ViewMode::File, options.at, node);
    view.sha256 = Some(sha256);
    view.check = Some(check);
    Ok(view)
}

/// The keyword of the union at `schema_pointer`: `oneOf` (exactly one) or `anyOf` (one or more).
fn union_keyword(graph: &SchemaGraph, schema_pointer: &str) -> String {
    graph
        .facets(schema_pointer)
        .ok()
        .and_then(|f| {
            f.union
                .map(|(combinator, _)| combinator.keyword().to_string())
        })
        .unwrap_or_else(|| "oneOf".into())
}

fn free_node(pointer: &str) -> Node {
    Node {
        pointer: pointer.into(),
        name: None,
        schema_pointer: None,
        label: None,
        group: None,
        description: Some("the schema allows any value here and declares nothing about it".into()),
        explanation: None,
        kind: "any".into(),
        nullable: false,
        required: None,
        constraints: Vec::new(),
        constant: None,
        allowed: None,
        annotations: Vec::new(),
        presence: None,
        value: None,
        fields: Vec::new(),
        entries: Vec::new(),
        element: None,
        alternatives: None,
        missing_required: Vec::new(),
        truncated: None,
    }
}

fn fill_value(node: &mut Node, value: Option<&Value>) {
    node.presence = Some(match value {
        None => Presence::Absent,
        Some(Value::Null) => Presence::Null,
        Some(_) => Presence::Present,
    });
    if let Some(value) = value {
        if !value.is_object() && !value.is_array() {
            node.value = Some(value.clone());
        } else if value.as_object().is_some_and(|m| m.is_empty()) {
            node.value = Some(Value::Object(Default::default()));
        } else if value.as_array().is_some_and(|a| a.is_empty()) {
            node.value = Some(Value::Array(Vec::new()));
        }
    }
}

/// The constraints a node's keywords state, in words.
pub fn constraints(facets: &Facets) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(format) = &facets.format {
        match format_range(format) {
            Some((low, high)) => out.push(format!("{format}: an integer from {low} to {high}")),
            None => out.push(format!("format {format}")),
        }
    }
    for (keyword, value) in &facets.bounds {
        let word = match keyword.as_str() {
            "minimum" => ">=",
            "maximum" => "<=",
            "exclusiveMinimum" => ">",
            "exclusiveMaximum" => "<",
            "multipleOf" => "a multiple of",
            "minLength" => "length >=",
            "maxLength" => "length <=",
            "pattern" => "matches",
            other => other,
        };
        // A minimum the format already states is not repeated.
        if facets.format.as_deref().and_then(format_range).is_some()
            && keyword == "minimum"
            && value == &serde_json::json!(0)
        {
            continue;
        }
        out.push(format!("{word} {}", scalar_text(value)));
    }
    if let Some(n) = facets.min_items {
        out.push(format!("at least {n} element(s)"));
    }
    if let Some(n) = facets.max_items {
        out.push(format!("at most {n} element(s)"));
    }
    if facets.unique_items {
        out.push("elements distinct".into());
    }
    if facets.additional == Some(Additional::Forbidden) && !facets.properties.is_empty() {
        out.push("no other fields".into());
    }
    out
}

/// The most fields one schema view expands. A recursive grammar (an expression tree) doubles at
/// each level, so a deep `--depth` would otherwise write gigabytes; past this, a node is cut off
/// as a depth limit is, with a line saying why.
pub const SCHEMA_VIEW_NODES: usize = 2_000;

struct Builder<'a> {
    graph: &'a SchemaGraph,
    hints: &'a Hints,
    stack: Vec<String>,
    /// Schema nodes built so far, against `SCHEMA_VIEW_NODES`.
    nodes: usize,
}

impl Builder<'_> {
    fn base(&self, facets: &Facets, pointer: &str, name: Option<&str>) -> Node {
        let hint = self.hints.for_pointer(&generic(pointer));
        let mut annotations = Vec::new();
        if let Some(default) = &facets.default {
            annotations.push(Annotation {
                source: AnnotationSource::SchemaDefault,
                value: default.clone(),
            });
        }
        for example in &facets.examples {
            annotations.push(Annotation {
                source: AnnotationSource::Example,
                value: example.clone(),
            });
        }
        let kind = if facets.is_object() && facets.types.is_none() {
            "object".into()
        } else if facets.is_array() && facets.types.is_none() {
            "array".into()
        } else {
            let mut name = facets.type_name();
            if facets.nullable() && facets.types.as_ref().is_some_and(|t| t.len() > 1) {
                name = facets
                    .types
                    .as_ref()
                    .unwrap()
                    .iter()
                    .filter(|t| *t != "null")
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" or ");
            }
            name
        };
        Node {
            pointer: pointer.into(),
            name: name.map(String::from),
            schema_pointer: Some(facets.pointer().into()),
            label: hint.and_then(|h| h.label.clone()),
            group: hint.and_then(|h| h.group.clone()),
            description: facets.description.clone().or(facets.title.clone()),
            explanation: hint.and_then(|h| h.explanation.clone()),
            kind,
            nullable: facets.nullable(),
            required: None,
            constraints: constraints(facets),
            constant: facets.constant.clone(),
            allowed: facets.enumeration.clone(),
            annotations,
            presence: None,
            value: None,
            fields: Vec::new(),
            entries: Vec::new(),
            element: None,
            alternatives: None,
            missing_required: Vec::new(),
            truncated: None,
        }
    }

    /// The definition a node's references lead to, for recursion control.
    fn definition(facets: &Facets) -> Option<String> {
        facets
            .pointers
            .iter()
            .find(|p| p.starts_with("/$defs/"))
            .cloned()
    }

    fn ordered_fields<'f>(
        &self,
        facets: &'f Facets,
        pointer: &str,
    ) -> Vec<&'f crate::schema::Property> {
        let mut fields: Vec<&crate::schema::Property> = facets.properties.iter().collect();
        fields.sort_by_key(|p| {
            let child = generic(&pointer::child(pointer, &p.name));
            let order = self.hints.for_pointer(&child).and_then(|h| h.order);
            (order.is_none(), order.unwrap_or(0), !p.required)
        });
        fields
    }

    fn schema_node(
        &mut self,
        facets: &Facets,
        pointer: &str,
        name: Option<&str>,
        depth: usize,
    ) -> Node {
        let mut node = self.base(facets, pointer, name);
        let definition = Self::definition(facets);
        if let Some(def) = &definition {
            if self.stack.contains(def) {
                node.truncated = Some(format!("recursive: {def} is shown above"));
                return node;
            }
        }
        let has_children = facets.union.is_some()
            || !facets.properties.is_empty()
            || facets.items.is_some()
            || matches!(facets.additional, Some(Additional::Schema(_)));
        self.nodes += 1;
        let over_budget = self.nodes > SCHEMA_VIEW_NODES;
        if depth == 0 || over_budget {
            if has_children {
                node.truncated = Some(if over_budget {
                    format!(
                        "size: the view holds {SCHEMA_VIEW_NODES} fields; show this part with --at"
                    )
                } else {
                    "depth: show it with --at or a larger --depth".into()
                });
            }
            if let Some((combinator, union)) = &facets.union {
                node.alternatives = Some(self.alternatives_shallow(*combinator, union));
            }
            return node;
        }
        if let Some(def) = &definition {
            self.stack.push(def.clone());
        }
        if let Some((combinator, union)) = &facets.union {
            let alternatives = self.graph.alternatives(union);
            let options = alternatives
                .iter()
                .map(|alt| AlternativeView {
                    label: alt.label.clone(),
                    description: alt.description.clone(),
                    node: self
                        .graph
                        .facets(&alt.pointer)
                        .ok()
                        .map(|f| Box::new(self.schema_node(&f, pointer, None, depth - 1))),
                })
                .collect();
            node.alternatives = Some(Alternatives {
                combinator: combinator.keyword().into(),
                tag: self.graph.tag_of(union),
                selected: None,
                selected_by: None,
                unresolved: None,
                options,
            });
        }
        for property in self.ordered_fields(facets, pointer) {
            let child = pointer::child(pointer, &property.name);
            if let Ok(f) = self.graph.facets(&property.pointer) {
                let mut field = self.schema_node(&f, &child, Some(&property.name), depth - 1);
                field.required = Some(property.required);
                node.fields.push(field);
            }
        }
        let element = match (&facets.items, &facets.additional) {
            (Some(Additional::Schema(p)), _) if facets.is_array() => Some(p.clone()),
            (_, Some(Additional::Schema(p))) => Some(p.clone()),
            _ => None,
        };
        if let Some(element) = element {
            if let Ok(f) = self.graph.facets(&element) {
                node.element = Some(Box::new(self.schema_node(
                    &f,
                    &format!("{pointer}/*"),
                    None,
                    depth - 1,
                )));
            }
        }
        if definition.is_some() {
            self.stack.pop();
        }
        node
    }

    fn alternatives_shallow(&self, combinator: Combinator, union: &[String]) -> Alternatives {
        Alternatives {
            combinator: combinator.keyword().into(),
            tag: self.graph.tag_of(union),
            selected: None,
            selected_by: None,
            unresolved: None,
            options: self
                .graph
                .alternatives(union)
                .into_iter()
                .map(|alt| AlternativeView {
                    label: alt.label,
                    description: alt.description,
                    node: None,
                })
                .collect(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn file_node(
        &mut self,
        facets: &Facets,
        document: &Value,
        value: Option<&Value>,
        pointer: &str,
        name: Option<&str>,
        depth: usize,
        choices: &BTreeMap<String, String>,
    ) -> Node {
        // The facets passed in are already settled for the value (the alternative it selects).
        let mut node = self.base(facets, pointer, name);
        fill_value(&mut node, value);
        if let Ok(located) = self.graph.locate(document, pointer, choices) {
            if let Some(last) = located
                .through
                .iter()
                .rev()
                .find(|c| c.instance_pointer == pointer)
            {
                let union_facets = self.graph.facets(&last.schema_pointer).ok();
                let union = union_facets
                    .and_then(|f| f.union.map(|(_, u)| u))
                    .unwrap_or_default();
                let mut alternatives = self.alternatives_shallow(last.combinator, &union);
                alternatives.selected = Some(last.label.clone());
                alternatives.selected_by = Some(last.source);
                node.alternatives = Some(alternatives);
                node.kind = format!("{} ({})", node.kind, last.label);
            }
        }
        let Some(value) = value else {
            return node;
        };
        if depth == 0 {
            if value.as_object().is_some_and(|m| !m.is_empty())
                || value.as_array().is_some_and(|a| !a.is_empty())
            {
                node.truncated = Some("depth: show it with --at or a larger --depth".into());
            }
            return node;
        }
        match value {
            Value::Object(map) => {
                for property in self.ordered_fields(facets, pointer) {
                    let child = pointer::child(pointer, &property.name);
                    let child_value = map.get(&property.name);
                    if child_value.is_none() && property.required {
                        node.missing_required.push(property.name.clone());
                    }
                    let field = self.child_node(
                        document,
                        child_value,
                        &child,
                        Some(&property.name),
                        depth,
                        choices,
                    );
                    let mut field = field;
                    field.required = Some(property.required);
                    node.fields.push(field);
                }
                for (key, child_value) in map {
                    if facets.property(key).is_some() {
                        continue;
                    }
                    let child = pointer::child(pointer, key);
                    node.entries.push(self.child_node(
                        document,
                        Some(child_value),
                        &child,
                        Some(key),
                        depth,
                        choices,
                    ));
                }
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    let child = format!("{pointer}/{index}");
                    node.entries.push(self.child_node(
                        document,
                        Some(item),
                        &child,
                        None,
                        depth,
                        choices,
                    ));
                }
            }
            _ => {}
        }
        node
    }

    fn child_node(
        &mut self,
        document: &Value,
        value: Option<&Value>,
        pointer: &str,
        name: Option<&str>,
        depth: usize,
        choices: &BTreeMap<String, String>,
    ) -> Node {
        match self.graph.locate(document, pointer, choices) {
            Ok(located) => match located.facets {
                Some(facets) => {
                    self.file_node(&facets, document, value, pointer, name, depth - 1, choices)
                }
                None => {
                    let mut node = free_node(pointer);
                    node.name = name.map(String::from);
                    fill_value(&mut node, value);
                    if let Some(v) = value {
                        if v.is_object() || v.is_array() {
                            node.value = Some(v.clone());
                        }
                    }
                    node
                }
            },
            Err(error) => {
                let mut node = free_node(pointer);
                node.name = name.map(String::from);
                node.description = None;
                fill_value(&mut node, value);
                if let Some(v) = value {
                    if v.is_object() || v.is_array() {
                        node.value = Some(v.clone());
                    }
                }
                match error {
                    LocateError::Unresolved {
                        candidates,
                        schema_pointer,
                        ..
                    } => {
                        node.kind = "choice".into();
                        node.description = None;
                        let combinator = union_keyword(self.graph, &schema_pointer);
                        node.schema_pointer = Some(schema_pointer);
                        node.alternatives = Some(Alternatives {
                            combinator,
                            tag: None,
                            selected: None,
                            selected_by: None,
                            unresolved: Some(if value.is_some() {
                                "the value fits several alternatives, or none".into()
                            } else {
                                "no alternative chosen yet".into()
                            }),
                            options: candidates
                                .into_iter()
                                .map(|label| AlternativeView {
                                    label,
                                    description: None,
                                    node: None,
                                })
                                .collect(),
                        });
                    }
                    other => {
                        node.kind = "not allowed".into();
                        node.description =
                            Some(other.diagnostic(crate::Layer::ParseSchema).message);
                    }
                }
                node
            }
        }
    }
}

/// A pointer with each array index written `*`, the form hints use.
fn generic(pointer: &str) -> String {
    match pointer::parse(pointer) {
        Ok(tokens) => pointer::join(
            &tokens
                .iter()
                .map(|t| {
                    if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) {
                        "*".to_string()
                    } else {
                        t.clone()
                    }
                })
                .collect::<Vec<_>>(),
        ),
        Err(_) => pointer.into(),
    }
}

/// The view as text: one line per node, indented by depth.
pub fn render_text(view: &View) -> Vec<String> {
    let mut lines = vec![format!(
        "{} ({}) — {}; role {}; {}",
        view.key,
        view.schema_id,
        view.title,
        view.role.word(),
        match &view.authoring {
            Authoring::Generic => "built with mantra document".to_string(),
            Authoring::Specialized { command } => format!("built with {command}"),
            Authoring::ReadOnly { reason } => format!("read-only: {reason}"),
            Authoring::Refused { reason } => format!("not buildable here: {reason}"),
        }
    )];
    if !view.consumers.is_empty() {
        lines.push(format!(
            "read by: {}",
            view.consumers
                .iter()
                .map(|c| format!("mantra {} --{}", c.command, c.argument.replace('_', "-")))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !view.context.is_empty() {
        lines.push(format!(
            "checked against: {}",
            view.context
                .iter()
                .map(|c| format!("--context {}=PATH ({})", c.name, c.description))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(check) = &view.check {
        let states: Vec<String> = check
            .layers
            .iter()
            .map(|l| {
                format!(
                    "{}: {}",
                    serde_json::to_value(l.layer)
                        .ok()
                        .and_then(|v| v.as_str().map(String::from))
                        .unwrap_or_default(),
                    serde_json::to_value(l.state)
                        .ok()
                        .and_then(|v| v.as_str().map(String::from))
                        .unwrap_or_default()
                )
            })
            .collect();
        lines.push(format!("checks: {}", states.join(", ")));
        for diagnostic in check.errors().into_iter().take(20) {
            lines.push(format!("  ! {}", diagnostic.line()));
        }
    }
    lines.push(format!(
        "at {}",
        if view.at.is_empty() { "/" } else { &view.at }
    ));
    node_lines(&view.node, 0, &mut lines);
    lines
}

fn node_lines(node: &Node, indent: usize, lines: &mut Vec<String>) {
    let pad = "  ".repeat(indent);
    let mut head = match &node.name {
        Some(name) => name.clone(),
        None => node.pointer.rsplit('/').next().unwrap_or("").to_string(),
    };
    if head.is_empty() {
        head = "(document)".into();
    }
    if let Some(label) = &node.label {
        head = format!("{head} [{label}]");
    }
    let mut facts = Vec::new();
    match node.required {
        Some(true) => facts.push("required".to_string()),
        Some(false) => facts.push("optional".to_string()),
        None => {}
    }
    facts.push(node.kind.clone());
    if node.nullable {
        facts.push("or null".into());
    }
    if let Some(constant) = &node.constant {
        facts.push(format!("= {constant}"));
    }
    if let Some(allowed) = &node.allowed {
        facts.push(format!(
            "one of: {}",
            allowed
                .iter()
                .map(scalar_text)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    facts.extend(node.constraints.iter().cloned());
    let mut line = format!("{pad}{head}  ({})", facts.join("; "));
    match node.presence {
        Some(Presence::Present) => {
            if let Some(value) = &node.value {
                line.push_str(&format!(" = {value}"));
            }
        }
        Some(Presence::Null) => line.push_str(" = null"),
        Some(Presence::Absent) => line.push_str(" — absent"),
        None => {}
    }
    lines.push(line);
    if let Some(description) = &node.description {
        for text in description.lines() {
            lines.push(format!("{pad}    {text}"));
        }
    }
    if let Some(explanation) = &node.explanation {
        lines.push(format!("{pad}    hint: {explanation}"));
    }
    for annotation in &node.annotations {
        let source = match annotation.source {
            AnnotationSource::SchemaDefault => "default when absent (schema)",
            AnnotationSource::Example => "example",
        };
        lines.push(format!("{pad}    {source}: {}", annotation.value));
    }
    if let Some(alternatives) = &node.alternatives {
        let mut head = format!(
            "{pad}    {} of {}",
            if alternatives.combinator == "oneOf" {
                "exactly one"
            } else {
                "one or more"
            },
            alternatives
                .options
                .iter()
                .map(|o| o.label.clone())
                .collect::<Vec<_>>()
                .join(" | ")
        );
        if let Some(tag) = &alternatives.tag {
            head.push_str(&format!(" (by {tag})"));
        }
        if let Some(selected) = &alternatives.selected {
            head.push_str(&format!("; selected: {selected}"));
            if let Some(by) = alternatives.selected_by {
                head.push_str(match by {
                    ChoiceSource::Declared => " (chosen)",
                    ChoiceSource::Value => " (by the value)",
                    ChoiceSource::Path => " (by the path)",
                });
            }
        }
        if let Some(unresolved) = &alternatives.unresolved {
            head.push_str(&format!("; unresolved: {unresolved}"));
        }
        lines.push(head);
        for option in &alternatives.options {
            if let Some(node) = &option.node {
                lines.push(format!("{pad}    - {}:", option.label));
                node_lines(node, indent + 3, lines);
            } else if let Some(description) = &option.description {
                lines.push(format!(
                    "{pad}    - {}: {}",
                    option.label,
                    description.lines().next().unwrap_or_default()
                ));
            }
        }
    }
    if !node.missing_required.is_empty() {
        lines.push(format!(
            "{pad}    missing required: {}",
            node.missing_required.join(", ")
        ));
    }
    for field in &node.fields {
        node_lines(field, indent + 1, lines);
    }
    if let Some(element) = &node.element {
        lines.push(format!("{pad}  each element or entry:"));
        node_lines(element, indent + 2, lines);
    }
    for entry in &node.entries {
        node_lines(entry, indent + 1, lines);
    }
    if let Some(truncated) = &node.truncated {
        lines.push(format!("{pad}    … {truncated}"));
    }
}

/// `lines[offset..offset + limit]`, with a visible note of what was left out.
pub fn page(lines: Vec<String>, offset: usize, limit: Option<usize>) -> Vec<String> {
    let total = lines.len();
    let end = limit.map_or(total, |l| (offset + l).min(total));
    let start = offset.min(total);
    let mut shown: Vec<String> = lines[start..end].to_vec();
    if start > 0 || end < total {
        shown.push(format!(
            "… lines {}-{} of {total} shown; page with --offset and --limit",
            start + 1,
            end
        ));
    }
    shown
}
