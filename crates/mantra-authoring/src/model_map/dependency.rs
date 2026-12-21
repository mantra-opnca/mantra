//! The dependency profile of a model map (issue #334): which population parameters, random
//! effects and covariates each node's and relation's equation reads, as a second matrix whose
//! rows are those inputs and whose columns are the map's nodes and relations that read any.
//! A read is followed through individual parameters to its leaves, and every individual
//! parameter it passes through is kept as `via`; nothing is drawn as a flow.
//!
//! The same walk finds what an equation reads that is no node at all (a clock, a processed
//! value, a model event's switch, a mixture class): those become annotations on the node or
//! relation, in either profile.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use mantra_model::{Expression, ScientificModel};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{MapAnnotation, MapNode, MapRelation};
use crate::expression_text::Declarations;

/// What an input of the dependency matrix is. The order of the variants is the order of the
/// rows.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
    /// A population (fixed or residual) parameter, or a covariance cell an `omega` leaf reads.
    PopulationParameter,
    RandomEffect,
    Covariate,
}

impl InputRole {
    pub fn name(self) -> &'static str {
        match self {
            Self::PopulationParameter => "population_parameter",
            Self::RandomEffect => "random_effect",
            Self::Covariate => "covariate",
        }
    }

    /// The role a name spells, as [`InputRole::name`] writes it.
    pub fn parse(name: &str) -> Option<Self> {
        [
            Self::PopulationParameter,
            Self::RandomEffect,
            Self::Covariate,
        ]
        .into_iter()
        .find(|role| role.name() == name)
    }

    /// The prefix of an input's id.
    fn prefix(self) -> &'static str {
        match self {
            Self::PopulationParameter => "parameter",
            Self::RandomEffect => "random_effect",
            Self::Covariate => "covariate",
        }
    }

    /// The letter a rendering puts before an input's row.
    pub fn letter(self) -> char {
        match self {
            Self::PopulationParameter => 'P',
            Self::RandomEffect => 'R',
            Self::Covariate => 'C',
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DependencyInput {
    /// `<parameter|random_effect|covariate>:<model id>`, the identity.
    pub id: String,
    pub role: InputRole,
    pub label: String,
    /// What the ledger says of it: a parameter's role and unit, an effect's block and level, a
    /// covariate's declared imputation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DependencyRead {
    /// An input's id.
    pub input: String,
    /// The id of the node or relation whose equation reads it.
    pub consumer: String,
    /// The individual parameters the read passes through, sorted; empty for a direct read. A
    /// network call it passes through is one step, `network:<network>.<output>` (issue #56).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub via: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DependencyProfile {
    /// `row_input_to_column_consumer`.
    pub direction: String,
    /// The matrix's columns: ids of nodes and relations that read an input, in the structural
    /// matrix's order (each node, then the relations of its row).
    pub consumers: Vec<String>,
    /// The matrix's rows: population parameters in declared order, random effects in declared
    /// order, covariates by name. An input nothing reads is not listed.
    pub inputs: Vec<DependencyInput>,
    /// One per filled cell, in row-major order.
    pub reads: Vec<DependencyRead>,
}

/// Something a node or relation reads: a model id or an expression.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Root {
    Id(String),
    Expr(Value),
}

impl Root {
    pub(super) fn expression(expression: &Expression) -> Self {
        Self::Expr(serde_json::to_value(expression).expect("an expression serializes"))
    }
}

/// What one consumer reaches.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Reached {
    inputs: BTreeMap<(InputRole, String), BTreeSet<String>>,
    clocks: BTreeSet<String>,
    processed: BTreeSet<String>,
    switches: BTreeSet<String>,
    mixture: bool,
}

impl Reached {
    /// The facts of the reach that are no node of the map.
    pub(super) fn annotations(&self) -> Vec<MapAnnotation> {
        let mut out = Vec::new();
        let list = |set: &BTreeSet<String>| set.iter().cloned().collect::<Vec<_>>().join(", ");
        if !self.clocks.is_empty() {
            out.push(MapAnnotation {
                code: "reads_clock".to_string(),
                text: format!("its equation reads time: {}", list(&self.clocks)),
            });
        }
        if !self.processed.is_empty() {
            out.push(MapAnnotation {
                code: "reads_processed".to_string(),
                text: format!(
                    "its equation reads processed values: {}",
                    list(&self.processed)
                ),
            });
        }
        if !self.switches.is_empty() {
            out.push(MapAnnotation {
                code: "reads_model_event_switch".to_string(),
                text: format!(
                    "its equation switches where a model event is reached: {}",
                    list(&self.switches)
                ),
            });
        }
        if self.mixture {
            out.push(MapAnnotation {
                code: "reads_mixture_class".to_string(),
                text: "its equation reads the subject's mixture class".to_string(),
            });
        }
        out
    }
}

/// The walk from a consumer's roots to its leaves.
pub(super) struct Walk<'a> {
    individuals: BTreeMap<String, Value>,
    declarations: &'a Declarations,
    /// Per network call being followed, the inner definitions already visited.
    inner: RefCell<Vec<BTreeSet<String>>>,
}

const CLOCKS: [&str; 7] = [
    "time",
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
    "calendar",
    "phase",
];

impl<'a> Walk<'a> {
    pub(super) fn new(model: &ScientificModel, declarations: &'a Declarations) -> Self {
        let individuals = model
            .individual_parameters
            .iter()
            .map(|p| {
                (
                    p.id.0.clone(),
                    serde_json::to_value(&p.expression).expect("an expression serializes"),
                )
            })
            .collect();
        Self {
            individuals,
            declarations,
            inner: RefCell::new(Vec::new()),
        }
    }

    pub(super) fn reach(&self, roots: &[Root]) -> Reached {
        let mut out = Reached::default();
        let mut via = Vec::new();
        for root in roots {
            match root {
                Root::Expr(value) => self.visit(value, &mut via, &mut out),
                Root::Id(id) => self.id(id, &mut via, &mut out),
            }
        }
        out
    }

    fn id(&self, id: &str, via: &mut Vec<String>, out: &mut Reached) {
        if self.individuals.contains_key(id) {
            self.individual(id, via, out);
        } else if self.declarations.parameters.contains(id) {
            insert(out, InputRole::PopulationParameter, id, via);
        } else if self.declarations.random_effects.contains(id) {
            insert(out, InputRole::RandomEffect, id, via);
        } else if self.declarations.covariates.contains(id) {
            insert(out, InputRole::Covariate, id, via);
        }
    }

    /// Follows an individual parameter, recording it as a `via` step. A network call's synthetic
    /// output definition is one step, `network:<network>.<output>`, and the call's inner
    /// definitions (input coordinates, units) none: each is followed once per call.
    fn individual(&self, id: &str, via: &mut Vec<String>, out: &mut Reached) {
        let Some(expression) = self.individuals.get(id) else {
            return;
        };
        match network_step(id) {
            None => {
                if via.iter().any(|v| v == id) {
                    return;
                }
                via.push(id.to_string());
                self.visit(expression, via, out);
                via.pop();
            }
            Some(Some(step)) => {
                if via.contains(&step) {
                    return;
                }
                via.push(step);
                self.inner.borrow_mut().push(BTreeSet::new());
                self.visit(expression, via, out);
                self.inner.borrow_mut().pop();
                via.pop();
            }
            Some(None) => {
                let fresh = self
                    .inner
                    .borrow_mut()
                    .last_mut()
                    .is_none_or(|seen| seen.insert(id.to_string()));
                if fresh {
                    self.visit(expression, via, out);
                }
            }
        }
    }

    fn visit(&self, value: &Value, via: &mut Vec<String>, out: &mut Reached) {
        match value {
            Value::Object(map) => {
                let op = map.get("op").and_then(Value::as_str);
                let field = |name: &str| map.get(name).and_then(Value::as_str);
                match op {
                    Some("individual") => {
                        if let Some(id) = field("id") {
                            self.individual(id, via, out);
                        }
                        return;
                    }
                    Some("fixed" | "sigma") => {
                        if let Some(id) = field("id") {
                            insert(out, InputRole::PopulationParameter, id, via);
                        }
                    }
                    // A delayed read's parameter lag (issue #22) is a population parameter the
                    // derivative depends on.
                    Some("delayed") => {
                        let lag = map.get("lag");
                        if lag.and_then(|l| l.get("source")).and_then(Value::as_str)
                            == Some("fixed")
                        {
                            if let Some(id) = lag.and_then(|l| l.get("id")).and_then(Value::as_str)
                            {
                                insert(out, InputRole::PopulationParameter, id, via);
                            }
                        }
                    }
                    Some("random_effect") => {
                        if let Some(id) = field("id") {
                            insert(out, InputRole::RandomEffect, id, via);
                        }
                    }
                    Some(
                        "covariate" | "has_covariate_occurred" | "categorical_covariate_equals",
                    ) => {
                        if let Some(id) = field("id") {
                            insert(out, InputRole::Covariate, id, via);
                        }
                    }
                    Some("categorical_select" | "categorical_condition") => {
                        if let Some(id) = field("covariate") {
                            insert(out, InputRole::Covariate, id, via);
                        }
                    }
                    Some("omega") => {
                        if let (Some(row), Some(col)) = (field("row"), field("col")) {
                            let cell = format!("omega[{row},{col}]");
                            insert(out, InputRole::PopulationParameter, &cell, via);
                        }
                    }
                    Some("processed" | "has_processed") => {
                        if let Some(id) = field("id") {
                            out.processed.insert(id.to_string());
                        }
                    }
                    Some("model_event_reached") => {
                        if let Some(rule) = field("rule") {
                            out.switches.insert(rule.to_string());
                        }
                    }
                    Some("mixture_class_equals" | "mixture_select" | "mixture_condition") => {
                        out.mixture = true
                    }
                    Some(op) if CLOCKS.contains(&op) => {
                        out.clocks.insert(op.to_string());
                    }
                    _ => {}
                }
                for child in map.values() {
                    self.visit(child, via, out);
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.visit(item, via, out);
                }
            }
            _ => {}
        }
    }
}

/// Whether an individual parameter is a network call's synthetic definition (issue #56):
/// `None` for an authored one; `Some(Some(step))` for a call's output, the `via` step that names
/// it (`network:<network>.<output>`); `Some(None)` for an inner definition.
fn network_step(id: &str) -> Option<Option<String>> {
    if !mantra_model::networks::is_synthetic(&mantra_model::SemanticId(id.to_string())) {
        return None;
    }
    let parts: Vec<&str> = id.split("::").collect();
    Some(match parts.as_slice() {
        [_, network, _, "output", output] => Some(format!("network:{network}.{output}")),
        _ => None,
    })
}

fn insert(out: &mut Reached, role: InputRole, id: &str, via: &[String]) {
    out.inputs
        .entry((role, id.to_string()))
        .or_default()
        .extend(via.iter().cloned());
}

fn input_id(role: InputRole, id: &str) -> String {
    format!("{}:{id}", role.prefix())
}

/// The dependency matrix of a projected map.
pub(super) fn profile(
    model: &ScientificModel,
    nodes: &[MapNode],
    relations: &[MapRelation],
    reached: &BTreeMap<String, Reached>,
) -> DependencyProfile {
    let reads_any = |id: &str| reached.get(id).is_some_and(|r| !r.inputs.is_empty());
    let mut consumers = Vec::new();
    for node in nodes {
        if reads_any(&node.id) {
            consumers.push(node.id.clone());
        }
        for relation in relations.iter().filter(|r| r.source == node.id) {
            if reads_any(&relation.id) {
                consumers.push(relation.id.clone());
            }
        }
    }
    let read: BTreeSet<(InputRole, String)> = consumers
        .iter()
        .flat_map(|c| reached[c].inputs.keys().cloned())
        .collect();
    let model_json = serde_json::to_value(model).expect("a model serializes");
    let declared_parameters: Vec<String> =
        model.parameters.iter().map(|p| p.id.0.clone()).collect();
    let declared_effects: Vec<String> = model
        .random_effects
        .iter()
        .flat_map(|b| b.effects.iter().map(|e| e.0.clone()))
        .collect();
    let rank = |key: &(InputRole, String)| -> (InputRole, usize, String) {
        let position = match key.0 {
            InputRole::PopulationParameter => declared_parameters.iter().position(|p| *p == key.1),
            InputRole::RandomEffect => declared_effects.iter().position(|e| *e == key.1),
            InputRole::Covariate => None,
        };
        (key.0, position.unwrap_or(usize::MAX), key.1.clone())
    };
    let mut ordered: Vec<(InputRole, String)> = read.into_iter().collect();
    ordered.sort_by_key(|key| rank(key));
    let inputs: Vec<DependencyInput> = ordered
        .iter()
        .map(|(role, id)| DependencyInput {
            id: input_id(*role, id),
            role: *role,
            label: id.clone(),
            details: details(&model_json, *role, id),
        })
        .collect();
    let mut reads = Vec::new();
    for key in &ordered {
        for consumer in &consumers {
            if let Some(via) = reached[consumer].inputs.get(key) {
                reads.push(DependencyRead {
                    input: input_id(key.0, &key.1),
                    consumer: consumer.clone(),
                    via: via.iter().cloned().collect(),
                });
            }
        }
    }
    DependencyProfile {
        direction: "row_input_to_column_consumer".to_string(),
        consumers,
        inputs,
        reads,
    }
}

/// The consumers of `reads` in the structural matrix's order (each node, then the relations of its
/// row) and the reads in row-major order of the dependency matrix: the order [`profile`] gives,
/// for reads that were reassigned (a v1alpha1 input relation's, issue #334).
pub(super) fn reorder(
    nodes: &[MapNode],
    relations: &[MapRelation],
    inputs: Vec<DependencyInput>,
    mut reads: Vec<DependencyRead>,
) -> DependencyProfile {
    let reads_any = |id: &str| reads.iter().any(|r| r.consumer == id);
    let mut consumers = Vec::new();
    for node in nodes {
        if reads_any(&node.id) {
            consumers.push(node.id.clone());
        }
        for relation in relations.iter().filter(|r| r.source == node.id) {
            if reads_any(&relation.id) {
                consumers.push(relation.id.clone());
            }
        }
    }
    let rank = |read: &DependencyRead| {
        (
            inputs.iter().position(|i| i.id == read.input),
            consumers.iter().position(|c| *c == read.consumer),
        )
    };
    reads.sort_by_key(|r| rank(r));
    DependencyProfile {
        direction: "row_input_to_column_consumer".to_string(),
        consumers,
        inputs,
        reads,
    }
}

/// An input's ledger lines, read from the model's declarations.
fn details(model: &Value, role: InputRole, id: &str) -> Vec<String> {
    let mut out = Vec::new();
    match role {
        InputRole::PopulationParameter => {
            if let Some(parameter) = model["parameters"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|p| p["id"] == id)
            {
                if let Some(role) = parameter["role"].as_str() {
                    out.push(format!("role: {role}"));
                }
                if let Some(unit) = parameter["unit"]["symbol"].as_str() {
                    out.push(format!("unit: {unit}"));
                }
            } else if id.starts_with("omega[") {
                out.push("a covariance cell an `omega` leaf reads".to_string());
            }
        }
        InputRole::RandomEffect => {
            if let Some(block) = model["random_effects"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|b| {
                    b["effects"]
                        .as_array()
                        .is_some_and(|e| e.iter().any(|e| e == id))
                })
            {
                let level = match &block["level"] {
                    Value::Null => "subject".to_string(),
                    Value::String(level) => level.clone(),
                    Value::Object(fields) => fields
                        .keys()
                        .next()
                        .cloned()
                        .unwrap_or_else(|| "subject".to_string()),
                    other => other.to_string(),
                };
                out.push(format!(
                    "block: {}, level: {level}",
                    block["id"].as_str().unwrap_or("")
                ));
            }
        }
        InputRole::Covariate => {
            if let Some(declaration) = model["covariates"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|c| c["id"] == id)
            {
                out.push(format!(
                    "declared imputation: {}",
                    declaration["imputation"]
                ));
            }
        }
    }
    out
}
