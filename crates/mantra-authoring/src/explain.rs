//! What a construction of the grammar takes (issue #336): `mantra model explain`.
//!
//! The fields, their types, their finite alternatives and their documentation are read from the
//! grammar's own schema, which is generated from the types the compiler deserializes; which
//! declaration a string slot names is read from the table a rename classifies positions by. Two
//! things the grammar does not hold are maintained here, in `explain/notes.json`, and held to the
//! grammar by tests: what scale a residual parameter is on, and a minimal example of each kind
//! that compiles. Nothing is inferred from a name an author chose.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

use crate::expression_text::{FieldKind, NODES};
use crate::operations::TransformOperation;
use crate::rename::{reference_class, IdClass};
use crate::status::Finding;

/// What `explain` can be asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Topic {
    Component,
    Likelihood,
    Expression,
    Operation,
}

impl Topic {
    pub const ALL: [Topic; 4] = [
        Topic::Component,
        Topic::Likelihood,
        Topic::Expression,
        Topic::Operation,
    ];

    pub fn word(self) -> &'static str {
        match self {
            Topic::Component => "component",
            Topic::Likelihood => "likelihood",
            Topic::Expression => "expression",
            Topic::Operation => "operation",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.word() == word)
    }

    /// The field that tags a kind of this topic.
    fn tag(self) -> &'static str {
        match self {
            Topic::Expression => "op",
            _ => "kind",
        }
    }

    /// Where a value of this topic sits in a package, for the reference table.
    fn keys(self) -> &'static [&'static str] {
        match self {
            Topic::Component => &["scientific_model", "components"],
            Topic::Likelihood => &["scientific_model", "endpoints", "likelihood"],
            Topic::Expression | Topic::Operation => &[],
        }
    }
}

/// One field of a kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub name: String,
    pub required: bool,
    /// The JSON type, or the name of the definition it holds (`list of PeripheralCompartment`).
    #[serde(rename = "type")]
    pub kind: String,
    /// The finite alternatives, where the grammar has them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
    /// The definition the field holds, listed under `definitions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    /// The class of declaration a string here names (`individual`, `parameter`, `state`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<String>,
    /// What scale the parameter it names is on (`sd`, `variance`, `exponent`, ...), where that is
    /// part of the kind's definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    /// The unit the named parameter carries, by role (`endpoint`, `dimensionless`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_role: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

/// One alternative of a definition: the fields it takes, and the word that selects it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    /// The tagging field and its word (`mode = direct`), where the alternative has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<(String, String)>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub fields: Vec<Field>,
}

/// A minimal use of a kind that compiles: typed operations on a starting model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// The template the operations start from, or `empty` for `mantra model new` alone.
    pub base: String,
    pub operations: Vec<TransformOperation>,
    /// The same edit as commands, `MODEL` standing for the file, where dedicated leaves say it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<String>,
}

/// What one kind takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Explanation {
    pub topic: Topic,
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// What the kind computes, where the grammar's own documentation does not say it in one line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    pub fields: Vec<Field>,
    /// Every definition the fields hold, by name, each with its alternatives.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definitions: BTreeMap<String, Vec<Variant>>,
    /// How to write it: the command leaf and the typed operation.
    pub route: Route,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<Example>,
    /// For an expression node: how a call is written as text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syntax: Option<String>,
}

/// The commands and the typed operation that write a kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Route {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<String>,
}

/// The maintained notes: per topic and kind, what the schema cannot say.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Notes {
    #[serde(default)]
    pub component: BTreeMap<String, KindNotes>,
    #[serde(default)]
    pub likelihood: BTreeMap<String, KindNotes>,
    /// A spatial field (issue #22) by mesh kind: not a component kind, so no `explain` topic yet;
    /// its example is held to compiling by a test.
    #[serde(default)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub spatial_field: BTreeMap<String, KindNotes>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct KindNotes {
    #[serde(default)]
    pub definition: Option<String>,
    /// Field name to `{scale, unit_role}`.
    #[serde(default)]
    pub fields: BTreeMap<String, FieldNotes>,
    pub example: Example,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FieldNotes {
    #[serde(default)]
    pub scale: Option<String>,
    #[serde(default)]
    pub unit_role: Option<String>,
}

pub(crate) fn notes() -> Notes {
    serde_json::from_str(include_str!("explain/notes.json")).expect("explain/notes.json parses")
}

fn class_word(class: IdClass) -> &'static str {
    match class {
        IdClass::Parameter => "population_parameter",
        IdClass::RandomEffect => "random_effect",
        IdClass::Individual => "individual_parameter",
        IdClass::Block => "block",
        IdClass::State => "state",
        IdClass::Component => "component",
        IdClass::Endpoint => "endpoint",
        IdClass::Covariate => "covariate",
        IdClass::Output => "output",
        IdClass::Model => "model",
    }
}

/// The grammar's schema, read once: the model package's definitions and the operations'.
pub struct Grammar {
    package: Value,
    operations: Value,
}

impl Default for Grammar {
    fn default() -> Self {
        Self::new()
    }
}

impl Grammar {
    pub fn new() -> Self {
        Self {
            package: serde_json::to_value(schemars::schema_for!(mantra_model::ModelPackage))
                .expect("a schema serializes"),
            operations: serde_json::to_value(schemars::schema_for!(TransformOperation))
                .expect("a schema serializes"),
        }
    }

    fn root(&self, topic: Topic) -> &Value {
        match topic {
            Topic::Operation => &self.operations,
            _ => &self.package,
        }
    }

    /// The schema of the definition `name`.
    fn definition(&self, topic: Topic, name: &str) -> Option<&Value> {
        self.root(topic)["$defs"].get(name)
    }

    /// The alternatives of the topic's own definition.
    fn alternatives(&self, topic: Topic) -> Vec<&Value> {
        let schema = match topic {
            Topic::Component => self.definition(topic, "StructuralComponent"),
            Topic::Likelihood => self.definition(topic, "ObservationLikelihood"),
            Topic::Expression => self.definition(topic, "Expression"),
            Topic::Operation => Some(&self.operations),
        };
        schema.map(alternatives_of).unwrap_or_default()
    }

    /// The kinds of a topic, in the grammar's order.
    pub fn kinds(&self, topic: Topic) -> Vec<String> {
        if topic == Topic::Expression {
            return NODES.iter().map(|n| n.op.to_string()).collect();
        }
        self.alternatives(topic)
            .into_iter()
            .flat_map(|v| tag_words(v, topic.tag()))
            .collect()
    }

    fn variant(&self, topic: Topic, kind: &str) -> Option<&Value> {
        self.alternatives(topic)
            .into_iter()
            .find(|v| tag_words(v, topic.tag()).iter().any(|w| w == kind))
    }

    fn fields(&self, topic: Topic, variant: &Value, keys: &[&str], tag: &str) -> Vec<Field> {
        let required: BTreeSet<&str> = variant["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let mut fields: Vec<Field> = variant["properties"]
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(name, _)| name.as_str() != tag)
            .map(|(name, schema)| {
                let shape = shape_of(schema);
                let mut path: Vec<&str> = keys.to_vec();
                path.push(name);
                // A string slot names a declaration; a `{source: individual, id}` object names
                // one through its `id`, which the definition's own fields say.
                let references = (shape.holds_string && topic != Topic::Operation)
                    .then(|| reference_class(&path, None))
                    .flatten()
                    .map(|c| class_word(c).to_string());
                Field {
                    name: name.clone(),
                    required: required.contains(name.as_str()),
                    kind: shape.text,
                    choices: self.choices(topic, schema),
                    definition: shape.definition,
                    references,
                    scale: None,
                    unit_role: None,
                    description: description_of(schema),
                }
            })
            .collect();
        fields.sort_by(|a, b| b.required.cmp(&a.required).then(a.name.cmp(&b.name)));
        fields
    }

    /// The finite alternatives a field's schema allows: its own enumeration, or the
    /// enumeration of the definition it refers to.
    fn choices(&self, topic: Topic, schema: &Value) -> Vec<String> {
        fn collect(
            grammar: &Grammar,
            topic: Topic,
            schema: &Value,
            out: &mut Vec<String>,
            depth: u8,
        ) {
            if depth > 4 {
                return;
            }
            for word in schema["enum"].as_array().into_iter().flatten() {
                if let Some(word) = word.as_str() {
                    out.push(word.to_string());
                }
            }
            if let Some(word) = schema["const"].as_str() {
                out.push(word.to_string());
            }
            if let Some(name) = reference_of(schema) {
                if let Some(target) = grammar.definition(topic, &name) {
                    // Only a definition that is nothing but words is a list of choices.
                    if alternatives_of(target)
                        .iter()
                        .all(|v| v.get("properties").is_none())
                    {
                        collect(grammar, topic, target, out, depth + 1);
                    }
                }
            }
            for key in ["anyOf", "oneOf"] {
                for alternative in schema[key].as_array().into_iter().flatten() {
                    if alternative["type"] != "null" {
                        collect(grammar, topic, alternative, out, depth + 1);
                    }
                }
            }
        }
        let mut out = Vec::new();
        collect(self, topic, schema, &mut out, 0);
        out.dedup();
        out
    }

    /// The definitions `fields` hold, and the ones those hold, by name.
    fn definitions(
        &self,
        topic: Topic,
        fields: &[Field],
        keys: &[&str],
    ) -> BTreeMap<String, Vec<Variant>> {
        let mut out = BTreeMap::new();
        let mut pending: Vec<(String, Vec<String>)> = fields
            .iter()
            .filter_map(|f| {
                let mut path: Vec<String> = keys.iter().map(|k| k.to_string()).collect();
                path.push(f.name.clone());
                f.definition.clone().map(|d| (d, path))
            })
            .collect();
        while let Some((name, path)) = pending.pop() {
            // An expression is explained by its own topic; a unit is a UCUM symbol.
            if out.contains_key(&name) || name == "Expression" || name == "Unit" {
                continue;
            }
            let Some(schema) = self.definition(topic, &name) else {
                continue;
            };
            let path_refs: Vec<&str> = path.iter().map(String::as_str).collect();
            let mut variants = Vec::new();
            for alternative in alternatives_of(schema) {
                if alternative.get("properties").is_none() {
                    continue;
                }
                let tag = tag_of(alternative);
                let tag_field = tag.as_ref().map(|(f, _)| f.as_str()).unwrap_or("");
                let mut fields = self.fields(topic, alternative, &path_refs, tag_field);
                if let Some((field, word)) = &tag {
                    if field == "source" {
                        for f in fields.iter_mut().filter(|f| f.name == "id") {
                            let mut keyed = path_refs.clone();
                            keyed.push("id");
                            f.references = reference_class(&keyed, Some(word))
                                .map(|c| class_word(c).to_string());
                        }
                    }
                }
                for f in &fields {
                    if let Some(d) = &f.definition {
                        let mut next = path.clone();
                        next.push(f.name.clone());
                        pending.push((d.clone(), next));
                    }
                }
                variants.push(Variant {
                    tag,
                    description: description_of(alternative),
                    fields,
                });
            }
            if !variants.is_empty() {
                out.insert(name, variants);
            }
        }
        out
    }

    /// What `kind` of `topic` takes, or `None` where the grammar has no such kind.
    pub fn explain(&self, topic: Topic, kind: &str) -> Option<Explanation> {
        if topic == Topic::Expression {
            return explain_node(kind);
        }
        let variant = self.variant(topic, kind)?;
        let keys = topic.keys();
        let mut fields = self.fields(topic, variant, keys, topic.tag());
        if topic == Topic::Component {
            fields.retain(|f| f.name != "id");
        }
        let notes = notes();
        let kind_notes = match topic {
            Topic::Component => notes.component.get(kind),
            Topic::Likelihood => notes.likelihood.get(kind),
            _ => None,
        };
        if let Some(kind_notes) = kind_notes {
            for field in &mut fields {
                if let Some(n) = kind_notes.fields.get(&field.name) {
                    field.scale = n.scale.clone();
                    field.unit_role = n.unit_role.clone();
                }
            }
        }
        let definitions = self.definitions(topic, &fields, keys);
        Some(Explanation {
            topic,
            kind: kind.to_string(),
            description: description_of(variant),
            definition: kind_notes.and_then(|n| n.definition.clone()),
            route: route(topic, kind),
            example: kind_notes.map(|n| n.example.clone()),
            fields,
            definitions,
            syntax: None,
        })
    }

    /// What is wrong with `value` as a `topic` construction, field by field: an unknown kind, a
    /// missing required field, a field the kind does not take, a word outside a finite list.
    /// Empty where this reading finds nothing (the grammar's own refusal then stands alone).
    pub fn diagnose(&self, topic: Topic, value: &Value, path: &str) -> Vec<Finding> {
        let tag = topic.tag();
        let finding = |code: &str,
                       at: String,
                       message: String,
                       found: Option<Value>,
                       allowed: Vec<String>,
                       repair: Option<String>| Finding {
            code: code.into(),
            path: at,
            message,
            found,
            allowed,
            repair,
            operation: None,
        };
        let explain = |kind: &str| format!("mantra model explain {} {kind}", topic.word());
        let Some(kind) = value.get(tag).and_then(Value::as_str) else {
            return vec![finding(
                "missing_field",
                format!("{path}.{tag}"),
                format!("a {} names its `{tag}`", topic.word()),
                None,
                self.kinds(topic),
                Some(format!("mantra model explain {}", topic.word())),
            )];
        };
        let Some(variant) = self.variant(topic, kind) else {
            return vec![finding(
                "invalid_choice",
                format!("{path}.{tag}"),
                format!("`{kind}` is no {} kind", topic.word()),
                Some(json!(kind)),
                self.kinds(topic),
                Some(format!("mantra model explain {}", topic.word())),
            )];
        };
        let fields = self.fields(topic, variant, topic.keys(), tag);
        let mut out = Vec::new();
        for field in fields.iter().filter(|f| f.required) {
            if value.get(&field.name).is_none() {
                out.push(finding(
                    "missing_field",
                    format!("{path}.{}", field.name),
                    format!(
                        "`{kind}` requires `{}` ({}{})",
                        field.name,
                        field.kind,
                        field
                            .references
                            .as_ref()
                            .map(|r| format!(", the id of a declared {r}"))
                            .unwrap_or_default()
                    ),
                    None,
                    field.choices.clone(),
                    Some(explain(kind)),
                ));
            }
        }
        for (name, given) in value.as_object().into_iter().flatten() {
            if name == tag {
                continue;
            }
            let Some(field) = fields.iter().find(|f| &f.name == name) else {
                out.push(finding(
                    "unknown_field",
                    format!("{path}.{name}"),
                    format!("`{kind}` takes no `{name}`"),
                    Some(given.clone()),
                    fields.iter().map(|f| f.name.clone()).collect(),
                    Some(explain(kind)),
                ));
                continue;
            };
            if let Some(word) = given.as_str() {
                if !field.choices.is_empty() && !field.choices.iter().any(|c| c == word) {
                    out.push(finding(
                        "invalid_choice",
                        format!("{path}.{name}"),
                        format!("`{word}` is not allowed for `{name}` of `{kind}`"),
                        Some(given.clone()),
                        field.choices.clone(),
                        Some(explain(kind)),
                    ));
                }
            }
        }
        out
    }
}

/// The findings as the lines of a refusal.
pub fn refusal(findings: &[Finding]) -> String {
    let mut out = String::new();
    for f in findings {
        out.push_str(&format!("\n  {}: {}", f.path, f.message));
        if let Some(found) = &f.found {
            out.push_str(&format!("; found {found}"));
        }
        if !f.allowed.is_empty() {
            out.push_str(&format!("; allowed: {}", f.allowed.join(", ")));
        }
        if let Some(repair) = &f.repair {
            out.push_str(&format!("; see `{repair}`"));
        }
    }
    out
}

fn route(topic: Topic, kind: &str) -> Route {
    let m = crate::status::MODEL_PLACEHOLDER;
    match topic {
        Topic::Component => Route {
            commands: vec![format!(
                "mantra model add-component {m} {kind} ID --set FIELD=VALUE"
            )],
            operations: vec!["set_component".into()],
        },
        Topic::Likelihood => Route {
            commands: vec![
                format!(
                    "mantra model add-endpoint {m} ID --component COMPONENT --prediction \
                     PREDICTION --likelihood '{kind}(FIELD = VALUE, ...)'"
                ),
                format!(
                    "mantra model set-residual-error {m} ENDPOINT --likelihood \
                     '{kind}(FIELD = VALUE, ...)'"
                ),
            ],
            operations: vec!["add_endpoint".into(), "set_residual_error".into()],
        },
        Topic::Expression => Route {
            commands: vec![
                format!("mantra model add-individual {m} ID --unit UNIT --expression TEXT"),
                format!("mantra model set-expression {m} ID --expression TEXT"),
            ],
            operations: vec!["add_individual".into(), "set_expression".into()],
        },
        Topic::Operation => Route {
            commands: dedicated_leaf(kind, m)
                .into_iter()
                .chain([format!("mantra model apply {m} --op JSON")])
                .collect(),
            operations: vec![kind.to_string()],
        },
    }
}

/// The `mantra model` leaf that builds an operation, where one does (issue #396): its usage for
/// the declarations issue #396 added a leaf for, its help for the others. `set_initial`,
/// `add_peripheral`, `add_iov_lumped` and `set_covariance`'s cell by correlation are reached
/// through `apply --op` or a macro, so they name none here.
fn dedicated_leaf(operation: &str, m: &str) -> Option<String> {
    let usage = match operation {
        "add_output" => format!("mantra model add-output {m} ID --expression TEXT --unit UNIT"),
        "remove_output" => format!("mantra model remove-output {m} ID"),
        "add_hidden_chain" => format!("mantra model add-hidden-chain {m} --chain TEXT"),
        "remove_hidden_chain" => format!("mantra model remove-hidden-chain {m} ID"),
        "add_model_event_rule" => format!("mantra model add-model-event {m} --rule TEXT"),
        "remove_model_event_rule" => format!("mantra model remove-model-event {m} ID"),
        "add_model_event_register" => {
            format!("mantra model add-model-event-register {m} ID --initial X")
        }
        "remove_model_event_register" => {
            format!("mantra model remove-model-event-register {m} ID")
        }
        "add_input" => format!("mantra model add-input {m} ID --covariate COVARIATE --unit UNIT"),
        "remove_input" => format!("mantra model remove-input {m} ID"),
        "set_block_structure" => {
            format!("mantra model set-block-structure {m} BLOCK --group E1,E2 --group E3")
        }
        "set_covariate_imputation" => {
            format!("mantra model set-imputation {m} COVARIATE step_forward")
        }
        "set_block_level" => format!(
            "mantra model set-level {m} BLOCK occasion --trigger dose --sharing independent \
             --before-first-boundary reject"
        ),
        "add_occasion_effect" => format!(
            "mantra model add-occasion-effect {m} EFFECT INDIVIDUAL --block BLOCK --variance \
             VARIANCE --trigger dose --sharing independent --before-first-boundary reject"
        ),
        "add_iov_lumped" => format!(
            "mantra model add-iov-lumped {m} ID INDIVIDUAL --block BLOCK --variance VARIANCE \
             --max-groups N --trigger dose --sharing independent --before-first-boundary reject"
        ),
        other => {
            let leaf = match other {
                "json_patch" => "patch",
                "add_parameter" => "add-parameter",
                "set_parameter" => "set-parameter",
                "remove_parameter" => "remove-parameter",
                "add_random_effect" => "add-effect",
                "remove_random_effect" => "remove-effect",
                "set_covariance" => "set-covariance",
                "set_residual_error" => "set-residual-error",
                "add_covariate_effect" => "add-covariate-effect",
                "add_covariate_term" => "add-covariate-term",
                "add_individual" => "add-individual",
                "set_expression" => "set-expression",
                "remove_individual" => "remove-individual",
                "set_component" => "add-component",
                "add_endpoint" => "add-endpoint",
                "remove_endpoint" => "remove-endpoint",
                "rename" => "rename",
                "set_dose_value" => "set-dose-value",
                "add_trajectory" => "add-trajectory",
                "relate_parameters" => "relate",
                "remove_relation" => "remove-relation",
                "add_population_mixture" => "add-mixture",
                "remove_population_mixture" => "remove-mixture",
                "add_network" => "add-network",
                "apply_network" => "apply-network",
                _ => return None,
            };
            format!("mantra model {leaf} --help")
        }
    };
    Some(usage)
}

fn explain_node(op: &str) -> Option<Explanation> {
    let node = NODES.iter().find(|n| n.op == op)?;
    let word = |kind: FieldKind| match kind {
        FieldKind::Expression => "expression",
        FieldKind::Expressions => "list of expressions",
        FieldKind::Scalar => "number, word or list of those",
        FieldKind::Unit => "unit symbol",
        FieldKind::Anchor => "anchor call",
        FieldKind::Select => "selection word or position",
        FieldKind::Smoothing => "window(width=, unit=)",
        FieldKind::Lag => "number or population parameter",
    };
    let fields: Vec<Field> = node
        .fields
        .iter()
        .map(|(name, kind)| Field {
            name: name.to_string(),
            required: node.positional.contains(name),
            kind: word(*kind).to_string(),
            choices: Vec::new(),
            definition: None,
            references: None,
            scale: None,
            unit_role: None,
            description: String::new(),
        })
        .collect();
    let mut arguments: Vec<String> = node.positional.iter().map(|p| p.to_string()).collect();
    arguments.extend(
        node.fields
            .iter()
            .filter(|(name, _)| !node.positional.contains(name))
            .map(|(name, _)| format!("{name}=...")),
    );
    Some(Explanation {
        topic: Topic::Expression,
        kind: op.to_string(),
        description: String::new(),
        definition: None,
        fields,
        definitions: BTreeMap::new(),
        route: route(Topic::Expression, op),
        example: None,
        syntax: Some(if arguments.is_empty() {
            op.to_string()
        } else {
            format!("{op}({})", arguments.join(", "))
        }),
    })
}

fn alternatives_of(schema: &Value) -> Vec<&Value> {
    for key in ["oneOf", "anyOf"] {
        if let Some(list) = schema[key].as_array() {
            return list.iter().collect();
        }
    }
    vec![schema]
}

/// The words a tagged alternative is selected by (one `const`, or an `enum` of several).
fn tag_words(variant: &Value, tag: &str) -> Vec<String> {
    let schema = &variant["properties"][tag];
    if let Some(word) = schema["const"].as_str() {
        return vec![word.to_string()];
    }
    schema["enum"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w.as_str().map(String::from))
        .collect()
}

/// The field of an alternative that holds one fixed word, and the word.
fn tag_of(variant: &Value) -> Option<(String, String)> {
    variant["properties"]
        .as_object()?
        .iter()
        .find_map(|(k, v)| {
            v["const"]
                .as_str()
                .map(|word| (k.clone(), word.to_string()))
        })
}

fn description_of(schema: &Value) -> String {
    schema["description"]
        .as_str()
        .map(|d| d.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

fn reference_of(schema: &Value) -> Option<String> {
    schema["$ref"]
        .as_str()
        .and_then(|r| r.rsplit('/').next())
        .map(String::from)
}

struct Shape {
    text: String,
    definition: Option<String>,
    holds_string: bool,
}

fn shape_of(schema: &Value) -> Shape {
    if let Some(name) = reference_of(schema) {
        return Shape {
            text: name.clone(),
            definition: Some(name),
            holds_string: false,
        };
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(list) = schema[key].as_array() {
            let inner: Vec<Shape> = list
                .iter()
                .filter(|s| s["type"] != "null")
                .map(shape_of)
                .collect();
            if let [one] = inner.as_slice() {
                return Shape {
                    text: one.text.clone(),
                    definition: one.definition.clone(),
                    holds_string: one.holds_string,
                };
            }
            return Shape {
                text: inner
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" or "),
                definition: inner.iter().find_map(|s| s.definition.clone()),
                holds_string: inner.iter().any(|s| s.holds_string),
            };
        }
    }
    let type_word = |t: &Value| -> Vec<String> {
        match t {
            Value::String(s) => vec![s.clone()],
            Value::Array(items) => items
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| *s != "null")
                .map(String::from)
                .collect(),
            _ => Vec::new(),
        }
    };
    let types = type_word(&schema["type"]);
    if types.iter().any(|t| t == "array") {
        let item = shape_of(&schema["items"]);
        return Shape {
            text: format!("list of {}", item.text),
            definition: item.definition,
            holds_string: item.holds_string,
        };
    }
    if schema.get("const").is_some() || schema.get("enum").is_some() {
        return Shape {
            text: "word".into(),
            definition: None,
            holds_string: false,
        };
    }
    let text = if types.is_empty() {
        "value".to_string()
    } else {
        types.join(" or ")
    };
    Shape {
        holds_string: types.iter().any(|t| t == "string"),
        text,
        definition: None,
    }
}

/// The listing `mantra model kinds` prints: each component kind's required and optional fields.
pub fn component_fields(grammar: &Grammar) -> Vec<(String, Vec<String>, Vec<String>)> {
    grammar
        .kinds(Topic::Component)
        .into_iter()
        .filter_map(|kind| {
            let explanation = grammar.explain(Topic::Component, &kind)?;
            let names = |required: bool| -> Vec<String> {
                explanation
                    .fields
                    .iter()
                    .filter(|f| f.required == required)
                    .map(|f| f.name.clone())
                    .collect()
            };
            Some((kind, names(true), names(false)))
        })
        .collect()
}

/// The text form of an explanation.
pub fn render(e: &Explanation) -> String {
    use std::fmt::Write as _;
    let mut out = format!("{} {}\n", e.topic.word(), e.kind);
    // The grammar's documentation runs to paragraphs; the text view shows its first sentence
    // and the JSON view all of it.
    if let Some(first) = e.description.split(". ").next().filter(|s| !s.is_empty()) {
        let _ = writeln!(out, "  {}", first.trim_end_matches('.'));
    }
    if let Some(definition) = &e.definition {
        let _ = writeln!(out, "  definition: {definition}");
    }
    if let Some(syntax) = &e.syntax {
        let _ = writeln!(out, "  syntax: {syntax}");
    }
    let line = |f: &Field| -> String {
        let mut line = format!(
            "    {}{}: {}",
            f.name,
            if f.required { "" } else { " (optional)" },
            f.kind
        );
        if let Some(r) = &f.references {
            let _ = write!(line, ", names a declared {}", r.replace('_', " "));
        }
        if let Some(s) = &f.scale {
            let _ = write!(line, ", scale: {s}");
        }
        if let Some(u) = &f.unit_role {
            let _ = write!(line, ", unit: {u}");
        }
        if !f.choices.is_empty() {
            let _ = write!(line, " [{}]", f.choices.join(" | "));
        }
        line
    };
    if !e.fields.is_empty() {
        out.push_str("  fields:\n");
        for f in &e.fields {
            let _ = writeln!(out, "{}", line(f));
        }
    }
    for (name, variants) in &e.definitions {
        let _ = writeln!(out, "  {name}:");
        for v in variants {
            if let Some((field, word)) = &v.tag {
                let _ = writeln!(out, "   {field} = {word}");
            }
            for f in &v.fields {
                let _ = writeln!(out, " {}", line(f));
            }
        }
    }
    out.push_str("  written by:\n");
    for command in &e.route.commands {
        let _ = writeln!(out, "    {command}");
    }
    if let Some(example) = &e.example {
        let _ = writeln!(out, "  example (from `{}`):", example.base);
        for command in &example.commands {
            let _ = writeln!(out, "    {command}");
        }
        if example.commands.is_empty() {
            let ops = serde_json::to_string(&example.operations).unwrap_or_default();
            let _ = writeln!(
                out,
                "    mantra model apply {} --op '{ops}'",
                crate::status::MODEL_PLACEHOLDER
            );
        }
    }
    out
}

/// The kinds of a topic as a document.
pub fn listing(grammar: &Grammar, topic: Topic) -> Value {
    let kinds: Vec<Value> = grammar
        .kinds(topic)
        .into_iter()
        .map(|kind| {
            let description = grammar
                .explain(topic, &kind)
                .map(|e| e.syntax.unwrap_or(e.description))
                .unwrap_or_default();
            let mut entry = Map::new();
            entry.insert("kind".into(), json!(kind));
            entry.insert("summary".into(), json!(description));
            Value::Object(entry)
        })
        .collect();
    json!({"topic": topic.word(), "kinds": kinds})
}

#[cfg(test)]
mod tests;
