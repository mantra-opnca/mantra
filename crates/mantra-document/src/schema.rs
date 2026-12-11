//! The schema graph: one registered Draft 2020-12 schema, read as it was generated.
//!
//! Nothing here flattens the schema. A `$ref` is followed by its full pointer within the one
//! document (offline; a reference outside it is an unresolved reference, named), and its sibling
//! keywords still apply. Validation is the `jsonschema` crate's over the original composed schema,
//! with one addition: an integer `format` schemars writes (`uint8`, `int32`, ...) names a range that
//! the crate does not assert, so the validation copy states that range as `minimum`/`maximum`.
//! Navigation by instance pointer chooses an alternative of a `oneOf`/`anyOf` only where the
//! author chose it or exactly one alternative is compatible with the value present; anything else
//! is reported as ambiguous or unresolved, never decided by order.

use crate::diagnostic::{Diagnostic, Layer};
use crate::pointer;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

/// Keywords the service reads to explain, navigate and build. A schema using another keyword is
/// still validated in full; it is refused for building by name, with the keyword's pointer.
pub const AUTHORING_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "$defs",
    "$ref",
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "type",
    "const",
    "enum",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "properties",
    "required",
    "additionalProperties",
    "patternProperties",
    "unevaluatedProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "oneOf",
    "anyOf",
    "allOf",
];

/// Formats the service knows: the integer formats with the range each names, and the floating
/// formats, which add nothing a JSON number does not already hold.
pub fn format_range(format: &str) -> Option<(Value, Value)> {
    Some(match format {
        "int8" => (json!(i8::MIN), json!(i8::MAX)),
        "int16" => (json!(i16::MIN), json!(i16::MAX)),
        "int32" => (json!(i32::MIN), json!(i32::MAX)),
        "int64" | "int" => (json!(i64::MIN), json!(i64::MAX)),
        "uint8" => (json!(0), json!(u8::MAX)),
        "uint16" => (json!(0), json!(u16::MAX)),
        "uint32" => (json!(0), json!(u32::MAX)),
        "uint64" | "uint" => (json!(0), json!(u64::MAX)),
        _ => return None,
    })
}

pub fn known_format(format: &str) -> bool {
    format_range(format).is_some() || matches!(format, "double" | "float")
}

/// One alternative of a union, with the name an author chooses it by.
#[derive(Debug, Clone, PartialEq)]
pub struct Alternative {
    pub label: String,
    pub pointer: String,
    pub description: Option<String>,
}

/// Which union keyword a node carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combinator {
    OneOf,
    AnyOf,
}

impl Combinator {
    pub fn keyword(self) -> &'static str {
        match self {
            Combinator::OneOf => "oneOf",
            Combinator::AnyOf => "anyOf",
        }
    }
}

/// What an object node allows beyond its declared properties.
#[derive(Debug, Clone, PartialEq)]
pub enum Additional {
    Any,
    Forbidden,
    Schema(String),
}

/// One declared property.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    pub name: String,
    pub pointer: String,
    pub required: bool,
}

/// The keywords of one schema node with its `$ref` chain followed: a reference's target first,
/// the node's own keywords over it, and `allOf` members' properties merged (an instance must meet
/// every member, so every member's properties apply; the validator checks the members whole).
#[derive(Debug, Clone, Default)]
pub struct Facets {
    /// The node's pointer and every pointer its references and `allOf` members led to.
    pub pointers: Vec<String>,
    pub title: Option<String>,
    pub description: Option<String>,
    pub types: Option<BTreeSet<String>>,
    pub constant: Option<Value>,
    pub enumeration: Option<Vec<Value>>,
    pub format: Option<String>,
    pub default: Option<Value>,
    pub examples: Vec<Value>,
    pub bounds: Vec<(String, Value)>,
    pub properties: Vec<Property>,
    pub additional: Option<Additional>,
    pub pattern_properties: Vec<(String, String)>,
    pub prefix_items: Vec<String>,
    pub items: Option<Additional>,
    pub min_items: Option<u64>,
    pub max_items: Option<u64>,
    pub unique_items: bool,
    pub union: Option<(Combinator, Vec<String>)>,
}

impl Facets {
    pub fn pointer(&self) -> &str {
        self.pointers.first().map_or("", String::as_str)
    }

    /// Whether the node admits `kind` (`object`, `array`, `string`, ...). A node with no `type`
    /// admits every kind its other keywords do not rule out.
    pub fn admits(&self, kind: &str) -> bool {
        match &self.types {
            None => true,
            Some(types) => types.contains(kind) || (kind == "integer" && types.contains("number")),
        }
    }

    pub fn nullable(&self) -> bool {
        self.types.as_ref().is_some_and(|t| t.contains("null"))
    }

    pub fn is_object(&self) -> bool {
        self.types.as_ref().is_some_and(|t| t.contains("object"))
            || !self.properties.is_empty()
            || self.additional.is_some()
    }

    pub fn is_array(&self) -> bool {
        self.types.as_ref().is_some_and(|t| t.contains("array"))
            || self.items.is_some()
            || !self.prefix_items.is_empty()
    }

    pub fn property(&self, name: &str) -> Option<&Property> {
        self.properties.iter().find(|p| p.name == name)
    }

    /// A one-word name for the node's type.
    pub fn type_name(&self) -> String {
        if let Some(constant) = &self.constant {
            return format!("const {constant}");
        }
        if self.union.is_some() {
            return "choice".into();
        }
        match &self.types {
            Some(types) => types.iter().cloned().collect::<Vec<_>>().join(" or "),
            None if self.is_object() => "object".into(),
            None if self.is_array() => "array".into(),
            None => "any".into(),
        }
    }
}

/// A navigation that could not be completed, named.
#[derive(Debug, Clone, PartialEq)]
pub enum LocateError {
    /// The union at `instance_pointer` needs an explicit choice among `candidates`.
    Unresolved {
        instance_pointer: String,
        schema_pointer: String,
        candidates: Vec<String>,
    },
    /// The schema does not allow `token` below `instance_pointer`.
    NotAllowed {
        instance_pointer: String,
        schema_pointer: String,
        message: String,
    },
    /// A reference that does not resolve in the document.
    Reference {
        schema_pointer: String,
        target: String,
    },
}

impl LocateError {
    pub fn diagnostic(&self, layer: Layer) -> Diagnostic {
        match self {
            LocateError::Unresolved {
                instance_pointer,
                schema_pointer,
                candidates,
            } => Diagnostic::error(
                "choice_unresolved",
                layer,
                instance_pointer,
                format!("a choice is needed here, one of: {}", candidates.join(", ")),
            )
            .with_schema_pointer(schema_pointer.clone())
            .with_repair(format!(
                "mantra document choose DRAFT '{instance_pointer}' ALTERNATIVE"
            )),
            LocateError::NotAllowed {
                instance_pointer,
                schema_pointer,
                message,
            } => Diagnostic::error("not_allowed", layer, instance_pointer, message.clone())
                .with_schema_pointer(schema_pointer.clone()),
            LocateError::Reference {
                schema_pointer,
                target,
            } => Diagnostic::error(
                "unresolved_reference",
                layer,
                "",
                format!("the reference {target:?} does not resolve within the schema"),
            )
            .with_schema_pointer(schema_pointer.clone()),
        }
    }
}

/// A use of a keyword the service cannot build with, at its schema pointer.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Unsupported {
    pub keyword: String,
    pub pointer: String,
}

/// The registered schema and what is derived from it.
pub struct SchemaGraph {
    root: Value,
    ranged: Value,
    validator: Result<jsonschema::Validator, String>,
    subvalidators: Mutex<HashMap<String, Arc<jsonschema::Validator>>>,
}

impl std::fmt::Debug for SchemaGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchemaGraph")
            .field("id", &self.root.get("$id"))
            .finish()
    }
}

impl SchemaGraph {
    pub fn new(root: Value) -> Self {
        let ranged = with_format_ranges(&root);
        let validator = compile(&ranged);
        Self {
            root,
            ranged,
            validator,
            subvalidators: Mutex::new(HashMap::new()),
        }
    }

    pub fn root(&self) -> &Value {
        &self.root
    }

    /// The node at a schema pointer.
    pub fn node(&self, schema_pointer: &str) -> Option<&Value> {
        let tokens = pointer::parse(schema_pointer).ok()?;
        pointer::get(&self.root, &tokens)
    }

    fn reference_target(&self, from: &str, reference: &str) -> Result<String, LocateError> {
        let fail = || LocateError::Reference {
            schema_pointer: from.into(),
            target: reference.into(),
        };
        let target = reference.strip_prefix('#').ok_or_else(fail)?;
        // A fragment is percent-encoded in a URI; schemars never encodes, but decode `%25` etc.
        let target = percent_decode(target);
        if self.node(&target).is_none() {
            return Err(fail());
        }
        Ok(target)
    }

    /// The facets of the node at `schema_pointer`.
    pub fn facets(&self, schema_pointer: &str) -> Result<Facets, LocateError> {
        let mut facets = Facets::default();
        let mut stack = Vec::new();
        self.gather(schema_pointer, &mut facets, &mut stack)?;
        Ok(facets)
    }

    fn gather(
        &self,
        schema_pointer: &str,
        facets: &mut Facets,
        stack: &mut Vec<String>,
    ) -> Result<(), LocateError> {
        if stack.iter().any(|p| p == schema_pointer) {
            // A reference cycle with no keyword between: nothing more to gather.
            return Ok(());
        }
        stack.push(schema_pointer.into());
        facets.pointers.push(schema_pointer.into());
        let node = self
            .node(schema_pointer)
            .ok_or_else(|| LocateError::Reference {
                schema_pointer: schema_pointer.into(),
                target: schema_pointer.into(),
            })?
            .clone();
        let Some(object) = node.as_object() else {
            // A boolean schema: `true` admits everything, `false` nothing.
            if node == Value::Bool(false) {
                facets.types = Some(BTreeSet::new());
            }
            stack.pop();
            return Ok(());
        };
        if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
            let target = self.reference_target(schema_pointer, reference)?;
            self.gather(&target, facets, stack)?;
        }
        if let Some(members) = object.get("allOf").and_then(Value::as_array) {
            for index in 0..members.len() {
                self.gather(&format!("{schema_pointer}/allOf/{index}"), facets, stack)?;
            }
        }
        let text = |key: &str| object.get(key).and_then(Value::as_str).map(String::from);
        if let Some(title) = text("title") {
            facets.title = Some(title);
        }
        if let Some(description) = text("description") {
            facets.description = Some(description);
        }
        if let Some(types) = object.get("type") {
            let set: BTreeSet<String> = match types {
                Value::String(one) => [one.clone()].into(),
                Value::Array(many) => many
                    .iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect(),
                _ => BTreeSet::new(),
            };
            facets.types = Some(match facets.types.take() {
                Some(existing) => existing.intersection(&set).cloned().collect(),
                None => set,
            });
        }
        if let Some(constant) = object.get("const") {
            facets.constant = Some(constant.clone());
        }
        if let Some(values) = object.get("enum").and_then(Value::as_array) {
            facets.enumeration = Some(values.clone());
        }
        if let Some(format) = text("format") {
            facets.format = Some(format);
        }
        if let Some(default) = object.get("default") {
            facets.default = Some(default.clone());
        }
        if let Some(examples) = object.get("examples").and_then(Value::as_array) {
            facets.examples.extend(examples.iter().cloned());
        }
        for bound in [
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
            "minLength",
            "maxLength",
            "pattern",
        ] {
            if let Some(value) = object.get(bound) {
                facets.bounds.push((bound.into(), value.clone()));
            }
        }
        let required: Vec<String> = object
            .get("required")
            .and_then(Value::as_array)
            .map(|r| {
                r.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        if let Some(properties) = object.get("properties").and_then(Value::as_object) {
            // Required properties in the order the schema requires them, then the rest by name.
            let mut ordered: Vec<&String> = required
                .iter()
                .filter(|name| properties.contains_key(*name))
                .collect();
            ordered.extend(properties.keys().filter(|name| !required.contains(name)));
            for name in ordered {
                let property = Property {
                    name: name.clone(),
                    pointer: format!("{schema_pointer}/properties/{}", pointer::escape(name)),
                    required: required.contains(name),
                };
                match facets.properties.iter_mut().find(|p| p.name == *name) {
                    Some(existing) => existing.required |= property.required,
                    None => facets.properties.push(property),
                }
            }
        }
        for name in &required {
            if let Some(existing) = facets.properties.iter_mut().find(|p| p.name == *name) {
                existing.required = true;
            }
        }
        if let Some(additional) = object
            .get("additionalProperties")
            .or_else(|| object.get("unevaluatedProperties"))
        {
            let keyword = if object.contains_key("additionalProperties") {
                "additionalProperties"
            } else {
                "unevaluatedProperties"
            };
            facets.additional = Some(match additional {
                Value::Bool(false) => Additional::Forbidden,
                Value::Bool(true) => Additional::Any,
                _ => Additional::Schema(format!("{schema_pointer}/{keyword}")),
            });
        }
        if let Some(patterns) = object.get("patternProperties").and_then(Value::as_object) {
            for pattern in patterns.keys() {
                facets.pattern_properties.push((
                    pattern.clone(),
                    format!(
                        "{schema_pointer}/patternProperties/{}",
                        pointer::escape(pattern)
                    ),
                ));
            }
        }
        if let Some(prefix) = object.get("prefixItems").and_then(Value::as_array) {
            facets.prefix_items = (0..prefix.len())
                .map(|i| format!("{schema_pointer}/prefixItems/{i}"))
                .collect();
        }
        if let Some(items) = object.get("items") {
            facets.items = Some(match items {
                Value::Bool(false) => Additional::Forbidden,
                Value::Bool(true) => Additional::Any,
                _ => Additional::Schema(format!("{schema_pointer}/items")),
            });
        }
        if let Some(n) = object.get("minItems").and_then(Value::as_u64) {
            facets.min_items = Some(n);
        }
        if let Some(n) = object.get("maxItems").and_then(Value::as_u64) {
            facets.max_items = Some(n);
        }
        if object.get("uniqueItems") == Some(&Value::Bool(true)) {
            facets.unique_items = true;
        }
        for combinator in [Combinator::OneOf, Combinator::AnyOf] {
            if let Some(alternatives) = object.get(combinator.keyword()).and_then(Value::as_array) {
                facets.union = Some((
                    combinator,
                    (0..alternatives.len())
                        .map(|i| format!("{schema_pointer}/{}/{i}", combinator.keyword()))
                        .collect(),
                ));
            }
        }
        stack.pop();
        Ok(())
    }

    /// The alternatives of a union node, each with the name an author chooses it by: the value of
    /// the tag property every object alternative fixes by `const`, an external tag's key, a
    /// constant's value, `null`, the definition a reference names, or the type. Duplicate names
    /// are told apart by their position (`name#2`).
    pub fn alternatives(&self, union: &[String]) -> Vec<Alternative> {
        let resolved: Vec<Facets> = union
            .iter()
            .map(|p| self.facets(p).unwrap_or_default())
            .collect();
        let tag = common_tag_of(self, &resolved);
        let mut labels: Vec<String> = union
            .iter()
            .zip(&resolved)
            .enumerate()
            .map(|(index, (pointer, facets))| {
                self.label_of(pointer, facets, tag.as_deref())
                    .unwrap_or_else(|| format!("alternative {}", index + 1))
            })
            .collect();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for label in &labels {
            *counts.entry(label.clone()).or_default() += 1;
        }
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        for label in &mut labels {
            if counts[label.as_str()] > 1 {
                let n = seen.entry(label.clone()).or_default();
                *n += 1;
                *label = format!("{label}#{n}");
            }
        }
        union
            .iter()
            .zip(labels)
            .zip(resolved)
            .map(|((pointer, label), facets)| Alternative {
                label,
                pointer: pointer.clone(),
                description: facets.description.or(facets.title),
            })
            .collect()
    }

    /// The alternatives of a union with every nested union at the same place (`Option<oneOf>`)
    /// replaced by its own: what an author can choose there.
    pub fn leaf_alternatives(&self, union: &[String]) -> Vec<Alternative> {
        let mut out = Vec::new();
        for alternative in self.alternatives(union) {
            match self.facets(&alternative.pointer).ok().and_then(|f| f.union) {
                Some((_, inner)) => out.extend(self.leaf_alternatives(&inner)),
                None => out.push(alternative),
            }
        }
        out
    }

    /// The labels of the alternatives below a node, nested unions followed.
    fn leaf_labels(&self, schema_pointer: &str) -> Vec<String> {
        match self.facets(schema_pointer).ok().and_then(|f| f.union) {
            Some((_, inner)) => self
                .leaf_alternatives(&inner)
                .into_iter()
                .map(|a| a.label)
                .collect(),
            None => Vec::new(),
        }
    }

    /// The tag property a union's object alternatives share, if any.
    pub fn tag_of(&self, union: &[String]) -> Option<String> {
        let resolved: Vec<Facets> = union
            .iter()
            .map(|p| self.facets(p).unwrap_or_default())
            .collect();
        common_tag_of(self, &resolved)
    }

    fn label_of(&self, pointer: &str, facets: &Facets, tag: Option<&str>) -> Option<String> {
        if let Some(tag) = tag {
            if let Some(value) = facets
                .property(tag)
                .and_then(|p| self.facets(&p.pointer).ok())
                .and_then(|f| f.constant)
            {
                return Some(scalar_text(&value));
            }
        }
        if let Some(constant) = &facets.constant {
            return Some(scalar_text(constant));
        }
        if facets.properties.len() == 1
            && facets.properties[0].required
            && facets.additional == Some(Additional::Forbidden)
        {
            return Some(facets.properties[0].name.clone());
        }
        if facets
            .types
            .as_ref()
            .is_some_and(|t| t.len() == 1 && t.contains("null"))
        {
            return Some("null".into());
        }
        if let Some(reference) = self
            .node(pointer)
            .and_then(|n| n.get("$ref"))
            .and_then(Value::as_str)
        {
            if let Some(name) = reference.rsplit('/').next() {
                return Some(pointer::parse(&format!("/{name}")).ok()?.remove(0));
            }
        }
        if let Some(title) = &facets.title {
            return Some(title.clone());
        }
        facets
            .types
            .as_ref()
            .filter(|t| !t.is_empty())
            .map(|t| t.iter().cloned().collect::<Vec<_>>().join("_or_"))
    }

    /// Whether `value` (which may be incomplete) can still become an instance of the node at
    /// `schema_pointer`: its type is admitted, its constants and tags agree, and no property it has
    /// is forbidden. A scalar is checked against the node whole.
    pub fn compatible(&self, schema_pointer: &str, value: &Value) -> bool {
        let Ok(facets) = self.facets(schema_pointer) else {
            return false;
        };
        if let Some((_, union)) = &facets.union {
            if !union.iter().any(|alt| self.compatible(alt, value)) {
                return false;
            }
        }
        if !facets.admits(json_type(value)) {
            return false;
        }
        if let Some(constant) = &facets.constant {
            if constant != value {
                return false;
            }
        }
        if let Some(values) = &facets.enumeration {
            if !values.contains(value) {
                return false;
            }
        }
        match value {
            Value::Object(map) => map.iter().all(|(key, child)| {
                // Every field must fit where it goes, at any depth; a value may still be
                // incomplete (a required field missing), which a check reports, not this.
                match self.child_schema(&facets, key) {
                    Some(ChildSchema::Declared(pointer)) => self.compatible(&pointer, child),
                    Some(ChildSchema::Any) => true,
                    None => false,
                }
            }),
            Value::Array(items) => items.iter().enumerate().all(|(index, item)| {
                match self.item_schema(&facets, index) {
                    Some(ChildSchema::Declared(pointer)) => self.compatible(&pointer, item),
                    Some(ChildSchema::Any) => true,
                    None => false,
                }
            }),
            _ => self.valid_at(schema_pointer, value),
        }
    }

    /// Where the schema puts property `key` of an object node.
    pub fn child_schema(&self, facets: &Facets, key: &str) -> Option<ChildSchema> {
        if let Some(property) = facets.property(key) {
            return Some(ChildSchema::Declared(property.pointer.clone()));
        }
        for (pattern, pointer) in &facets.pattern_properties {
            if Regex::new(pattern).is_ok_and(|re| re.is_match(key)) {
                return Some(ChildSchema::Declared(pointer.clone()));
            }
        }
        match &facets.additional {
            Some(Additional::Forbidden) => None,
            Some(Additional::Schema(pointer)) => Some(ChildSchema::Declared(pointer.clone())),
            Some(Additional::Any) | None => Some(ChildSchema::Any),
        }
    }

    /// Where the schema puts element `index` of an array node.
    pub fn item_schema(&self, facets: &Facets, index: usize) -> Option<ChildSchema> {
        if let Some(pointer) = facets.prefix_items.get(index) {
            return Some(ChildSchema::Declared(pointer.clone()));
        }
        match &facets.items {
            Some(Additional::Forbidden) => None,
            Some(Additional::Schema(pointer)) => Some(ChildSchema::Declared(pointer.clone())),
            Some(Additional::Any) | None => Some(ChildSchema::Any),
        }
    }

    /// Whether `value` is valid against the node at `schema_pointer`, under the whole schema's
    /// definitions.
    pub fn valid_at(&self, schema_pointer: &str, value: &Value) -> bool {
        self.errors_at(schema_pointer, value)
            .is_ok_and(|errors| errors.is_empty())
    }

    /// The validation errors of `value` against the node at `schema_pointer`, as
    /// `(instance pointer, schema pointer, message, code)`.
    pub fn errors_at(
        &self,
        schema_pointer: &str,
        value: &Value,
    ) -> Result<Vec<ValidationFinding>, String> {
        if schema_pointer.is_empty() {
            return self.errors(value);
        }
        if let Some(validator) = self
            .subvalidators
            .lock()
            .map_err(|e| e.to_string())?
            .get(schema_pointer)
        {
            return Ok(findings(validator, value));
        }
        let root = self
            .ranged
            .as_object()
            .ok_or("the schema root is not an object")?;
        let target = pointer::parse(schema_pointer)
            .ok()
            .and_then(|tokens| pointer::get(&self.ranged, &tokens).cloned())
            .ok_or_else(|| format!("no schema node at {schema_pointer}"))?;
        // The node at the root of a document that keeps the definitions, so its `#/$defs/...`
        // references still resolve.
        let mut composed = Map::new();
        for key in ["$schema", "$defs"] {
            if let Some(value) = root.get(key) {
                composed.insert(key.into(), value.clone());
            }
        }
        match target {
            Value::Object(node) => {
                for (key, value) in node {
                    if key != "$defs" {
                        composed.insert(key, value);
                    }
                }
            }
            other => {
                composed.insert("allOf".into(), Value::Array(vec![other]));
            }
        }
        let validator = Arc::new(compile(&Value::Object(composed))?);
        let found = findings(&validator, value);
        self.subvalidators
            .lock()
            .map_err(|e| e.to_string())?
            .insert(schema_pointer.to_string(), validator);
        Ok(found)
    }

    /// The validation errors of a whole document.
    pub fn errors(&self, value: &Value) -> Result<Vec<ValidationFinding>, String> {
        let validator = self.validator.as_ref().map_err(Clone::clone)?;
        Ok(findings(validator, value))
    }

    /// The facets that apply at `instance_pointer` of `instance`. Each union on the way is
    /// resolved by the author's choice in `choices` (keyed by instance pointer), else by the one
    /// alternative compatible with the value there, else by the one alternative that admits the
    /// next step; otherwise the navigation stops, unresolved.
    pub fn locate(
        &self,
        instance: &Value,
        instance_pointer: &str,
        choices: &BTreeMap<String, String>,
    ) -> Result<Located, LocateError> {
        self.locate_in(Some(instance), instance_pointer, choices)
    }

    /// As `locate`, with no document: unions are resolved by choice or by the path alone.
    pub fn locate_schema(
        &self,
        instance_pointer: &str,
        choices: &BTreeMap<String, String>,
    ) -> Result<Located, LocateError> {
        self.locate_in(None, instance_pointer, choices)
    }

    fn locate_in(
        &self,
        instance: Option<&Value>,
        instance_pointer: &str,
        choices: &BTreeMap<String, String>,
    ) -> Result<Located, LocateError> {
        let tokens = pointer::parse(instance_pointer).map_err(|e| LocateError::NotAllowed {
            instance_pointer: instance_pointer.into(),
            schema_pointer: String::new(),
            message: e.to_string(),
        })?;
        let mut schema_pointer = String::new();
        let mut here = String::new();
        let mut value = instance;
        let mut through = Vec::new();
        for (depth, token) in tokens.iter().enumerate() {
            let facets = self.settle(
                &schema_pointer,
                value,
                &here,
                choices,
                Some(token),
                &mut through,
            )?;
            let next_value = value.and_then(|v| match v {
                Value::Object(map) => map.get(token),
                Value::Array(items) => pointer::array_index(token, items.len(), false)
                    .ok()
                    .and_then(|i| items.get(i)),
                _ => None,
            });
            let as_array = match value {
                Some(Value::Array(_)) => true,
                Some(Value::Object(_)) => false,
                _ => facets.is_array() && !facets.is_object(),
            };
            let child = if as_array {
                let index = match value {
                    Some(Value::Array(items)) => pointer::array_index(token, items.len(), true),
                    _ => pointer::array_index(token, usize::MAX, true),
                }
                .map_err(|e| LocateError::NotAllowed {
                    instance_pointer: here.clone(),
                    schema_pointer: facets.pointer().into(),
                    message: e.message,
                })?;
                self.item_schema(&facets, index)
            } else {
                self.child_schema(&facets, token)
            };
            let next_here = pointer::child(&here, token);
            match child {
                Some(ChildSchema::Declared(pointer)) => schema_pointer = pointer,
                Some(ChildSchema::Any) => {
                    return Ok(Located {
                        instance_pointer: instance_pointer.into(),
                        facets: None,
                        through,
                        free_from: Some(pointer::join(&tokens[..=depth])),
                    })
                }
                None => {
                    let allowed: Vec<String> =
                        facets.properties.iter().map(|p| p.name.clone()).collect();
                    return Err(LocateError::NotAllowed {
                        instance_pointer: next_here,
                        schema_pointer: facets.pointer().into(),
                        message: if as_array {
                            "the array allows no element here".into()
                        } else {
                            format!(
                                "{token:?} is not a field here; the fields are: {}",
                                if allowed.is_empty() {
                                    "(none)".to_string()
                                } else {
                                    allowed.join(", ")
                                }
                            )
                        },
                    });
                }
            }
            here = next_here;
            value = next_value;
        }
        let facets = self.settle(&schema_pointer, value, &here, choices, None, &mut through)?;
        Ok(Located {
            instance_pointer: instance_pointer.into(),
            facets: Some(facets),
            through,
            free_from: None,
        })
    }

    /// The facets at a schema node with every union on it resolved for the value there.
    fn settle(
        &self,
        schema_pointer: &str,
        value: Option<&Value>,
        instance_pointer: &str,
        choices: &BTreeMap<String, String>,
        next: Option<&String>,
        through: &mut Vec<Choice>,
    ) -> Result<Facets, LocateError> {
        let mut facets = self.facets(schema_pointer)?;
        let mut guard = 0;
        while let Some((combinator, union)) = facets.union.clone() {
            guard += 1;
            if guard > 64 {
                break;
            }
            let alternatives = self.alternatives(&union);
            let chosen = if let Some(label) = choices.get(instance_pointer) {
                // The label of a direct alternative, or of one inside a nested union at the same
                // place (`Option<oneOf>`), which selects the alternative holding it.
                let found = alternatives
                    .iter()
                    .find(|a| &a.label == label)
                    .or_else(|| {
                        alternatives
                            .iter()
                            .find(|a| self.leaf_labels(&a.pointer).contains(label))
                    })
                    .cloned();
                match found {
                    Some(alt) => (alt, ChoiceSource::Declared),
                    None => {
                        // A recorded choice for an outer union at the same pointer; try inner.
                        match self.decide(&alternatives, value, next) {
                            Some(found) => found,
                            None => {
                                return Err(LocateError::Unresolved {
                                    instance_pointer: instance_pointer.into(),
                                    schema_pointer: facets.pointer().into(),
                                    candidates: self
                                        .leaf_alternatives(&union)
                                        .into_iter()
                                        .map(|a| a.label)
                                        .collect(),
                                })
                            }
                        }
                    }
                }
            } else {
                match self.decide(&alternatives, value, next) {
                    Some(found) => found,
                    None => {
                        return Err(LocateError::Unresolved {
                            instance_pointer: instance_pointer.into(),
                            schema_pointer: facets.pointer().into(),
                            candidates: self
                                .leaf_alternatives(&union)
                                .into_iter()
                                .map(|a| a.label)
                                .collect(),
                        })
                    }
                }
            };
            through.push(Choice {
                instance_pointer: instance_pointer.into(),
                schema_pointer: facets.pointer().into(),
                combinator,
                label: chosen.0.label.clone(),
                source: chosen.1,
            });
            // The union node's own keywords (description, shared properties) stay; the chosen
            // alternative's are gathered over them.
            let mut inner = self.facets(&chosen.0.pointer)?;
            if inner.description.is_none() {
                inner.description = facets.description.clone();
            }
            let mut pointers = facets.pointers.clone();
            pointers.append(&mut inner.pointers);
            inner.pointers = pointers;
            if inner.types.is_none() {
                inner.types = facets.types.clone();
            }
            for property in &facets.properties {
                if inner.property(&property.name).is_none() {
                    inner.properties.push(property.clone());
                }
            }
            facets = inner;
        }
        Ok(facets)
    }

    fn decide(
        &self,
        alternatives: &[Alternative],
        value: Option<&Value>,
        next: Option<&String>,
    ) -> Option<(Alternative, ChoiceSource)> {
        if let Some(value) = value {
            let fitting: Vec<&Alternative> = alternatives
                .iter()
                .filter(|a| self.compatible(&a.pointer, value))
                .collect();
            if fitting.len() == 1 {
                return Some((fitting[0].clone(), ChoiceSource::Value));
            }
            if fitting.len() > 1 {
                // Several are compatible with what is there: the next step may still decide.
                if let Some(token) = next {
                    let admitting: Vec<&&Alternative> = fitting
                        .iter()
                        .filter(|a| self.admits_child(&a.pointer, Some(value), token))
                        .collect();
                    if admitting.len() == 1 {
                        return Some(((*admitting[0]).clone(), ChoiceSource::Path));
                    }
                }
                return None;
            }
            return None;
        }
        let token = next?;
        let admitting: Vec<&Alternative> = alternatives
            .iter()
            .filter(|a| self.admits_child(&a.pointer, None, token))
            .collect();
        (admitting.len() == 1).then(|| (admitting[0].clone(), ChoiceSource::Path))
    }

    fn admits_child(&self, schema_pointer: &str, value: Option<&Value>, token: &str) -> bool {
        let Ok(facets) = self.facets(schema_pointer) else {
            return false;
        };
        if let Some((_, union)) = &facets.union {
            return union.iter().any(|alt| self.admits_child(alt, value, token));
        }
        let as_array = match value {
            Some(Value::Array(_)) => true,
            Some(Value::Object(_)) => false,
            _ => facets.is_array() && !facets.is_object(),
        };
        if as_array {
            pointer::array_index(token, usize::MAX, true)
                .ok()
                .is_some_and(|i| self.item_schema(&facets, i).is_some())
        } else if facets.is_object() || facets.admits("object") && facets.types.is_some() {
            matches!(
                self.child_schema(&facets, token),
                Some(ChildSchema::Declared(_))
            ) || (facets.additional.is_none() && facets.properties.is_empty())
        } else {
            false
        }
    }

    /// Every keyword the schema uses outside the authoring vocabulary, or a format it does not
    /// know, with its pointer.
    pub fn unsupported(&self) -> Vec<Unsupported> {
        let mut found = BTreeSet::new();
        walk_keywords(&self.root, "", &mut |pointer, keyword, value| {
            if !AUTHORING_KEYWORDS.contains(&keyword) {
                found.insert(Unsupported {
                    keyword: keyword.into(),
                    pointer: pointer.into(),
                });
            } else if keyword == "format" {
                if let Some(format) = value.as_str().filter(|f| !known_format(f)) {
                    found.insert(Unsupported {
                        keyword: format!("format:{format}"),
                        pointer: pointer.into(),
                    });
                }
            } else if keyword == "$ref" {
                if let Some(reference) = value.as_str() {
                    let target = reference.strip_prefix('#').map(percent_decode);
                    let resolves = target.as_ref().is_some_and(|t| self.node(t).is_some());
                    if !resolves {
                        found.insert(Unsupported {
                            keyword: format!("$ref:{reference}"),
                            pointer: pointer.into(),
                        });
                    }
                }
            }
        });
        found.into_iter().collect()
    }

    /// The count of each keyword the schema uses.
    pub fn keyword_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        walk_keywords(&self.root, "", &mut |_, keyword, value| {
            *counts.entry(keyword.to_string()).or_default() += 1;
            if keyword == "format" {
                if let Some(format) = value.as_str() {
                    *counts.entry(format!("format:{format}")).or_default() += 1;
                }
            }
        });
        counts
    }

    /// Every property node reachable from the root through properties, items, unions and
    /// references (each definition visited once), with whether it carries a description.
    pub fn described_properties(&self) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        let mut visited = BTreeSet::new();
        self.collect_properties("", "", &mut visited, &mut out);
        out
    }

    fn collect_properties(
        &self,
        schema_pointer: &str,
        instance_pointer: &str,
        visited: &mut BTreeSet<String>,
        out: &mut Vec<(String, bool)>,
    ) {
        if !visited.insert(schema_pointer.to_string()) {
            return;
        }
        let Ok(facets) = self.facets(schema_pointer) else {
            return;
        };
        for property in &facets.properties {
            let child = pointer::child(instance_pointer, &property.name);
            let described = self
                .node(&property.pointer)
                .and_then(|n| n.get("description"))
                .is_some()
                || self
                    .facets(&property.pointer)
                    .is_ok_and(|f| f.description.is_some() || f.constant.is_some());
            out.push((child.clone(), described));
            self.collect_properties(&property.pointer, &child, visited, out);
        }
        if let Some(Additional::Schema(pointer)) = &facets.additional {
            self.collect_properties(pointer, &format!("{instance_pointer}/*"), visited, out);
        }
        if let Some(Additional::Schema(pointer)) = &facets.items {
            self.collect_properties(pointer, &format!("{instance_pointer}/*"), visited, out);
        }
        for (index, pointer) in facets.prefix_items.iter().enumerate() {
            self.collect_properties(
                pointer,
                &format!("{instance_pointer}/{index}"),
                visited,
                out,
            );
        }
        if let Some((_, union)) = &facets.union {
            for alternative in union {
                self.collect_properties(alternative, instance_pointer, visited, out);
            }
        }
    }
}

/// Where a child lives in the schema.
#[derive(Debug, Clone, PartialEq)]
pub enum ChildSchema {
    Declared(String),
    /// Anything is allowed and nothing is declared about it.
    Any,
}

/// How a union on a navigation was resolved.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceSource {
    /// The author chose it (`mantra document choose`).
    Declared,
    /// Exactly one alternative is compatible with the value present.
    Value,
    /// Exactly one alternative admits the field or element addressed.
    Path,
}

/// One union resolved on the way to a pointer.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub instance_pointer: String,
    pub schema_pointer: String,
    pub combinator: Combinator,
    pub label: String,
    pub source: ChoiceSource,
}

/// The result of navigating to an instance pointer.
#[derive(Debug, Clone)]
pub struct Located {
    pub instance_pointer: String,
    /// The facets that apply there, or `None` where the schema declares nothing (`free_from`).
    pub facets: Option<Facets>,
    pub through: Vec<Choice>,
    /// The first pointer below which the schema allows anything and declares nothing.
    pub free_from: Option<String>,
}

/// One validation error.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationFinding {
    pub instance_pointer: String,
    pub schema_pointer: String,
    pub code: &'static str,
    pub message: String,
}

fn compile(schema: &Value) -> Result<jsonschema::Validator, String> {
    jsonschema::options()
        .with_draft(jsonschema::Draft::Draft202012)
        .build(schema)
        .map_err(|e| e.to_string())
}

fn findings(validator: &jsonschema::Validator, value: &Value) -> Vec<ValidationFinding> {
    validator
        .iter_errors(value)
        .map(|error| ValidationFinding {
            instance_pointer: error.instance_path().as_str().to_string(),
            schema_pointer: error.schema_path().as_str().to_string(),
            code: code_of(error.kind()),
            message: error.masked().to_string(),
        })
        .collect()
}

fn code_of(kind: &jsonschema::error::ValidationErrorKind) -> &'static str {
    use jsonschema::error::ValidationErrorKind as K;
    match kind {
        K::AdditionalItems { .. } => "schema_additional_items",
        K::AdditionalProperties { .. } => "schema_unknown_field",
        K::AnyOf { .. } => "schema_any_of",
        K::Constant { .. } => "schema_const",
        K::Enum { .. } => "schema_enum",
        K::ExclusiveMaximum { .. } | K::Maximum { .. } => "schema_maximum",
        K::ExclusiveMinimum { .. } | K::Minimum { .. } => "schema_minimum",
        K::FalseSchema => "schema_false",
        K::Format { .. } => "schema_format",
        K::MaxItems { .. } => "schema_max_items",
        K::MinItems { .. } => "schema_min_items",
        K::MaxLength { .. } => "schema_max_length",
        K::MinLength { .. } => "schema_min_length",
        K::MultipleOf { .. } => "schema_multiple_of",
        K::OneOfMultipleValid { .. } => "schema_one_of_ambiguous",
        K::OneOfNotValid { .. } => "schema_one_of",
        K::Pattern { .. } => "schema_pattern",
        K::Required { .. } => "schema_required",
        K::Type { .. } => "schema_type",
        K::UnevaluatedProperties { .. } => "schema_unknown_field",
        K::UniqueItems => "schema_unique_items",
        _ => "schema_constraint",
    }
}

/// The schema with every integer `format`'s range stated as `minimum`/`maximum` (the tighter of
/// what is written and what the format names).
pub fn with_format_ranges(schema: &Value) -> Value {
    let mut copy = schema.clone();
    add_ranges(&mut copy);
    copy
}

fn add_ranges(node: &mut Value) {
    match node {
        Value::Object(map) => {
            if let Some((low, high)) = map
                .get("format")
                .and_then(Value::as_str)
                .and_then(format_range)
            {
                tighten(map, "minimum", low, |new, old| new > old);
                tighten(map, "maximum", high, |new, old| new < old);
            }
            for value in map.values_mut() {
                add_ranges(value);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(add_ranges),
        _ => {}
    }
}

fn tighten(map: &mut Map<String, Value>, key: &str, bound: Value, tighter: fn(f64, f64) -> bool) {
    match map.get(key).and_then(Value::as_f64) {
        Some(existing) if !tighter(bound.as_f64().unwrap_or(existing), existing) => {}
        _ => {
            map.insert(key.into(), bound);
        }
    }
}

fn common_tag_of(graph: &SchemaGraph, resolved: &[Facets]) -> Option<String> {
    let objects: Vec<&Facets> = resolved
        .iter()
        .filter(|f| !f.properties.is_empty())
        .collect();
    if objects.len() < 2 {
        return objects.first().and_then(|f| {
            f.properties
                .iter()
                .find(|p| {
                    p.required
                        && p.name == "kind"
                        && graph.facets(&p.pointer).is_ok_and(|t| t.constant.is_some())
                })
                .map(|p| p.name.clone())
        });
    }
    let first = objects[0];
    let candidates: Vec<&Property> = first.properties.iter().filter(|p| p.required).collect();
    // Prefer `kind`, then any property every object alternative requires.
    let mut ordered = candidates.clone();
    ordered.sort_by_key(|p| p.name != "kind");
    ordered
        .into_iter()
        .find(|candidate| {
            objects.iter().all(|f| {
                f.property(&candidate.name).is_some_and(|p| {
                    p.required
                        && graph
                            .facets(&p.pointer)
                            .is_ok_and(|tag| tag.constant.is_some())
                })
            })
        })
        .map(|p| p.name.clone())
}

pub fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The JSON type of a value as a schema names it (`integer` for a whole number).
pub fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(byte) = u8::from_str_radix(&text[i + 1..i + 3], 16) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Calls `visit(pointer, keyword, value)` for every keyword of every schema node.
fn walk_keywords(node: &Value, pointer: &str, visit: &mut dyn FnMut(&str, &str, &Value)) {
    let Some(map) = node.as_object() else {
        return;
    };
    for (keyword, value) in map {
        visit(pointer, keyword, value);
        let here = format!("{pointer}/{}", pointer::escape(keyword));
        match keyword.as_str() {
            "properties" | "$defs" | "patternProperties" | "dependentSchemas" | "definitions" => {
                if let Some(children) = value.as_object() {
                    for (name, child) in children {
                        walk_keywords(child, &pointer::child(&here, name), visit);
                    }
                }
            }
            "items"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "unevaluatedItems"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contains"
            | "propertyNames" => walk_keywords(value, &here, visit),
            "oneOf" | "anyOf" | "allOf" | "prefixItems" => {
                if let Some(children) = value.as_array() {
                    for (index, child) in children.iter().enumerate() {
                        walk_keywords(child, &format!("{here}/{index}"), visit);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> SchemaGraph {
        SchemaGraph::new(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "required": ["schema_version", "binning", "count"],
            "properties": {
                "schema_version": {"const": "x/v1"},
                "count": {"type": "integer", "format": "uint8", "minimum": 0},
                "binning": {"$ref": "#/$defs/Binning", "description": "how"},
                "label": {"type": ["string", "null"]},
                "loose": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                "tree": {"$ref": "#/$defs/Tree"},
                "map": {"type": "object", "additionalProperties": {"type": "integer"}}
            },
            "$defs": {
                "Binning": {"oneOf": [
                    {"type": "object", "additionalProperties": false, "required": ["kind", "edges"],
                     "properties": {"kind": {"const": "edges", "type": "string"},
                                    "edges": {"type": "array", "items": {"type": "number"}}}},
                    {"type": "object", "additionalProperties": false, "required": ["kind", "bins"],
                     "properties": {"kind": {"const": "equal_count", "type": "string"},
                                    "bins": {"type": "integer"}}}
                ]},
                "Tree": {"type": "object", "additionalProperties": false,
                         "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}}
            }
        }))
    }

    #[test]
    fn integer_formats_are_validated_as_their_range() {
        let g = graph();
        let doc = json!({"schema_version": "x/v1", "count": 256, "binning": {"kind": "equal_count", "bins": 3}});
        let errors = g.errors(&doc).unwrap();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].instance_pointer, "/count");
        assert_eq!(errors[0].code, "schema_maximum");
    }

    #[test]
    fn a_tagged_union_is_named_by_its_tag_and_resolved_by_the_value() {
        let g = graph();
        let facets = g.facets("/properties/binning").unwrap();
        let (combinator, union) = facets.union.clone().unwrap();
        assert_eq!(combinator, Combinator::OneOf);
        let labels: Vec<String> = g
            .alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(labels, vec!["edges", "equal_count"]);
        assert_eq!(facets.description.as_deref(), Some("how"));
        let doc = json!({"binning": {"kind": "equal_count"}});
        let located = g.locate(&doc, "/binning/bins", &BTreeMap::new()).unwrap();
        assert_eq!(located.through[0].label, "equal_count");
        assert_eq!(located.through[0].source, ChoiceSource::Value);
        // Nothing there yet: the field name decides, since only one alternative has it.
        let located = g
            .locate(&json!({}), "/binning/edges/0", &BTreeMap::new())
            .unwrap();
        assert_eq!(located.through[0].source, ChoiceSource::Path);
        // A field both alternatives have does not decide.
        let err = g
            .locate(&json!({}), "/binning/kind", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, LocateError::Unresolved { .. }));
    }

    #[test]
    fn overlapping_untagged_alternatives_stay_unresolved_until_chosen() {
        let g = graph();
        let facets = g.facets("/properties/loose").unwrap();
        let (_, union) = facets.union.unwrap();
        let labels: Vec<String> = g
            .alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(labels, vec!["string", "number"]);
        let located = g
            .locate(&json!({"loose": "07"}), "/loose", &BTreeMap::new())
            .unwrap();
        assert_eq!(located.through[0].label, "string");
        let err = g
            .locate(&json!({}), "/loose", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, LocateError::Unresolved { .. }));
        let choices = BTreeMap::from([("/loose".to_string(), "number".to_string())]);
        let located = g.locate(&json!({}), "/loose", &choices).unwrap();
        assert_eq!(located.through[0].source, ChoiceSource::Declared);
    }

    #[test]
    fn recursion_is_followed_lazily_and_unknown_fields_are_named() {
        let g = graph();
        let located = g
            .locate(&json!({}), "/tree/children/0/children/3", &BTreeMap::new())
            .unwrap();
        assert!(located.facets.unwrap().property("children").is_some());
        let err = g.locate(&json!({}), "/nope", &BTreeMap::new()).unwrap_err();
        match err {
            LocateError::NotAllowed { message, .. } => assert!(message.contains("binning")),
            other => panic!("{other:?}"),
        }
        let located = g
            .locate(&json!({}), "/map/any~1key", &BTreeMap::new())
            .unwrap();
        assert!(located.facets.unwrap().admits("integer"));
    }

    #[test]
    fn subtree_validation_uses_the_whole_schemas_definitions() {
        let g = graph();
        assert!(g.valid_at(
            "/properties/binning",
            &json!({"kind": "edges", "edges": [1.0]})
        ));
        assert!(!g.valid_at("/properties/binning", &json!({"kind": "edges", "bins": 2})));
        assert!(g.unsupported().is_empty());
        let odd = SchemaGraph::new(json!({"not": {"type": "string"}, "format": "uuid"}));
        let names: Vec<String> = odd.unsupported().into_iter().map(|u| u.keyword).collect();
        assert_eq!(names, vec!["format:uuid", "not"]);
    }

    fn kinds_schema() -> SchemaGraph {
        SchemaGraph::new(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "required": ["req"],
            "properties": {
                "req": {},
                "tuple": {"type": "array", "prefixItems": [{}], "items": false},
                "any": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "c": {"const": 1},
                "e": {"enum": [1]},
                "max": {"maximum": 1},
                "xmax": {"exclusiveMaximum": 1},
                "min": {"minimum": 1},
                "xmin": {"exclusiveMinimum": 1},
                "f": false,
                "maxi": {"maxItems": 1},
                "mini": {"minItems": 2},
                "maxl": {"maxLength": 1},
                "minl": {"minLength": 2},
                "mult": {"multipleOf": 2},
                "one2": {"oneOf": [{"type": "integer"}, {"type": "number"}]},
                "one0": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
                "pat": {"pattern": "^a"},
                "t": {"type": "string"},
                "u": {"uniqueItems": true},
                "uneval": {"type": "object", "unevaluatedProperties": false},
                "nott": {"not": {}}
            }
        }))
    }

    #[test]
    fn each_validation_error_carries_the_code_of_its_kind() {
        let g = kinds_schema();
        let doc = json!({"extra": 1, "tuple": [1, 2], "any": true, "c": 2, "e": 2, "max": 2,
            "xmax": 1, "min": 0, "xmin": 1, "f": 1, "maxi": [1, 2], "mini": [1], "maxl": "ab",
            "minl": "a", "mult": 3, "one2": 1, "one0": 1, "pat": "b", "t": 1, "u": [1, 1],
            "uneval": {"z": 1}, "nott": 1});
        let found: BTreeSet<(String, &str)> = g
            .errors(&doc)
            .unwrap()
            .into_iter()
            .map(|f| (f.instance_pointer, f.code))
            .collect();
        let expected: BTreeSet<(String, &str)> = [
            ("", "schema_required"),
            ("", "schema_unknown_field"),
            ("/tuple/1", "schema_false"),
            ("/any", "schema_any_of"),
            ("/c", "schema_const"),
            ("/e", "schema_enum"),
            ("/max", "schema_maximum"),
            ("/xmax", "schema_maximum"),
            ("/min", "schema_minimum"),
            ("/xmin", "schema_minimum"),
            ("/f", "schema_false"),
            ("/maxi", "schema_max_items"),
            ("/mini", "schema_min_items"),
            ("/maxl", "schema_max_length"),
            ("/minl", "schema_min_length"),
            ("/mult", "schema_multiple_of"),
            ("/one2", "schema_one_of_ambiguous"),
            ("/one0", "schema_one_of"),
            ("/pat", "schema_pattern"),
            ("/t", "schema_type"),
            ("/u", "schema_unique_items"),
            ("/uneval", "schema_unknown_field"),
            ("/nott", "schema_constraint"),
        ]
        .into_iter()
        .map(|(p, c)| (p.to_string(), c))
        .collect();
        assert_eq!(found, expected);
        // The whole document's errors are the root pointer's.
        assert_eq!(g.errors_at("", &doc).unwrap(), g.errors(&doc).unwrap());
    }

    #[test]
    fn a_boolean_node_validates_as_itself_and_a_missing_node_is_named() {
        let g = SchemaGraph::new(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "properties": {"no": false, "yes": true}
        }));
        for _ in 0..2 {
            // The second call reads the cached subvalidator and agrees.
            let errors = g.errors_at("/properties/no", &json!(1)).unwrap();
            assert_eq!(errors.len(), 1);
            assert_eq!(errors[0].code, "schema_false");
        }
        assert!(g.valid_at("/properties/yes", &json!({"any": [1]})));
        assert_eq!(
            g.errors_at("/properties/gone", &json!(1)).unwrap_err(),
            "no schema node at /properties/gone"
        );
        assert!(!g.valid_at("/properties/gone", &json!(1)));
    }

    #[test]
    fn type_names_and_admission_follow_the_declared_keywords() {
        let g = SchemaGraph::new(json!({"$defs": {
            "obj": {"properties": {"a": {}}},
            "arr": {"items": {}},
            "free": {},
            "two": {"type": ["string", "null"]},
            "num": {"type": "number"},
            "never": false,
            "odd_type": {"type": 7}
        }}));
        let f = |name: &str| g.facets(&format!("/$defs/{name}")).unwrap();
        assert_eq!(f("obj").type_name(), "object");
        assert!(f("obj").is_object() && !f("obj").is_array());
        assert_eq!(f("arr").type_name(), "array");
        assert!(f("arr").is_array() && !f("arr").is_object());
        assert_eq!(f("free").type_name(), "any");
        assert!(f("free").admits("string") && f("free").admits("object"));
        assert_eq!(f("two").type_name(), "null or string");
        assert!(f("two").nullable() && !f("two").admits("integer"));
        assert!(f("num").admits("integer") && !f("num").admits("string"));
        // `false` and a `type` that names nothing admit no kind.
        for name in ["never", "odd_type"] {
            for kind in ["null", "string", "object", "integer"] {
                assert!(!f(name).admits(kind), "{name} admits {kind}");
            }
        }
        assert_eq!(f("never").type_name(), "");
        assert_eq!(Facets::default().pointer(), "");
        assert_eq!(f("free").pointer(), "/$defs/free");
    }

    #[test]
    fn all_of_members_merge_types_properties_and_requirements() {
        let g = SchemaGraph::new(json!({"$defs": {"m": {
            "allOf": [
                {"type": ["object", "null"], "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"a": {"type": "string"}, "b": {}},
                 "required": ["a"]}
            ],
            "examples": [{"a": "x"}],
            "required": ["b"]
        }}}));
        let facets = g.facets("/$defs/m").unwrap();
        assert_eq!(
            facets.pointers,
            ["/$defs/m", "/$defs/m/allOf/0", "/$defs/m/allOf/1"]
        );
        // The types are intersected: `null` is not admitted though one member allows it.
        assert_eq!(facets.types, Some(BTreeSet::from(["object".to_string()])));
        assert!(!facets.nullable());
        // `a` appears once, required by the second member; `b` is required by the node itself.
        let names: Vec<(&str, bool)> = facets
            .properties
            .iter()
            .map(|p| (p.name.as_str(), p.required))
            .collect();
        assert_eq!(names, [("a", true), ("b", true)]);
        assert_eq!(
            facets.property("a").unwrap().pointer,
            "/$defs/m/allOf/0/properties/a"
        );
        assert_eq!(facets.examples, [json!({"a": "x"})]);
    }

    #[test]
    fn references_that_do_not_resolve_are_named() {
        let g = SchemaGraph::new(json!({
            "properties": {
                "ext": {"$ref": "other.json#/Foo"},
                "gone": {"$ref": "#/$defs/Missing"},
                "pct": {"$ref": "#/$defs/a%25b"}
            },
            "$defs": {"a%b": {"type": "string"}}
        }));
        assert_eq!(
            g.facets("/properties/ext").unwrap_err(),
            LocateError::Reference {
                schema_pointer: "/properties/ext".into(),
                target: "other.json#/Foo".into()
            }
        );
        assert_eq!(
            g.facets("/properties/gone").unwrap_err(),
            LocateError::Reference {
                schema_pointer: "/properties/gone".into(),
                target: "#/$defs/Missing".into()
            }
        );
        // A percent-encoded fragment is decoded before it is followed.
        let pct = g.facets("/properties/pct").unwrap();
        assert_eq!(pct.pointers, ["/properties/pct", "/$defs/a%b"]);
        assert!(pct.admits("string") && !pct.admits("integer"));
        // A node that is not there is named as its own target.
        assert_eq!(
            g.facets("/nowhere").unwrap_err(),
            LocateError::Reference {
                schema_pointer: "/nowhere".into(),
                target: "/nowhere".into()
            }
        );
        let found: Vec<(String, String)> = g
            .unsupported()
            .into_iter()
            .map(|u| (u.keyword, u.pointer))
            .collect();
        assert_eq!(
            found,
            [
                (
                    "$ref:#/$defs/Missing".to_string(),
                    "/properties/gone".to_string()
                ),
                (
                    "$ref:other.json#/Foo".to_string(),
                    "/properties/ext".to_string()
                ),
            ]
        );
        // A property behind an unresolved reference is listed, undescribed, and not entered.
        let described = g.described_properties();
        assert!(described.contains(&("/gone".to_string(), false)));
        assert!(described.contains(&("/ext".to_string(), false)));
        assert!(!g.compatible("/properties/gone", &json!("x")));
    }

    #[test]
    fn percent_decoding_keeps_what_is_not_an_escape() {
        assert_eq!(percent_decode("a%25b"), "a%b");
        assert_eq!(percent_decode("%41%42"), "AB");
        assert_eq!(percent_decode("a%zzb"), "a%zzb");
        assert_eq!(percent_decode("tail%4"), "tail%4");
        assert_eq!(percent_decode("%"), "%");
        // A sequence that does not decode to UTF-8 leaves the text as written.
        assert_eq!(percent_decode("%ff"), "%ff");
    }

    #[test]
    fn a_reference_cycle_with_no_keyword_between_ends() {
        let g = SchemaGraph::new(json!({"$defs": {
            "A": {"$ref": "#/$defs/B"},
            "B": {"$ref": "#/$defs/A", "description": "b"}
        }}));
        let facets = g.facets("/$defs/A").unwrap();
        assert_eq!(facets.pointers, ["/$defs/A", "/$defs/B"]);
        assert_eq!(facets.description.as_deref(), Some("b"));
        assert!(facets.types.is_none());
    }

    #[test]
    fn locate_errors_become_diagnostics_by_name() {
        let unresolved = LocateError::Unresolved {
            instance_pointer: "/x".into(),
            schema_pointer: "/properties/x".into(),
            candidates: vec!["a".into(), "b".into()],
        }
        .diagnostic(Layer::Operation);
        assert_eq!(unresolved.code, "choice_unresolved");
        assert_eq!(unresolved.instance_pointer, "/x");
        assert_eq!(unresolved.schema_pointer.as_deref(), Some("/properties/x"));
        assert_eq!(unresolved.message, "a choice is needed here, one of: a, b");
        assert_eq!(
            unresolved.repair.as_deref(),
            Some("mantra document choose DRAFT '/x' ALTERNATIVE")
        );
        let not_allowed = LocateError::NotAllowed {
            instance_pointer: "/y".into(),
            schema_pointer: "/properties/y".into(),
            message: "no".into(),
        }
        .diagnostic(Layer::ParseSchema);
        assert_eq!(not_allowed.code, "not_allowed");
        assert_eq!(not_allowed.layer, Layer::ParseSchema);
        assert_eq!(not_allowed.instance_pointer, "/y");
        assert_eq!(not_allowed.schema_pointer.as_deref(), Some("/properties/y"));
        assert_eq!(not_allowed.message, "no");
        assert!(not_allowed.repair.is_none());
        let reference = LocateError::Reference {
            schema_pointer: "/properties/z".into(),
            target: "#/$defs/Z".into(),
        }
        .diagnostic(Layer::Operation);
        assert_eq!(reference.code, "unresolved_reference");
        assert_eq!(reference.instance_pointer, "");
        assert_eq!(reference.schema_pointer.as_deref(), Some("/properties/z"));
        assert_eq!(
            reference.message,
            "the reference \"#/$defs/Z\" does not resolve within the schema"
        );
    }

    #[test]
    fn the_graph_shows_its_root_and_id() {
        let schema = json!({"$id": "https://example.org/t.json", "type": "object"});
        let g = SchemaGraph::new(schema.clone());
        assert_eq!(g.root(), &schema);
        let shown = format!("{g:?}");
        assert!(shown.starts_with("SchemaGraph"), "{shown}");
        assert!(shown.contains("https://example.org/t.json"), "{shown}");
    }

    #[test]
    fn alternatives_are_named_by_external_tag_constant_null_reference_title_or_type() {
        let g = SchemaGraph::new(json!({"$defs": {
            "Named": {"type": "object"},
            "u": {"oneOf": [
                {"type": "object", "properties": {"only": {"type": "integer"}},
                 "required": ["only"], "additionalProperties": false},
                {"const": 3},
                {"type": "null"},
                {"$ref": "#/$defs/Named"},
                {"title": "Titled", "type": "string"},
                {"type": ["integer", "boolean"]},
                {}
            ]},
            "dup": {"anyOf": [{"type": "string"}, {"type": "string"}, {"type": "null"}]}
        }}));
        let (_, union) = g.facets("/$defs/u").unwrap().union.unwrap();
        let alternatives = g.alternatives(&union);
        let labels: Vec<&str> = alternatives.iter().map(|a| a.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "only",
                "3",
                "null",
                "Named",
                "Titled",
                "boolean_or_integer",
                "alternative 7"
            ]
        );
        // A title stands in for a missing description.
        assert_eq!(alternatives[4].description.as_deref(), Some("Titled"));
        assert_eq!(alternatives[4].pointer, "/$defs/u/oneOf/4");
        assert_eq!(g.tag_of(&union), None);
        let (combinator, union) = g.facets("/$defs/dup").unwrap().union.unwrap();
        assert_eq!(combinator.keyword(), "anyOf");
        let labels: Vec<String> = g
            .alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(labels, ["string#1", "string#2", "null"]);
    }

    #[test]
    fn a_lone_object_alternative_is_tagged_by_a_constant_kind() {
        let g = SchemaGraph::new(json!({"oneOf": [
            {"type": "object", "properties": {"kind": {"const": "solo"}, "x": {}},
             "required": ["kind"]},
            {"type": "string"}
        ]}));
        let (_, union) = g.facets("").unwrap().union.unwrap();
        assert_eq!(g.tag_of(&union).as_deref(), Some("kind"));
        let labels: Vec<String> = g
            .alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(labels, ["solo", "string"]);
        // A `kind` that is not fixed is no tag.
        let g = SchemaGraph::new(json!({"oneOf": [
            {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]},
            {"type": "string"}
        ]}));
        let (_, union) = g.facets("").unwrap().union.unwrap();
        assert_eq!(g.tag_of(&union), None);
    }

    fn nested_union() -> SchemaGraph {
        SchemaGraph::new(json!({"type": "object", "properties": {"x": {"anyOf": [
            {"oneOf": [
                {"type": "object", "properties": {"kind": {"const": "p"}}, "required": ["kind"],
                 "additionalProperties": false},
                {"type": "object", "properties": {"kind": {"const": "q"}}, "required": ["kind"],
                 "additionalProperties": false}
            ]},
            {"type": "null"}
        ]}}}))
    }

    #[test]
    fn a_nested_union_offers_its_own_alternatives_and_a_choice_selects_through_it() {
        let g = nested_union();
        let (_, union) = g.facets("/properties/x").unwrap().union.unwrap();
        let direct: Vec<String> = g
            .alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(direct, ["alternative 1", "null"]);
        let leaves: Vec<String> = g
            .leaf_alternatives(&union)
            .into_iter()
            .map(|a| a.label)
            .collect();
        assert_eq!(leaves, ["p", "q", "null"]);
        // An inner label selects the outer alternative that holds it, then itself.
        let choices = BTreeMap::from([("/x".to_string(), "q".to_string())]);
        let located = g.locate(&json!({}), "/x", &choices).unwrap();
        let through: Vec<(&str, ChoiceSource)> = located
            .through
            .iter()
            .map(|c| (c.label.as_str(), c.source))
            .collect();
        assert_eq!(
            through,
            [
                ("alternative 1", ChoiceSource::Declared),
                ("q", ChoiceSource::Declared)
            ]
        );
        assert_eq!(located.through[0].combinator, Combinator::AnyOf);
        assert_eq!(located.through[1].combinator, Combinator::OneOf);
        assert!(located.facets.unwrap().property("kind").is_some());
    }

    #[test]
    fn a_recorded_label_no_alternative_has_falls_back_to_the_value() {
        let g = nested_union();
        let choices = BTreeMap::from([("/x".to_string(), "zzz".to_string())]);
        // The value decides each union on the way.
        let located = g
            .locate(&json!({"x": {"kind": "p"}}), "/x", &choices)
            .unwrap();
        let through: Vec<(&str, ChoiceSource)> = located
            .through
            .iter()
            .map(|c| (c.label.as_str(), c.source))
            .collect();
        assert_eq!(
            through,
            [
                ("alternative 1", ChoiceSource::Value),
                ("p", ChoiceSource::Value)
            ]
        );
        // With no value it is unresolved, naming every leaf alternative.
        assert_eq!(
            g.locate(&json!({}), "/x", &choices).unwrap_err(),
            LocateError::Unresolved {
                instance_pointer: "/x".into(),
                schema_pointer: "/properties/x".into(),
                candidates: vec!["p".into(), "q".into(), "null".into()]
            }
        );
    }

    #[test]
    fn a_unions_own_type_and_properties_carry_into_the_chosen_alternative() {
        let g = SchemaGraph::new(json!({"properties": {"u": {
            "type": "object",
            "description": "shared",
            "properties": {"shared": {"type": "string"}},
            "oneOf": [
                {"properties": {"kind": {"const": "a"}}, "required": ["kind"]},
                {"properties": {"kind": {"const": "b"}}, "required": ["kind"]}
            ]
        }}}));
        let located = g
            .locate(&json!({"u": {"kind": "a"}}), "/u", &BTreeMap::new())
            .unwrap();
        assert_eq!(located.through[0].label, "a");
        let facets = located.facets.unwrap();
        assert_eq!(facets.types, Some(BTreeSet::from(["object".to_string()])));
        assert!(facets.property("shared").is_some());
        assert!(facets.property("kind").is_some());
        assert_eq!(facets.description.as_deref(), Some("shared"));
        assert_eq!(facets.pointers, ["/properties/u", "/properties/u/oneOf/0"]);
    }

    #[test]
    fn several_compatible_alternatives_are_decided_by_the_next_step_or_not_at_all() {
        let g = SchemaGraph::new(json!({"properties": {"v": {"oneOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}},
             "additionalProperties": false},
            {"type": "object", "properties": {"b": {"type": "integer"}},
             "additionalProperties": false}
        ]}}}));
        let doc = json!({"v": {}});
        let located = g.locate(&doc, "/v/b", &BTreeMap::new()).unwrap();
        assert_eq!(
            (located.through[0].label.as_str(), located.through[0].source),
            ("object#2", ChoiceSource::Path)
        );
        assert!(located.facets.unwrap().admits("integer"));
        for (pointer, value) in [
            ("/v", doc.clone()),
            ("/v/c", doc.clone()),
            ("/v", json!({"v": "text"})),
        ] {
            let err = g.locate(&value, pointer, &BTreeMap::new()).unwrap_err();
            assert_eq!(
                err,
                LocateError::Unresolved {
                    instance_pointer: "/v".into(),
                    schema_pointer: "/properties/v".into(),
                    candidates: vec!["object#1".into(), "object#2".into()]
                },
                "{pointer} in {value}"
            );
        }
    }

    #[test]
    fn the_path_alone_decides_through_arrays_nested_unions_and_broken_references() {
        let g = SchemaGraph::new(json!({"properties": {
            "w": {"oneOf": [
                {"$ref": "#/$defs/Missing"},
                {"type": "array", "items": {"type": "string"}}
            ]},
            "n": {"oneOf": [
                {"oneOf": [{"type": "object", "properties": {"deep": {"type": "boolean"}}}]},
                {"type": "string"}
            ]}
        }}));
        let located = g.locate_schema("/w/0", &BTreeMap::new()).unwrap();
        assert_eq!(
            (located.through[0].label.as_str(), located.through[0].source),
            ("array", ChoiceSource::Path)
        );
        let item = located.facets.unwrap();
        assert!(item.admits("string") && !item.admits("integer"));
        let located = g.locate_schema("/n/deep", &BTreeMap::new()).unwrap();
        assert_eq!(located.through[0].source, ChoiceSource::Path);
        assert!(located.facets.unwrap().admits("boolean"));
    }

    #[test]
    fn compatibility_checks_unions_enumerations_and_fields() {
        let g = SchemaGraph::new(json!({"$defs": {
            "either": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "listed": {"enum": ["a", "b"]},
            "open": {"type": "object"},
            "closed": {"type": "object", "properties": {"k": {"type": "integer"}},
                       "additionalProperties": false},
            "list": {"type": "array", "items": {"type": "integer"}}
        }}));
        let c = |name: &str, value: Value| g.compatible(&format!("/$defs/{name}"), &value);
        assert!(c("either", json!("s")) && c("either", json!(3)));
        assert!(!c("either", json!(true)));
        assert!(c("listed", json!("a")) && !c("listed", json!("c")));
        assert!(c("open", json!({"anything": [1]})));
        assert!(c("closed", json!({"k": 1})));
        assert!(!c("closed", json!({"k": "one"})));
        assert!(!c("closed", json!({"other": 1})));
        // An array's elements are checked against its items, as an object's fields are.
        assert!(!c("list", json!(["x", true])));
        assert!(c("list", json!([1, 2])) && c("list", json!([])));
        assert!(!c("list", json!("x")));
        assert!(!g.compatible("/$defs/absent", &json!(1)));
    }

    fn placement_schema() -> SchemaGraph {
        SchemaGraph::new(
            json!({"type": "object", "additionalProperties": false, "properties": {
                "pat": {"type": "object", "patternProperties": {"^x_": {"type": "integer"}},
                        "additionalProperties": false},
                "add": {"type": "object", "additionalProperties": {"type": "string"}},
                "tuple": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}],
                          "items": false},
                "rest": {"type": "array", "prefixItems": [{"type": "string"}],
                         "items": {"type": "boolean"}},
                "free": {"type": "object"}
            }}),
        )
    }

    #[test]
    fn children_are_placed_by_pattern_additional_schema_and_prefix_items() {
        let g = placement_schema();
        let at = |pointer: &str| {
            g.locate(&json!({}), pointer, &BTreeMap::new())
                .unwrap()
                .facets
                .unwrap()
        };
        let pattern = at("/pat/x_1");
        assert_eq!(pattern.pointer(), "/properties/pat/patternProperties/^x_");
        assert!(pattern.admits("integer") && !pattern.admits("string"));
        assert_eq!(
            at("/add/k").pointer(),
            "/properties/add/additionalProperties"
        );
        assert_eq!(at("/tuple/0").pointer(), "/properties/tuple/prefixItems/0");
        assert_eq!(at("/tuple/1").pointer(), "/properties/tuple/prefixItems/1");
        assert_eq!(at("/rest/0").pointer(), "/properties/rest/prefixItems/0");
        assert_eq!(at("/rest/5").pointer(), "/properties/rest/items");
        assert_eq!(
            g.facets("/properties/tuple").unwrap().items,
            Some(Additional::Forbidden)
        );
        // With the array present, the element is found through it.
        let located = g
            .locate(&json!({"tuple": ["a", 2]}), "/tuple/1", &BTreeMap::new())
            .unwrap();
        assert!(located.facets.unwrap().admits("integer"));
        // Below an object that declares nothing, the schema says nothing.
        let free = g.locate(&json!({}), "/free/a/b", &BTreeMap::new()).unwrap();
        assert!(free.facets.is_none());
        assert_eq!(free.free_from.as_deref(), Some("/free/a"));
    }

    #[test]
    fn a_child_the_schema_does_not_allow_is_named() {
        let g = placement_schema();
        let err = |pointer: &str| g.locate(&json!({}), pointer, &BTreeMap::new()).unwrap_err();
        assert_eq!(
            err("/pat/y"),
            LocateError::NotAllowed {
                instance_pointer: "/pat/y".into(),
                schema_pointer: "/properties/pat".into(),
                message: "\"y\" is not a field here; the fields are: (none)".into()
            }
        );
        assert_eq!(
            err("/tuple/2"),
            LocateError::NotAllowed {
                instance_pointer: "/tuple/2".into(),
                schema_pointer: "/properties/tuple".into(),
                message: "the array allows no element here".into()
            }
        );
        match err("/tuple/x") {
            LocateError::NotAllowed {
                instance_pointer,
                schema_pointer,
                ..
            } => assert_eq!(
                (instance_pointer.as_str(), schema_pointer.as_str()),
                ("/tuple", "/properties/tuple")
            ),
            other => panic!("{other:?}"),
        }
        match err("no-slash") {
            LocateError::NotAllowed {
                instance_pointer,
                schema_pointer,
                ..
            } => assert_eq!(
                (instance_pointer.as_str(), schema_pointer.as_str()),
                ("no-slash", "")
            ),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_union_that_leads_only_to_itself_stops_after_a_bounded_number_of_steps() {
        let g = SchemaGraph::new(json!({
            "$defs": {"A": {"oneOf": [{"$ref": "#/$defs/A"}]}},
            "properties": {"a": {"$ref": "#/$defs/A"}}
        }));
        let choices = BTreeMap::from([("/a".to_string(), "A".to_string())]);
        let located = g.locate_schema("/a", &choices).unwrap();
        assert_eq!(located.through.len(), 64);
        assert!(located.through.iter().all(|c| c.label == "A"));
        assert!(located.facets.unwrap().union.is_some());
    }

    #[test]
    fn the_inventory_names_unsupported_keywords_formats_and_references() {
        let g = SchemaGraph::new(json!({
            "$defs": {"A": {"type": "string", "format": "date-time"}},
            "dependentSchemas": {"x": {"if": {"type": "string"}, "then": {"minLength": 1}}},
            "properties": {
                "p": {"$ref": "#/$defs/A"},
                "q": {"$ref": "#/$defs/Nope"},
                "r": {"type": "integer", "format": "int32"}
            },
            "prefixItems": [{"contains": {"type": "string"}}]
        }));
        let found: Vec<(String, String)> = g
            .unsupported()
            .into_iter()
            .map(|u| (u.keyword, u.pointer))
            .collect();
        let expected: Vec<(String, String)> = [
            ("$ref:#/$defs/Nope", "/properties/q"),
            ("contains", "/prefixItems/0"),
            ("dependentSchemas", ""),
            ("format:date-time", "/$defs/A"),
            ("if", "/dependentSchemas/x"),
            ("then", "/dependentSchemas/x"),
        ]
        .into_iter()
        .map(|(k, p)| (k.to_string(), p.to_string()))
        .collect();
        assert_eq!(found, expected);
        let counts = g.keyword_counts();
        for (keyword, n) in [
            ("$ref", 2),
            ("format", 2),
            ("format:int32", 1),
            ("format:date-time", 1),
            ("type", 4),
            ("minLength", 1),
            ("contains", 1),
            ("properties", 1),
        ] {
            assert_eq!(counts.get(keyword), Some(&n), "{keyword}");
        }
    }

    #[test]
    fn described_properties_walk_items_additional_prefix_items_and_unions() {
        let g = SchemaGraph::new(json!({
            "type": "object",
            "properties": {
                "a": {"type": "string", "description": "A."},
                "b": {"type": "array", "items": {"type": "object",
                      "properties": {"c": {"type": "integer"}}}},
                "d": {"type": "object", "additionalProperties": {"type": "object",
                      "properties": {"e": {"const": 1}}}},
                "f": {"type": "array", "prefixItems": [{"type": "object",
                      "properties": {"g": {"$ref": "#/$defs/G"}}}]},
                "h": {"oneOf": [{"type": "object", "properties": {"i": {"type": "string"}}}]}
            },
            "$defs": {"G": {"type": "integer", "description": "G."}}
        }));
        let mut found = g.described_properties();
        found.sort();
        let mut expected: Vec<(String, bool)> = [
            ("/a", true),
            ("/b", false),
            ("/b/*/c", false),
            ("/d", false),
            ("/d/*/e", true),
            ("/f", false),
            ("/f/0/g", true),
            ("/h", false),
            ("/h/i", false),
        ]
        .into_iter()
        .map(|(p, d)| (p.to_string(), d))
        .collect();
        expected.sort();
        assert_eq!(found, expected);
    }

    #[test]
    fn json_types_and_scalar_text_name_every_kind() {
        for (value, kind) in [
            (json!(null), "null"),
            (json!(true), "boolean"),
            (json!(-3), "integer"),
            (json!(u64::MAX), "integer"),
            (json!(1.5), "number"),
            (json!("s"), "string"),
            (json!([]), "array"),
            (json!({}), "object"),
        ] {
            assert_eq!(json_type(&value), kind, "{value}");
        }
        assert_eq!(scalar_text(&json!("plain")), "plain");
        assert_eq!(scalar_text(&json!(2.5)), "2.5");
        assert_eq!(scalar_text(&json!(null)), "null");
    }
}
