//! The text form of a grammar declaration that is not an expression (issue #396): a likelihood, a
//! hidden chain shared by several endpoints, a model-event rule and its register. What a `mantra
//! model` leaf takes and what `show` prints; never stored, since the package holds the typed graph.
//!
//! The form is the grammar's own shape, read from its generated schema, so a new field or kind
//! needs no change here:
//!
//! ```text
//! value   := call | record | list | number | word | string | <expression text>
//! call    := word "(" (arg ("," arg)*)? ")"   ; a tagged variant: `kind(field = v, ...)` for an
//!                                            ; internally tagged one, `tag(field = v, ...)` or
//!                                            ; `tag(v)` for an externally tagged one
//! arg     := word "=" value | value            ; a positional value only for a newtype variant
//! record  := "{" (word "=" value ("," word "=" value)*)? "}"   ; a struct or a map
//! list    := "[" (value ("," value)*)? "]"
//! ```
//!
//! A field the grammar types as an expression takes the expression text of
//! [`crate::expression_text`] under the model's declarations. Two sugars, decided by position:
//! where the grammar accepts `constant {value}`, a number is that constant; where it accepts
//! `residual {id}`, a bare word that is no other alternative's word is that residual parameter.
//! A field the grammar would fill with its default may be left out, and the printer leaves out
//! every field equal to its default. The printer is the parser's inverse: the typed value read
//! back from what it prints is the value printed, which a test holds over every committed model.

use std::sync::OnceLock;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::expression_text::{self, Declarations, TextError};

/// The model package's schema, read once.
fn schema() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        serde_json::to_value(schemars::schema_for!(mantra_model::ModelPackage))
            .expect("a schema serializes")
    })
}

fn definition(name: &str) -> &'static Value {
    schema()["$defs"]
        .get(name)
        .unwrap_or_else(|| panic!("the grammar defines {name}"))
}

/// Reads `text` as a value of the grammar definition `name` (`ObservationLikelihood`,
/// `HiddenMarkovChain`, `ModelEventRule`, ...), typed by the grammar.
pub fn parse<T: DeserializeOwned>(
    name: &str,
    text: &str,
    declarations: &Declarations,
) -> Result<T, TextError> {
    let value = parse_value(name, text, declarations)?;
    serde_json::from_value(value).map_err(|e| TextError {
        column: 1,
        message: format!(
            "not a {} the grammar accepts: {e}",
            word_of_definition(name)
        ),
    })
}

/// Reads `text` as the JSON of a value of the grammar definition `name`, before the grammar
/// types it.
pub fn parse_value(
    name: &str,
    text: &str,
    declarations: &Declarations,
) -> Result<Value, TextError> {
    Reader { declarations }.value(&Span::new(text, 0), definition(name))
}

/// Writes `value` in the text form [`parse`] reads back.
pub fn print<T: Serialize>(name: &str, value: &T, declarations: &Declarations) -> String {
    let value = serde_json::to_value(value).expect("a grammar value serializes");
    print_value(name, &value, declarations)
}

/// Writes the JSON of a value of the grammar definition `name` in the text form.
pub fn print_value(name: &str, value: &Value, declarations: &Declarations) -> String {
    let mut out = String::new();
    Writer { declarations }.value(value, definition(name), &mut out);
    out
}

fn word_of_definition(name: &str) -> &'static str {
    match name {
        "ObservationLikelihood" => "likelihood",
        "HiddenMarkovChain" => "hidden chain",
        "ModelEventRule" => "model-event rule",
        "ModelEventRegister" => "model-event register",
        _ => "declaration",
    }
}

// ---- schema shapes ------------------------------------------------------------------------------

/// The schema a `$ref` names, followed to its definition.
fn resolve(schema: &Value) -> &Value {
    let mut schema = schema;
    while let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let name = reference.rsplit('/').next().unwrap_or_default();
        schema = definition(name);
    }
    schema
}

fn is_expression(schema: &Value) -> bool {
    schema.get("$ref").and_then(Value::as_str) == Some("#/$defs/Expression")
}

/// The schema without its `null` alternative (an `Option`), and whether it had one.
fn without_null(schema: &Value) -> &Value {
    if let Some(any) = schema.get("anyOf").and_then(Value::as_array) {
        let rest: Vec<&Value> = any
            .iter()
            .filter(|s| s.get("type").and_then(Value::as_str) != Some("null"))
            .collect();
        if rest.len() == 1 {
            return rest[0];
        }
    }
    schema
}

/// The alternatives of a union, or none for a schema that is not one.
fn alternatives(schema: &Value) -> Option<&Vec<Value>> {
    schema
        .get("oneOf")
        .or_else(|| schema.get("anyOf"))
        .and_then(Value::as_array)
}

/// The types a schema admits (`"type": "x"` or `"type": ["x", "null"]`).
fn types(schema: &Value) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// The words a string schema admits (`const` or `enum`), none for a free string.
fn words(schema: &Value) -> Vec<&str> {
    if let Some(word) = schema.get("const").and_then(Value::as_str) {
        return vec![word];
    }
    schema
        .get("enum")
        .and_then(Value::as_array)
        .map(|e| e.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// The tag field and word of an internally tagged variant: `kind`, or the one property whose
/// schema is a constant word (`source`, `mode`, ...).
fn internal_tag_field(schema: &Value) -> Option<(&str, &str)> {
    let properties = schema.get("properties")?.as_object()?;
    if let Some(word) = properties.get("kind").and_then(|k| k["const"].as_str()) {
        return Some(("kind", word));
    }
    properties
        .iter()
        .find_map(|(field, p)| p["const"].as_str().map(|word| (field.as_str(), word)))
}

/// The word of an internally tagged variant.
fn internal_tag(schema: &Value) -> Option<&str> {
    internal_tag_field(schema).map(|(_, word)| word)
}

/// Whether a variant is a constant number: `constant {value}` externally tagged, or a
/// `constant`/`literal` variant whose one other field is `value`.
fn is_constant_variant(schema: &Value) -> bool {
    if external_tag(schema).is_some_and(|(tag, _)| tag == "constant") {
        return true;
    }
    match (
        internal_tag_field(schema),
        schema.get("properties").and_then(Value::as_object),
    ) {
        (Some((field, word)), Some(properties)) => {
            matches!(word, "constant" | "literal")
                && properties.len() == 2
                && properties.contains_key("value")
                && field != "value"
        }
        _ => false,
    }
}

/// A number as the constant variant `schema` is.
fn constant_of(schema: &Value, number: Value) -> Value {
    if let Some((tag, _)) = external_tag(schema) {
        return serde_json::json!({ tag: {"value": number} });
    }
    let (field, word) = internal_tag_field(schema).expect("a tagged constant");
    serde_json::json!({ field: word, "value": number })
}

/// The tag and content schema of an externally tagged variant: an object of exactly one
/// property, which it requires.
fn external_tag(schema: &Value) -> Option<(&str, &Value)> {
    let properties = schema.get("properties")?.as_object()?;
    let required = schema.get("required")?.as_array()?;
    if properties.len() == 1 && required.len() == 1 {
        let (key, content) = properties.iter().next()?;
        (required[0].as_str() == Some(key)).then_some((key.as_str(), content))
    } else {
        None
    }
}

/// The content of an externally tagged variant `{"tag": {"field": ...}}` when it is that one
/// field (`constant {value}`, `residual {id}`), for the sugars.
fn sole_field<'v>(variant: &str, value: &'v Value, tag: &str, field: &str) -> Option<&'v Value> {
    (variant == tag)
        .then(|| value.as_object())
        .flatten()
        .filter(|object| object.len() == 1)
        .and_then(|object| object.get(field))
}

fn required(schema: &Value) -> Vec<&str> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

fn is_word(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        && !matches!(text, "true" | "false")
}

/// Every word a union position reads as something other than a residual parameter.
fn reserved_words(alternatives: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for alternative in alternatives {
        let alternative = resolve(alternative);
        out.extend(words(alternative).into_iter().map(str::to_string));
        if let Some(tag) = internal_tag(alternative) {
            out.push(tag.to_string());
        }
    }
    out
}

// ---- spans --------------------------------------------------------------------------------------

/// A piece of the text and where it starts, for columns.
#[derive(Clone, Copy)]
struct Span<'t> {
    text: &'t str,
    offset: usize,
}

impl<'t> Span<'t> {
    fn new(text: &'t str, offset: usize) -> Self {
        let start = text.len() - text.trim_start().len();
        Self {
            text: text.trim(),
            offset: offset + start,
        }
    }

    fn error(&self, message: impl Into<String>) -> TextError {
        TextError {
            column: self.offset + 1,
            message: message.into(),
        }
    }

    fn sub(&self, start: usize, end: usize) -> Span<'t> {
        Span::new(&self.text[start..end], self.offset + start)
    }

    /// The index of the bracket closing the one at `open`, skipping strings.
    fn closing(&self, open: usize) -> Option<usize> {
        let bytes = self.text.as_bytes();
        let mut depth = 0usize;
        let mut i = open;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => {
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'"' {
                        i += if bytes[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// The pieces between top-level commas (none for blank text).
    fn split(&self) -> Result<Vec<Span<'t>>, TextError> {
        let bytes = self.text.as_bytes();
        let mut pieces = Vec::new();
        let (mut depth, mut start, mut i) = (0i32, 0, 0);
        while i < bytes.len() {
            match bytes[i] {
                b'"' => {
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'"' {
                        i += if bytes[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(self.sub(i, bytes.len()).error("unbalanced bracket"));
                    }
                }
                b',' if depth == 0 => {
                    pieces.push(self.sub(start, i));
                    start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
        if depth != 0 {
            return Err(self.error("unbalanced bracket"));
        }
        let last = self.sub(start, bytes.len());
        if !last.text.is_empty() || !pieces.is_empty() {
            pieces.push(last);
        }
        if let Some(empty) = pieces.iter().find(|piece| piece.text.is_empty()) {
            return Err(empty.error("an empty item between commas"));
        }
        Ok(pieces)
    }

    /// `name = value` as its name and value, or none for a positional value.
    fn named(&self) -> Option<(&'t str, Span<'t>)> {
        let end = self
            .text
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))?;
        let rest = &self.text[end..];
        let eq = end + (rest.len() - rest.trim_start().len());
        (end > 0 && self.text[eq..].starts_with('=') && is_word(&self.text[..end]))
            .then(|| (&self.text[..end], self.sub(eq + 1, self.text.len())))
    }

    /// The span as a call `name(...)`: its name and the inside of the parentheses.
    fn call(&self) -> Option<(&'t str, Span<'t>)> {
        let open = self.text.find('(')?;
        let name = self.text[..open].trim_end();
        (is_word(name) && self.closing(open) == Some(self.text.len() - 1))
            .then(|| (name, self.sub(open + 1, self.text.len() - 1)))
    }

    /// The inside of a span wrapped in `open` and its closing bracket.
    fn wrapped(&self, open: char) -> Option<Span<'t>> {
        (self.text.starts_with(open) && self.closing(0) == Some(self.text.len() - 1))
            .then(|| self.sub(1, self.text.len() - 1))
    }

    fn number(&self) -> Option<Value> {
        let looks = self
            .text
            .starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.');
        looks
            .then(|| serde_json::from_str::<serde_json::Number>(self.text).ok())
            .flatten()
            .map(Value::Number)
    }

    fn string(&self) -> Option<Result<String, TextError>> {
        self.text.starts_with('"').then(|| {
            serde_json::from_str::<String>(self.text)
                .map_err(|_| self.error(format!("`{}` is not a string", self.text)))
        })
    }
}

// ---- reader -------------------------------------------------------------------------------------

struct Reader<'d> {
    declarations: &'d Declarations,
}

impl Reader<'_> {
    fn value(&self, span: &Span<'_>, schema: &Value) -> Result<Value, TextError> {
        if span.text.is_empty() {
            return Err(span.error("a value is missing"));
        }
        let schema = without_null(schema);
        if is_expression(schema) {
            return expression_text::parse_value(span.text, self.declarations).map_err(|e| {
                TextError {
                    column: span.offset + e.column,
                    message: e.message,
                }
            });
        }
        let schema = resolve(schema);
        if let Some(alternatives) = alternatives(schema) {
            return self.union(span, alternatives);
        }
        if let Some(inside) = span.wrapped('[') {
            return if types(schema).contains(&"array") {
                inside
                    .split()?
                    .iter()
                    .map(|item| self.value(item, &schema["items"]))
                    .collect::<Result<Vec<_>, _>>()
                    .map(Value::Array)
            } else {
                Err(span.error(format!("a list where {} goes", describe(schema))))
            };
        }
        if let Some(inside) = span.wrapped('{') {
            return if types(schema).contains(&"object") {
                self.fields(&inside, schema, None).map(Value::Object)
            } else {
                Err(span.error(format!("a record where {} goes", describe(schema))))
            };
        }
        self.scalar(span, schema)
    }

    /// A number, word or string against a schema that is not a union.
    fn scalar(&self, span: &Span<'_>, schema: &Value) -> Result<Value, TextError> {
        let types = types(schema);
        if let Some(number) = span.number() {
            if types.iter().any(|t| matches!(*t, "number" | "integer")) {
                return Ok(number);
            }
        }
        if let Some(string) = span.string() {
            if types.contains(&"string") {
                return string.map(Value::String);
            }
        }
        if types.contains(&"boolean") && matches!(span.text, "true" | "false") {
            return Ok(Value::Bool(span.text == "true"));
        }
        if is_word(span.text) && types.contains(&"string") {
            let accepted = words(schema);
            if accepted.is_empty() || accepted.contains(&span.text) {
                return Ok(Value::String(span.text.to_string()));
            }
            return Err(span.error(format!(
                "`{}` is not one of {}",
                span.text,
                accepted.join(", ")
            )));
        }
        Err(span.error(format!("`{}` where {} goes", span.text, describe(schema))))
    }

    /// A value of a union: the alternative the text names, or the one its shape and the sugars
    /// select.
    fn union(&self, span: &Span<'_>, alternatives: &[Value]) -> Result<Value, TextError> {
        let resolved: Vec<&Value> = alternatives.iter().map(resolve).collect();
        if let Some((name, inside)) = span.call() {
            for alternative in &resolved {
                if let Some((field, word)) =
                    internal_tag_field(alternative).filter(|(_, word)| *word == name)
                {
                    let fields = self.fields(&inside, alternative, Some(name))?;
                    let mut object = Map::new();
                    object.insert(field.into(), Value::String(word.into()));
                    object.extend(fields);
                    return Ok(Value::Object(object));
                }
                if let Some((tag, content)) = external_tag(alternative).filter(|(t, _)| *t == name)
                {
                    let content_schema = resolve(without_null(content));
                    let is_struct = !is_expression(without_null(content))
                        && types(content_schema).contains(&"object")
                        && content_schema.get("properties").is_some();
                    let content = if is_struct {
                        Value::Object(self.fields(&inside, content_schema, Some(name))?)
                    } else {
                        self.value(&inside, content)?
                    };
                    let mut object = Map::new();
                    object.insert(tag.to_string(), content);
                    return Ok(Value::Object(object));
                }
            }
            return Err(span.error(format!(
                "`{name}` is not one of {}",
                tag_words(&resolved).join(", ")
            )));
        }
        if let Some(number) = span.number() {
            for alternative in &resolved {
                if is_constant_variant(alternative) {
                    return Ok(constant_of(alternative, number));
                }
                if types(alternative)
                    .iter()
                    .any(|t| matches!(*t, "number" | "integer"))
                {
                    return Ok(number);
                }
            }
        }
        if is_word(span.text) {
            for alternative in &resolved {
                if words(alternative).contains(&span.text) {
                    return Ok(Value::String(span.text.to_string()));
                }
                if let Some((field, word)) =
                    internal_tag_field(alternative).filter(|(_, word)| *word == span.text)
                {
                    return Ok(serde_json::json!({ field: word }));
                }
            }
            for alternative in &resolved {
                if external_tag(alternative).is_some_and(|(tag, _)| tag == "residual") {
                    return Ok(serde_json::json!({"residual": {"id": span.text}}));
                }
            }
        }
        // A shape no tag names (a list, a record, a free string, a boolean): the first
        // alternative of that shape.
        let mut last = None;
        for alternative in &resolved {
            if internal_tag(alternative).is_some() || external_tag(alternative).is_some() {
                continue;
            }
            match self.value(span, alternative) {
                Ok(value) => return Ok(value),
                Err(error) => last = Some(error),
            }
        }
        Err(last.unwrap_or_else(|| {
            span.error(format!(
                "`{}` is none of {}",
                span.text,
                tag_words(&resolved).join(", ")
            ))
        }))
    }

    /// `name = value, ...` against a struct's properties (or a map's values); `tag` names the
    /// variant for a refusal.
    fn fields(
        &self,
        span: &Span<'_>,
        schema: &Value,
        tag: Option<&str>,
    ) -> Result<Map<String, Value>, TextError> {
        let properties = schema.get("properties").and_then(Value::as_object);
        let map_values = schema.get("additionalProperties").filter(|v| v.is_object());
        let owner = tag.map_or_else(|| "the record".to_string(), |t| format!("`{t}`"));
        let tag_field = tag
            .and_then(|_| internal_tag_field(schema))
            .map(|(field, _)| field);
        let accepted = || {
            properties
                .map(|p| {
                    p.keys()
                        .filter(|k| Some(k.as_str()) != tag_field)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default()
        };
        let mut out = Map::new();
        for piece in span.split()? {
            let Some((name, value)) = piece.named() else {
                return Err(piece.error(format!(
                    "{owner} takes `field = value`; its fields: {}",
                    accepted()
                )));
            };
            let field_schema = match (properties.and_then(|p| p.get(name)), map_values) {
                (Some(field), _) if Some(name) != tag_field => field,
                (None, Some(values)) => values,
                _ => {
                    return Err(piece.error(format!(
                        "{owner} has no field `{name}`; its fields: {}",
                        accepted()
                    )))
                }
            };
            if out.contains_key(name) {
                return Err(piece.error(format!("`{name}` is given twice")));
            }
            out.insert(name.to_string(), self.value(&value, field_schema)?);
        }
        for field in required(schema) {
            if Some(field) != tag_field && !out.contains_key(field) {
                return Err(span.error(format!(
                    "{owner} needs `{field}`; its fields: {}",
                    accepted()
                )));
            }
        }
        Ok(out)
    }
}

fn tag_words(alternatives: &[&Value]) -> Vec<String> {
    let mut out = Vec::new();
    for alternative in alternatives {
        if let Some(tag) = internal_tag(alternative) {
            out.push(format!("{tag}(...)"));
        } else if let Some((tag, _)) = external_tag(alternative) {
            out.push(match tag {
                "constant" => "a number".to_string(),
                "residual" => "a residual parameter".to_string(),
                _ => format!("{tag}(...)"),
            });
        } else {
            out.extend(words(alternative).into_iter().map(str::to_string));
        }
    }
    out
}

fn describe(schema: &Value) -> String {
    let words = words(schema);
    if !words.is_empty() {
        return format!("one of {}", words.join(", "));
    }
    match types(schema).first() {
        Some(&"array") => "a list `[...]`".into(),
        Some(&"object") => "a record `{field = value, ...}`".into(),
        Some(&"string") => "a word or a string".into(),
        Some(&"number") | Some(&"integer") => "a number".into(),
        Some(&"boolean") => "true or false".into(),
        _ => "a value".into(),
    }
}

// ---- writer -------------------------------------------------------------------------------------

struct Writer<'d> {
    declarations: &'d Declarations,
}

impl Writer<'_> {
    fn value(&self, value: &Value, schema: &Value, out: &mut String) {
        let schema = without_null(schema);
        if is_expression(schema) {
            out.push_str(&expression_text::print_value(value, self.declarations));
            return;
        }
        let schema = resolve(schema);
        if let Some(alternatives) = alternatives(schema) {
            self.union(value, alternatives, out);
            return;
        }
        match value {
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.value(item, &schema["items"], out);
                }
                out.push(']');
            }
            Value::Object(object) => {
                out.push('{');
                self.fields(object, schema, out);
                out.push('}');
            }
            other => scalar(other, out),
        }
    }

    fn union(&self, value: &Value, alternatives: &[Value], out: &mut String) {
        let resolved: Vec<&Value> = alternatives.iter().map(resolve).collect();
        if let Some(object) = value.as_object() {
            let tagged = resolved.iter().find(|a| {
                internal_tag_field(a).is_some_and(|(field, word)| {
                    object.get(field).and_then(Value::as_str) == Some(word)
                })
            });
            if let Some(alternative) = tagged {
                let word = internal_tag(alternative).expect("tagged");
                if is_constant_variant(alternative)
                    && object.get("value").is_some_and(Value::is_number)
                {
                    scalar(&object["value"], out);
                    return;
                }
                out.push_str(word);
                out.push('(');
                self.fields(object, alternative, out);
                out.push(')');
                return;
            }
            if object.len() == 1 {
                let (key, content) = object.iter().next().expect("one entry");
                if let Some((tag, content_schema)) = resolved
                    .iter()
                    .filter_map(|a| external_tag(a))
                    .find(|(tag, _)| tag == key)
                {
                    if let Some(number) =
                        sole_field(tag, content, "constant", "value").filter(|v| {
                            v.is_number() && is_constant_variant(resolved_of(&resolved, tag))
                        })
                    {
                        scalar(number, out);
                        return;
                    }
                    if let Some(id) = sole_field(tag, content, "residual", "id")
                        .and_then(Value::as_str)
                        .filter(|id| {
                            is_word(id) && !reserved_words(alternatives).iter().any(|w| w == id)
                        })
                    {
                        out.push_str(id);
                        return;
                    }
                    out.push_str(tag);
                    out.push('(');
                    let schema = resolve(without_null(content_schema));
                    match content.as_object() {
                        Some(fields)
                            if !is_expression(without_null(content_schema))
                                && schema.get("properties").is_some() =>
                        {
                            self.fields(fields, schema, out)
                        }
                        _ => self.value(content, content_schema, out),
                    }
                    out.push(')');
                    return;
                }
            }
        }
        // A shape no tag names: the first untagged alternative of its type.
        let fits = |alternative: &&&Value| {
            internal_tag(alternative).is_none()
                && external_tag(alternative).is_none()
                && match value {
                    Value::String(s) => {
                        types(alternative).contains(&"string")
                            && (words(alternative).is_empty()
                                || words(alternative).contains(&s.as_str()))
                    }
                    Value::Number(_) => types(alternative)
                        .iter()
                        .any(|t| matches!(*t, "number" | "integer")),
                    Value::Bool(_) => types(alternative).contains(&"boolean"),
                    Value::Array(_) => types(alternative).contains(&"array"),
                    Value::Object(_) => types(alternative).contains(&"object"),
                    Value::Null => false,
                }
        };
        match resolved.iter().find(fits) {
            Some(alternative) => self.value(value, alternative, out),
            None => scalar(value, out),
        }
    }

    /// A struct's (or map's) fields, `name = value`, each one its default leaves out.
    fn fields(&self, object: &Map<String, Value>, schema: &Value, out: &mut String) {
        let properties = schema.get("properties").and_then(Value::as_object);
        let required = required(schema);
        let mut first = true;
        let tag_field = internal_tag_field(schema).map(|(field, _)| field);
        // The fields that name what a record is come first, the rest in the grammar's order.
        let rank = |name: &str| {
            NAMING_FIELDS
                .iter()
                .position(|f| *f == name)
                .unwrap_or(usize::MAX)
        };
        let mut entries: Vec<(&String, &Value)> = object.iter().collect();
        entries.sort_by_key(|(name, _)| rank(name));
        for (name, value) in entries {
            if Some(name.as_str()) == tag_field {
                continue;
            }
            let field_schema = properties
                .and_then(|p| p.get(name))
                .or_else(|| schema.get("additionalProperties").filter(|v| v.is_object()));
            let Some(field_schema) = field_schema else {
                continue;
            };
            if properties.is_some() && !required.contains(&name.as_str()) {
                let default = field_schema.get("default");
                let omitted = value.is_null()
                    || default == Some(value)
                    || (default.is_none()
                        && (value.as_array().is_some_and(Vec::is_empty)
                            || value.as_object().is_some_and(Map::is_empty)));
                if omitted {
                    continue;
                }
            }
            if !first {
                out.push_str(", ");
            }
            first = false;
            if is_word(name) {
                out.push_str(name);
            } else {
                out.push_str(&Value::String(name.clone()).to_string());
            }
            out.push_str(" = ");
            self.value(value, field_schema, out);
        }
    }
}

/// The externally tagged alternative `tag`.
fn resolved_of<'s>(resolved: &[&'s Value], tag: &str) -> &'s Value {
    resolved
        .iter()
        .find(|a| external_tag(a).is_some_and(|(t, _)| t == tag))
        .copied()
        .expect("the tag's alternative")
}

/// Fields printed first, in this order, where a record has them: what names it.
const NAMING_FIELDS: &[&str] = &["id", "state", "from", "chain", "family", "members"];

fn scalar(value: &Value, out: &mut String) {
    match value {
        Value::String(s) if is_word(s) => out.push_str(s),
        other => out.push_str(&other.to_string()),
    }
}
