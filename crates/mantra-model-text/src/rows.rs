//! One row's value, read and written through the grammar's schema (`mantra-authoring`'s
//! `grammar_text`), with the few spellings a row has beyond that text form:
//!
//! - a word may be a phrase (`IV bolus` for `iv_bolus`);
//! - a variant that holds one id takes it alone (`output(CP)` for `output(id = CP)`), and where a
//!   field has a single such variant the bare name is enough (`Lag = TLAG_i`);
//! - a list of names needs no brackets.

use std::collections::BTreeSet;

use mantra_authoring::expression_text::{self, Declarations, TextError};
use mantra_authoring::grammar_text::{self, Field, FieldShape};
use serde_json::{json, Value};

use crate::vocabulary::{is_plain, normal, phrase, quoted};

/// The names a document's texts are read against.
#[derive(Debug, Clone, Default)]
pub struct Names {
    pub declarations: Declarations,
    /// The parameters of the residual role: what a chain's logit names bare.
    pub residuals: BTreeSet<String>,
}

impl std::ops::Deref for Names {
    type Target = Declarations;

    fn deref(&self) -> &Declarations {
        &self.declarations
    }
}

impl std::ops::DerefMut for Names {
    fn deref_mut(&mut self) -> &mut Declarations {
        &mut self.declarations
    }
}

/// An error at a column, counted from one.
fn at(column: usize, message: impl Into<String>) -> TextError {
    TextError {
        column,
        message: message.into(),
    }
}

/// A name as written: plain, or in quotes.
pub fn name(text: &str) -> Result<String, TextError> {
    if text.starts_with('"') {
        return serde_json::from_str(text).map_err(|_| at(1, format!("`{text}` is not a name")));
    }
    if text.is_empty() {
        return Err(at(1, "a name is missing"));
    }
    if is_plain(text) {
        return Ok(text.to_string());
    }
    Err(at(
        1,
        format!(
            "`{text}` is not a plain name (letters, digits, `_` and `.`); write any other name in \
             quotes"
        ),
    ))
}

/// Names between commas, each with its byte offset in `text`.
pub fn names(text: &str) -> Result<Vec<(String, usize)>, TextError> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut quoted = false;
    let ends = text
        .char_indices()
        .filter(|(i, c)| {
            if *c == '"' && !text[..*i].ends_with('\\') {
                quoted = !quoted;
            }
            *c == ',' && !quoted
        })
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect::<Vec<_>>();
    for end in ends {
        let piece = &text[start..end];
        let offset = start + (piece.len() - piece.trim_start().len());
        let name = name(piece.trim()).map_err(|e| at(offset + e.column, e.message))?;
        out.push((name, offset));
        start = end + 1;
    }
    Ok(out)
}

/// A declaration a row belongs to: a grammar definition, and its variant where it is a union.
#[derive(Clone, Copy)]
pub struct Owner<'a> {
    pub definition: &'a str,
    pub variant: Option<&'a str>,
}

impl Owner<'_> {
    /// The name of its table of spellings.
    pub fn table(&self) -> String {
        match self.variant {
            Some(variant) => format!("{}.{variant}", self.definition),
            None => self.definition.into(),
        }
    }

    /// Its fields as the grammar's schema has them.
    pub fn fields(&self) -> Vec<Field> {
        grammar_text::fields(self.definition, self.variant).unwrap_or_default()
    }

    /// Reads a field's value from a row.
    pub fn read(&self, field: &Field, text: &str, d: &Declarations) -> Result<Value, TextError> {
        let parse = |text: &str| {
            grammar_text::parse_field(self.definition, self.variant, &field.name, text, d)
        };
        if text.is_empty() {
            return Err(at(1, "a value is missing"));
        }
        match field.shape {
            FieldShape::Expression => return expression_text::parse_value(text, d),
            FieldShape::Unit => return Ok(json!({ "symbol": text })),
            FieldShape::Names if !text.starts_with('[') => {
                return Ok(names(text)?
                    .into_iter()
                    .map(|(name, _)| json!(name))
                    .collect());
            }
            FieldShape::Names | FieldShape::Items | FieldShape::Value => {}
        }
        let is_word = |text: &str| {
            field
                .words
                .iter()
                .find(|w| normal(w) == normal(text))
                .cloned()
        };
        if let [only] = field.id_variants.as_slice() {
            if let (Ok(id), None) = (name(text), is_word(text)) {
                return parse(&format!("{only}(id = {})", json!(id)));
            }
        }
        for variant in &field.id_variants {
            let inside = text
                .strip_prefix(variant.as_str())
                .and_then(|rest| rest.trim_start().strip_prefix('('))
                .and_then(|rest| rest.strip_suffix(')'));
            if let Some(id) = inside.and_then(|inside| name(inside.trim()).ok()) {
                return parse(&format!("{variant}(id = {})", json!(id)));
            }
        }
        parse(text).or_else(|error| match is_word(text) {
            Some(word) => parse(&word),
            None => Err(error),
        })
    }

    /// Reads one item of a list field from a row of its own.
    pub fn read_item(
        &self,
        field: &Field,
        text: &str,
        d: &Declarations,
    ) -> Result<Value, TextError> {
        grammar_text::parse_item(self.definition, self.variant, &field.name, text, d)
    }

    /// The rows a field's value is written as: one, or one per item of a list of records.
    pub fn write(&self, field: &Field, value: &Value, d: &Declarations) -> Vec<String> {
        let value = &whole_numbers(value);
        let print =
            || grammar_text::print_field(self.definition, self.variant, &field.name, value, d);
        match (field.shape, value) {
            (FieldShape::Unit, _) => vec![value["symbol"].as_str().unwrap_or_default().to_string()],
            (FieldShape::Names, Value::Array(items)) if !items.is_empty() => {
                let names: Vec<String> =
                    items.iter().filter_map(Value::as_str).map(quoted).collect();
                vec![names.join(", ")]
            }
            (FieldShape::Items, Value::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|item| {
                    grammar_text::print_item(self.definition, self.variant, &field.name, item, d)
                })
                .collect(),
            _ => vec![self.sugar(field, value, print())],
        }
    }

    /// The row's own spelling of a value, where it has one.
    fn sugar(&self, field: &Field, value: &Value, text: String) -> String {
        if let Some((variant, id)) = sole_id(value) {
            if field.id_variants.iter().any(|v| v == variant) {
                let clashes = field.words.iter().any(|w| normal(w) == normal(id));
                return if field.id_variants.len() == 1 && !clashes {
                    quoted(id)
                } else {
                    format!("{variant}({})", quoted(id))
                };
            }
        }
        let word = text.strip_suffix("()").unwrap_or(&text);
        if field.words.iter().any(|w| w == word) {
            return phrase(word);
        }
        text
    }
}

/// The variant and id of a value that is a tag and one id.
fn sole_id(value: &Value) -> Option<(&str, &str)> {
    let object = value.as_object()?;
    if object.len() == 1 {
        let (tag, content) = object.iter().next()?;
        let content = content.as_object().filter(|c| c.len() == 1)?;
        return Some((tag, content.get("id")?.as_str()?));
    }
    let id = object.get("id")?.as_str()?;
    let (_, tag) = object
        .iter()
        .find(|(key, _)| *key != "id")
        .filter(|_| object.len() == 2)?;
    Some((tag.as_str()?, id))
}

/// The value with every whole number written without its `.0`; the grammar types it back.
pub fn whole_numbers(value: &Value) -> Value {
    match value {
        Value::Number(n) => match n.as_f64() {
            Some(x)
                if n.is_f64()
                    && x.fract() == 0.0
                    && x.abs() < 1e15
                    && !(x == 0.0 && x.is_sign_negative()) =>
            {
                json!(x as i64)
            }
            _ => value.clone(),
        },
        Value::Array(items) => items.iter().map(whole_numbers).collect(),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), whole_numbers(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// An expression as a document writes it.
pub fn expression(value: &Value, d: &Declarations) -> String {
    expression_text::print_value(&whole_numbers(value), d)
}

/// A number as a document writes it, read back to the same bits.
pub fn number(x: f64) -> String {
    whole_numbers(&json!(x)).to_string()
}
