//! `Package metadata`: what a package carries beside its model, as `NAME = VALUE` rows in JSON.
//! No reader of a model interprets it, so nothing in it is a name the document declares.

use std::fmt;

use serde::de::{Error, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use super::{Assembler, Section};
use crate::diagnostic::Diagnostic;
use crate::rows;

/// JSON in which no object gives a name twice. `serde_json` keeps the last of two, which would
/// lose the first without a word.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Any;
        impl<'de> Visitor<'de> for Any {
            type Value = Strict;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Strict, E> {
                Ok(Strict(value.into()))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Strict, E> {
                Ok(Strict(value.into()))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Strict, E> {
                Ok(Strict(value.into()))
            }

            fn visit_f64<E>(self, value: f64) -> Result<Strict, E> {
                Ok(Strict(value.into()))
            }

            fn visit_str<E>(self, value: &str) -> Result<Strict, E> {
                Ok(Strict(value.into()))
            }

            fn visit_unit<E>(self) -> Result<Strict, E> {
                Ok(Strict(Value::Null))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Strict, A::Error> {
                let mut out = Vec::new();
                while let Some(Strict(item)) = items.next_element()? {
                    out.push(item);
                }
                Ok(Strict(out.into()))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<Strict, A::Error> {
                let mut out = Map::new();
                while let Some((name, Strict(value))) = fields.next_entry::<String, Strict>()? {
                    if out.contains_key(&name) {
                        return Err(A::Error::custom(format!("`{name}` is given twice")));
                    }
                    out.insert(name, value);
                }
                Ok(Strict(out.into()))
            }
        }
        deserializer.deserialize_any(Any)
    }
}

impl<'d> Assembler<'d> {
    /// Reads every row of the section into `into`, the package's `extensions`.
    pub(super) fn metadata(&mut self, section: &Section<'d>, into: &mut Map<String, Value>) {
        for row in &section.rows {
            let (Some(value), None) = (row.value, &row.problem) else {
                continue;
            };
            let name = match rows::name(row.key.text(self.clean)) {
                Ok(name) => name,
                Err(error) => {
                    self.error("name", row.key, error.message);
                    continue;
                }
            };
            let path = format!("extensions.{name}");
            if into.contains_key(&name) {
                let first = self.places.iter().find(|p| p.path == path);
                let mut diagnostic = Diagnostic::error(
                    "duplicate_field",
                    row.key,
                    format!("`{name}` is given twice"),
                );
                if let Some(first) = first {
                    diagnostic = diagnostic.related(first.range, "first given here");
                }
                self.report(diagnostic);
                continue;
            }
            self.place(path, row.range, None);
            match json_of(value.text(self.clean)) {
                Ok(value) => {
                    into.insert(name, value);
                }
                Err(error) => {
                    self.error(
                        "metadata",
                        value,
                        format!(
                            "metadata is a JSON value, such as `\"a text in quotes\"` or `4`: {error}"
                        ),
                    );
                }
            }
        }
    }
}

/// The JSON value `text` is, no object of which gives a name twice.
pub(crate) fn json_of(text: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str::<Strict>(text).map(|Strict(value)| value)
}

/// A JSON value as an export writes it, in one line.
pub(crate) fn json_text(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(json_text).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(fields) => {
            let fields: Vec<String> = fields
                .iter()
                .map(|(name, value)| {
                    format!("{}: {}", Value::from(name.as_str()), json_text(value))
                })
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        other => other.to_string(),
    }
}
