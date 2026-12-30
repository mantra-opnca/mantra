//! Rows that give a field: by the spelling table first, then by the grammar's schema.
//!
//! A row is looked up in [`spellings`], which has the readable form of the rare sections. Where it
//! has none, the key is a field's name in words and the value is in the systematic form of
//! `mantra-authoring`'s `grammar_text`, so a field the table does not know can still be written.

use mantra_authoring::expression_text::TextError;
use mantra_authoring::grammar_text::{Field, FieldShape};
use serde_json::{json, Map, Value};

use super::{push, Assembler, Section};
use crate::diagnostic::{Diagnostic, Range};
use crate::forms::{self, Fault, Read};
use crate::rows::Owner;
use crate::spellings;
use crate::syntax::{is_group_row, Row};
use crate::vocabulary::{label, nearest, normal, phrase, Declaration};

impl<'d> Assembler<'d> {
    /// Reports why a spelling does not take a row.
    /// Reads one row as a field of `owner` into `into`; reports a key that is no field.
    /// Reports why a spelling does not take a row.
    pub(super) fn fault(&mut self, fault: Fault) {
        if fault.expression {
            let error = TextError {
                column: 1,
                message: fault.message,
            };
            return self.unreadable(fault.range, error);
        }
        let code = if fault.code.is_empty() {
            "unreadable"
        } else {
            fault.code
        };
        let mut diagnostic = Diagnostic::error(code, fault.range, fault.message);
        for text in fault.suggestions {
            diagnostic = diagnostic.suggest(fault.range, text);
        }
        self.report(diagnostic);
    }

    /// Reads a row by the spellings of `table` into `into`; false where none has its key, or
    /// where `owner` takes it in its systematic form.
    pub(super) fn spelled_row(
        &mut self,
        table: &str,
        owner: Option<Owner>,
        header: Option<Range>,
        row: &Row,
        path: &str,
        into: &mut Value,
    ) -> bool {
        let forms = spellings::table(table);
        let read = forms::read_row(forms, self.clean, header, row.key, row.value, &self.names);
        let (form, bound) = match read {
            Read::NoKey => return false,
            Read::Fault(fault) => {
                let key = normal(row.key.text(self.clean));
                let systematic = owner.filter(|_| header.is_none()).is_some_and(|owner| {
                    let fields = owner.fields();
                    let field = fields.iter().find(|f| normal(&f.name) == key);
                    field.zip(row.value).is_some_and(|(field, value)| {
                        let text = value.text(self.clean);
                        owner.read(field, text, &self.names).is_ok()
                            || field.shape == FieldShape::Items
                                && owner.read_item(field, text, &self.names).is_ok()
                    })
                });
                if !systematic {
                    self.fault(fault);
                }
                return !systematic;
            }
            Read::Row(form, bound) => (form, bound),
        };
        let words = |range: Range| {
            let words = range.text(self.clean).split_whitespace();
            words.collect::<Vec<_>>().join(" ")
        };
        let given = format!(
            "{}|{}",
            header.map(words).unwrap_or_default(),
            words(row.key)
        );
        let earlier = self.seen.insert(given, row.key);
        let mut places = Vec::new();
        let mut whole = into.clone();
        let added = form.add(&mut whole, &bound, path, &mut places);
        if added.is_err() || earlier.is_some() && form.is_keyed() {
            let key = row.key.text(self.clean);
            let mut diagnostic = Diagnostic::error(
                "duplicate_field",
                row.key,
                format!("`{key}` says again what another row said"),
            );
            if let Some(first) = earlier {
                diagnostic = diagnostic.related(first, "first given here");
            }
            self.report(diagnostic);
            return true;
        }
        *into = whole;
        let key = row.key.text(self.clean).to_string();
        for (at, range) in places {
            self.place(at, range, Some(&key));
        }
        true
    }

    /// Reads a declaration's rows, readable or systematic, with the sub-heading each is under.
    pub(super) fn spelled_rows(
        &mut self,
        table: &str,
        owner: Owner,
        rows: &[&Row],
        path: &str,
        into: &mut Value,
    ) {
        let mut header = None;
        for row in rows {
            if row.value.is_none() && is_group_row(row.range.text(self.clean)) {
                let text = row.range.text(self.clean);
                let end = row.range.start + text.trim_end_matches(':').trim_end().len();
                header = Some(Range::new(row.range.start, end));
                if !spellings::table(table).iter().any(|f| f.header.is_some()) {
                    self.error(
                        "unknown_field",
                        row.range,
                        "this section has no sub-headings",
                    );
                }
                continue;
            }
            if row.problem.is_some()
                || self.spelled_row(table, Some(owner), header, row, path, into)
            {
                continue;
            }
            match (header, row.value) {
                (None, Some(value)) => self.field_row(owner, row, value, path, into),
                _ => {
                    let keys = self.spelled_keys(table, header);
                    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
                    self.unknown_row(row.key, &keys);
                }
            }
        }
    }

    /// The keys a table's spellings have, under a sub-heading or outside one.
    pub(super) fn spelled_keys(&self, table: &str, header: Option<Range>) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for form in spellings::table(table) {
            let fits = match (&form.header, header) {
                (None, None) => true,
                (Some(pieces), Some(range)) => {
                    let first = |t: &str| normal(t.split_whitespace().next().unwrap_or_default());
                    first(&forms::shown(pieces)) == first(range.text(self.clean))
                }
                _ => false,
            };
            let key = forms::shown(&form.key);
            if fits && !out.contains(&key) {
                out.push(key);
            }
        }
        out
    }

    /// Reads one row as a field of `owner` in its systematic form; reports a key that is no field.
    pub(super) fn field_row(
        &mut self,
        owner: Owner,
        row: &Row,
        value: Range,
        path: &str,
        into: &mut Value,
    ) {
        let key = row.key.text(self.clean);
        let fields = owner.fields();
        let Some(field) = fields.iter().find(|f| normal(&f.name) == normal(key)) else {
            let mut labels = self.spelled_keys(&owner.table(), None);
            for name in fields.iter().map(|f| label(&f.name)) {
                if name != "Id" && !labels.contains(&name) {
                    labels.push(name);
                }
            }
            self.unknown_row(
                row.key,
                &labels.iter().map(String::as_str).collect::<Vec<_>>(),
            );
            return;
        };
        self.field(owner, field, row.key, value, path, into);
    }

    /// Reads a known field's value into `into`. A list may be given one item to a row, each row
    /// with the same key; any other field is given once.
    pub(super) fn field(
        &mut self,
        owner: Owner,
        field: &Field,
        key: Range,
        value: Range,
        path: &str,
        into: &mut Value,
    ) {
        let text = value.text(self.clean);
        let at = format!("{path}.{}", field.name);
        let word = Some(label(&field.name));
        let as_item = field.shape == FieldShape::Items && !text.starts_with('[');
        if into.get(&field.name).is_some() && !as_item {
            let first = self.places.iter().find(|p| p.path == at).map(|p| p.range);
            let mut diagnostic = Diagnostic::error(
                "duplicate_field",
                key,
                format!("`{}` is given twice", key.text(self.clean)),
            );
            if let Some(first) = first {
                diagnostic = diagnostic.related(first, "first given here");
            }
            self.report(diagnostic);
            return;
        }
        if as_item {
            let count = into[&field.name].as_array().map_or(0, Vec::len);
            self.place(format!("{at}[{count}]"), value, word.as_deref());
            match owner.read_item(field, text, &self.names) {
                Ok(item) => {
                    if count == 0 {
                        into[&field.name] = json!([]);
                    }
                    into[&field.name].as_array_mut().expect("a list").push(item);
                }
                Err(error) => self.unreadable(value, error),
            }
            return;
        }
        if field.shape == FieldShape::Names && !text.starts_with('[') {
            for (i, (_, range)) in self.names(value).into_iter().enumerate() {
                self.place(format!("{at}[{i}]"), range, word.as_deref());
            }
        }
        self.place(at, value, word.as_deref());
        match owner.read(field, text, &self.names) {
            Ok(read) => into[&field.name] = read,
            Err(error) => {
                if field.words.is_empty() {
                    self.unreadable(value, error);
                } else {
                    self.word(field, value, error);
                }
            }
        }
    }

    /// A value that is none of a field's words, with the nearest of them.
    pub(super) fn word(&mut self, field: &Field, value: Range, error: TextError) {
        let text = value.text(self.clean);
        if text.contains(['(', '{', '[']) {
            return self.unreadable(value, error);
        }
        let mut phrases: Vec<String> = field.words.iter().map(|w| phrase(w)).collect();
        phrases.extend(field.id_variants.iter().map(|v| format!("{v}(NAME)")));
        let mut diagnostic = Diagnostic::error(
            "unknown_word",
            value,
            format!("`{text}` is not one of {}", phrases.join(", ")),
        );
        for word in nearest(text, phrases.iter().map(String::as_str)) {
            diagnostic = diagnostic.suggest(value, word);
        }
        self.report(diagnostic);
    }

    /// Reports each required field no row gave.
    pub(super) fn required(
        &mut self,
        owner: Owner,
        what: &str,
        at: Range,
        value: &Value,
        given: &[String],
    ) {
        let missing: Vec<String> = owner
            .fields()
            .iter()
            .filter(|f| f.required && f.name != "id" && value.get(&f.name).is_none())
            .filter(|f| !given.contains(&normal(&f.name)))
            .map(|f| {
                let title = spellings::title(&[&owner.table()], &f.name);
                format!("`{}`", title.unwrap_or_else(|| label(&f.name)))
            })
            .collect();
        if !missing.is_empty() {
            self.error(
                "missing_field",
                at,
                format!("{what} needs {}", missing.join(", ")),
            );
        }
    }

    /// Reads one rare section, `Hidden chain NAME` or `Relations`, whole.
    pub(super) fn declaration(
        &mut self,
        section: &Section<'d>,
        d: &Declaration,
        model: &mut Map<String, Value>,
    ) {
        let owner = Owner {
            definition: d.definition,
            variant: None,
        };
        let mut value = json!({});
        let mut path = format!("scientific_model.{}", d.key);
        if d.id {
            let id = section.id.clone().unwrap_or_default();
            if d.list {
                path = format!("{path}[id={id}]");
            }
            value["id"] = json!(id);
        }
        self.place(&path, section.line.range, None);
        self.spelled_rows(d.definition, owner, &section.rows, &path, &mut value);
        let what = format!("`{}`", section.line.range.text(self.clean));
        let before = value.clone();
        value = spellings::packed(d.definition, value).unwrap_or_else(|message| {
            self.error("missing_field", section.line.range, message);
            before
        });
        let given = section.keys(self.clean);
        self.required(owner, &what, section.line.range, &value, &given);
        if d.list {
            push(model, d.key, value);
        } else if model.contains_key(d.key) {
            self.error(
                "duplicate_section",
                section.line.range,
                format!("{what} is given twice"),
            );
        } else {
            model.insert(d.key.into(), value);
        }
    }
}
