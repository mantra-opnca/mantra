//! Shorthand a module adds to the language, and the core rows a call of it stands for.
//!
//! A module registers declarations: a heading with typed names in it, typed rows and at most one
//! table. The registration is data. Reading, checking and laying out a call need nothing else, and
//! what the call stands for is asked of the [`Host`](crate::Host), which runs the module.
//!
//! What a module answers is core rows and nothing else. They are read by the ordinary reader in
//! the place of the call, so a generated row is checked as a written one is, and a second owner of
//! a state or an equation is the same error. Each generated row is the call's, its row's or its
//! table cell's: a finding in it is reported there.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::builds::Host;
use crate::diagnostic::{Diagnostic, Range, Related};
use crate::syntax::{
    self, commas, is_dose_row, is_group_row, is_keyword_row, is_state_row, is_use_row, pieces,
    Document, HeadingLine, Item, Row,
};
use crate::vocabulary::{distance, is_plain, nearest, normal, Heading};

/// The most rows one call may stand for, and the most bytes they may take.
const MAX_ROWS: usize = 2_000;
const MAX_BYTES: usize = 4 << 20;

/// A module as the reader knows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Extension {
    pub id: String,
    pub version: String,
    pub description: String,
    pub declarations: Vec<Registration>,
}

/// One declaration a module adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registration {
    /// What the module is told is being written.
    pub id: String,
    pub description: String,
    /// The heading, its names as `{name}`: `Transit {prefix} from {source} to {destination}`.
    pub heading: String,
    /// The section its calls stand in, by its heading's words; none, it is a section of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<Field>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<Table>,
    /// What a call may write: sections by their words where it is a section itself, otherwise
    /// `State`, `Initial`, `derivative`, a sub-heading or a row's key.
    pub writes: Vec<String>,
}

/// A table of a call: a line of column names, then a line for each entry, cells between commas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    pub columns: Vec<Field>,
}

/// A row or a column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// What the author writes: `Lower asymptote logit`.
    pub name: String,
    /// What the module reads it by.
    pub key: String,
    #[serde(rename = "type")]
    pub kind: FieldKind,
    /// What holds where the author writes none; without it the row is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    /// The least value a number may have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    /// The value a number must be above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub above: Option<f64>,
    /// The words a `word` may be.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldKind {
    Name,
    Integer,
    Number,
    Unit,
    Expression,
    Word,
}

/// One line a module answers with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Written {
    pub kind: WrittenKind,
    /// The whole line.
    pub text: String,
    /// What of the call it comes from; none, the call as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<Origin>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WrittenKind {
    Section,
    Group,
    Row,
}

/// A part of a call, by the module's own keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Origin {
    /// A row's or a column's key.
    pub key: String,
    /// The entry of the table, counted from one, where `key` is a column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<usize>,
}

/// A call as it was expanded, for a report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct CallReport {
    pub extension: String,
    pub version: String,
    pub declaration: String,
    /// The line of its heading.
    pub line: usize,
    /// What the module read, defaults included.
    pub arguments: Value,
    /// The core lines it stands for.
    pub rows: Vec<String>,
}

// ---- a registration --------------------------------------------------------------------------

/// A heading's words and the names between them.
fn template(heading: &str) -> Vec<Result<&str, &str>> {
    heading
        .split_whitespace()
        .map(|word| match word.strip_prefix('{') {
            Some(name) => Err(name.trim_end_matches('}')),
            None => Ok(word),
        })
        .collect()
}

/// The words a heading begins with.
fn leading(heading: &str) -> Vec<&str> {
    template(heading)
        .into_iter()
        .map_while(Result::ok)
        .collect()
}

impl Extension {
    /// Why no document could use both: a declaration of each that begins as the other's does.
    pub fn meets(&self, other: &Self) -> Option<String> {
        let own = self.declarations.iter();
        let mut pairs = own.flat_map(|a| other.declarations.iter().map(move |b| (a, b)));
        let (a, b) = pairs.find(|(a, b)| a.meets(b))?;
        Some(format!("`{}` begins as `{}` does", a.shown(), b.shown()))
    }

    /// Checks what a module says of itself: that the reader can hold it to its word, and that no
    /// call of it could be read as something the language has already.
    pub fn validate(&self) -> Result<(), String> {
        let word = |id: &str| {
            !id.is_empty()
                && id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
        };
        if !word(&self.id) {
            return Err(format!("`{}` is not an id", self.id));
        }
        if self.declarations.is_empty() {
            return Err("it registers no declaration".into());
        }
        let mut ids = BTreeSet::new();
        for declaration in &self.declarations {
            let at = |message: String| format!("declaration `{}`: {message}", declaration.id);
            if !word(&declaration.id) || !ids.insert(&declaration.id) {
                return Err(at("its id is no word, or is given twice".into()));
            }
            declaration.validate().map_err(at)?;
        }
        for (i, one) in self.declarations.iter().enumerate() {
            for other in &self.declarations[..i] {
                if one.meets(other) {
                    return Err(format!(
                        "`{}` and `{}` begin alike",
                        one.heading, other.heading
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Registration {
    fn validate(&self) -> Result<(), String> {
        let start = leading(&self.heading).join(" ");
        if start.is_empty() {
            return Err("its heading begins with no word of its own".into());
        }
        let core = Heading::all().into_iter().map(Heading::words);
        if let Some(core) = core.into_iter().find(|core| begin_alike(core, &start)) {
            return Err(format!("`{start}` is the language's own heading `{core}`"));
        }
        if is_keyword_row(&format!("{start} x")) || is_keyword_row(&start) || is_use_row(&start) {
            return Err(format!("`{start}` begins a row of the language"));
        }
        if let Some(within) = &self.within {
            if !Heading::all().iter().any(|h| h.words() == within) {
                return Err(format!("`within`: there is no section `{within}`"));
            }
        }
        let mut names: BTreeSet<String> = BTreeSet::new();
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        for name in template(&self.heading).into_iter().filter_map(Result::err) {
            if name.is_empty() || !keys.insert(name) {
                return Err("a name in its heading is empty or given twice".into());
            }
        }
        let columns = self.table.iter().flat_map(|t| &t.columns);
        for field in self.rows.iter().chain(columns) {
            let at = |message: &str| Err(format!("`{}`: {message}", field.name));
            if !names.insert(normal(&field.name)) || !keys.insert(&field.key) {
                return at("its name or its key is given twice");
            }
            if field.name.contains(['=', ',', '#', '"', '\n']) || field.name.trim().is_empty() {
                return at("an author could not write this name");
            }
            if (field.kind == FieldKind::Word) == field.words.is_empty() {
                return at("a `word` lists its words, and nothing else does");
            }
            let number = matches!(field.kind, FieldKind::Number | FieldKind::Integer);
            if !number && (field.minimum.is_some() || field.above.is_some()) {
                return at("only a number has a bound");
            }
            if let Some(default) = &field.default {
                if let Err(message) = field.read(default) {
                    return at(&format!("its default: {message}"));
                }
            }
        }
        if self.writes.is_empty() {
            return Err("it says nothing it writes".into());
        }
        Ok(())
    }

    /// Whether a line could be a call of either.
    fn meets(&self, other: &Self) -> bool {
        begin_alike(
            &leading(&self.heading).join(" "),
            &leading(&other.heading).join(" "),
        )
    }

    /// The heading as a reader is shown it: `Transit PREFIX from SOURCE to DESTINATION`.
    pub fn shown(&self) -> String {
        let words = template(&self.heading).into_iter();
        let words: Vec<String> = words
            .map(|word| word.map_or_else(str::to_uppercase, String::from))
            .collect();
        words.join(" ")
    }

    /// Whether `text` begins as the heading does.
    fn begins(&self, text: &str) -> bool {
        let words = leading(&self.heading);
        let typed: Vec<&str> = text.split_whitespace().take(words.len()).collect();
        typed.len() == words.len()
            && typed
                .iter()
                .zip(&words)
                .all(|(a, b)| a.trim_end_matches(':').eq_ignore_ascii_case(b))
    }

    /// The names a line gives in the heading's places.
    fn names(&self, clean: &str, line: Range) -> Option<Vec<(String, Range)>> {
        let mut line = line;
        if line.text(clean).ends_with(':') {
            line.end -= 1;
        }
        let typed = pieces(clean, line);
        let words = template(&self.heading);
        if typed.len() != words.len() {
            return None;
        }
        let mut out = Vec::new();
        for (word, range) in words.into_iter().zip(typed) {
            match word {
                Ok(word) if range.text(clean).eq_ignore_ascii_case(word) => {}
                Ok(_) => return None,
                Err(name) => out.push((name.to_string(), range)),
            }
        }
        Some(out)
    }

    /// The row whose name `key` is, or the nearest to it.
    fn row(&self, key: &str) -> Result<&Field, Option<&Field>> {
        let key = normal(key);
        if let Some(field) = self.rows.iter().find(|f| normal(&f.name) == key) {
            return Ok(field);
        }
        let near = self
            .rows
            .iter()
            .map(|f| (distance(&normal(&f.name), &key), f));
        let near = near.filter(|(d, f)| *d <= 1 + f.name.len() / 6);
        Err(near.min_by_key(|(d, _)| *d).map(|(_, f)| f))
    }
}

/// Whether one of two runs of words begins with the other.
fn begin_alike(a: &str, b: &str) -> bool {
    let words =
        |text: &str| -> Vec<String> { text.split_whitespace().map(str::to_lowercase).collect() };
    let (a, b) = (words(a), words(b));
    a.iter().zip(&b).all(|(a, b)| a == b)
}

impl Field {
    /// What a value of it is, for a person.
    pub(crate) fn holds(&self) -> String {
        let mut out = match self.kind {
            FieldKind::Name => "a name".to_string(),
            FieldKind::Integer => "a whole number".into(),
            FieldKind::Number => "a number".into(),
            FieldKind::Unit => "a unit".into(),
            FieldKind::Expression => "an expression".into(),
            FieldKind::Word => {
                let words: Vec<String> = self.words.iter().map(|w| format!("`{w}`")).collect();
                words.join(" / ")
            }
        };
        if let Some(least) = self.minimum {
            out.push_str(&format!(", {least} or more"));
        }
        if let Some(bound) = self.above {
            out.push_str(&format!(", above {bound}"));
        }
        out
    }

    /// A value as the module is given it. Numbers and expressions are the author's own text, so
    /// no digit of one is lost on the way through.
    fn read(&self, text: &str) -> Result<Value, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("a value is missing".into());
        }
        let bounded = |value: f64| {
            if self.minimum.is_some_and(|least| value < least) {
                let least = self.minimum.unwrap_or_default();
                return Err(format!("{text} is below {least}, the least it may be"));
            }
            if self.above.is_some_and(|bound| value <= bound) {
                let bound = self.above.unwrap_or_default();
                return Err(format!("{text} is not above {bound}"));
            }
            Ok(())
        };
        match self.kind {
            FieldKind::Name if is_plain(text) => Ok(json!(text)),
            FieldKind::Name => Err(format!("`{text}` is not a plain name")),
            FieldKind::Integer => {
                let value: i64 = text
                    .parse()
                    .map_err(|_| format!("`{text}` is not a whole number"))?;
                bounded(value as f64)?;
                Ok(json!(value))
            }
            FieldKind::Number => {
                let value: f64 = text
                    .parse()
                    .ok()
                    .filter(|v: &f64| v.is_finite())
                    .ok_or_else(|| format!("`{text}` is not a number"))?;
                bounded(value)?;
                Ok(json!(text))
            }
            FieldKind::Unit => {
                let unit = text.strip_prefix('[').and_then(|t| t.strip_suffix(']'));
                let unit = unit.unwrap_or(text);
                mantra_types::units::engine()
                    .signature(unit)
                    .map_err(|e| e.to_string())?;
                Ok(json!(unit))
            }
            FieldKind::Expression => Ok(json!(collapsed(text))),
            FieldKind::Word => {
                let word = self.words.iter().find(|w| normal(w) == normal(text));
                word.map(|w| json!(w))
                    .ok_or_else(|| format!("`{text}` is not one of {}", self.words.join(", ")))
            }
        }
    }
}

/// An expression on one line.
fn collapsed(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ---- finding calls ---------------------------------------------------------------------------

/// What a line of a call is, for the formatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Heading,
    /// A row, and whether its value is a unit, in which no space may come.
    Row(bool),
    /// A line of the table, by its call.
    Cells(usize),
}

/// A call as written.
struct Call<'e> {
    extension: &'e Extension,
    registration: &'e Registration,
    heading: Range,
    /// Where its items begin and end, the blank lines and comments after its last row left out.
    items: std::ops::Range<usize>,
    /// The end of the section it stands in, among the items.
    section_end: usize,
    /// Each row with its field, in the order written.
    rows: Vec<(&'e Field, &'e str, Range)>,
    /// The cells of each line of the table, the line of names left out.
    entries: Vec<(Range, Vec<Range>)>,
    parts: Vec<(Range, Part)>,
    diagnostics: Vec<Diagnostic>,
}

/// The line an item is, with the heading the reader took it for.
fn line_of(item: &Item) -> Option<(Range, Option<&HeadingLine>, Option<&Row>)> {
    match item {
        Item::Heading(line) => Some((line.range, Some(line), None)),
        Item::Row(row) => Some((row.range, None, Some(row))),
        Item::Blank | Item::Comment(_) => None,
    }
}

/// The calls of a document, in order.
fn calls<'e>(document: &'e Document, extensions: &'e [Extension]) -> Vec<Call<'e>> {
    let clean = &document.clean;
    let items = &document.items;
    let begins = |at: usize, section: Option<Heading>| {
        let (range, heading, _) = line_of(&items[at])?;
        // A line the reader took for a heading is one, unless it only guessed.
        if heading.is_some_and(|h| {
            h.problem
                .as_ref()
                .is_none_or(|p| p.code != "unknown_heading")
        }) {
            return None;
        }
        let text = range.text(clean);
        extensions.iter().find_map(|e| {
            let found = e.declarations.iter().find(|r| r.begins(text))?;
            let here = found
                .within
                .as_ref()
                .is_none_or(|within| section.is_some_and(|section| section.words() == within));
            here.then_some((e, found))
        })
    };
    let mut out: Vec<Call> = Vec::new();
    let mut section = None;
    let mut at = 0;
    while at < items.len() {
        let Some((extension, registration)) = begins(at, section) else {
            if let Item::Heading(line) = &items[at] {
                section = Some(line.heading);
            }
            at += 1;
            continue;
        };
        let nested = registration.within.is_some();
        if !nested {
            section = None;
        }
        let heading = line_of(&items[at]).expect("a line").0;
        let mut call = Call {
            extension,
            registration,
            heading,
            items: at..at + 1,
            section_end: 0,
            rows: Vec::new(),
            entries: Vec::new(),
            parts: vec![(heading, Part::Heading)],
            diagnostics: Vec::new(),
        };
        let mut named = None;
        let mut next = at + 1;
        while next < items.len() {
            let Some((range, head, row)) = line_of(&items[next]) else {
                next += 1;
                continue;
            };
            if head.is_some() || begins(next, section).is_some() {
                break;
            }
            let row = row.expect("a row");
            if !call.take(clean, range, row, &mut named, out.len()) {
                break;
            }
            next += 1;
            call.items.end = next;
        }
        if let (Some(table), None) = (&registration.table, named) {
            let names: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
            let message = format!(
                "`{}` needs its table: a line `{}`, then a line for each entry",
                registration.shown(),
                names.join(", ")
            );
            call.error("missing_field", heading, message);
        }
        at = call.items.end;
        call.section_end = (at..items.len())
            .find(|i| matches!(&items[*i], Item::Heading(_)) && begins(*i, section).is_none())
            .unwrap_or(items.len());
        out.push(call);
    }
    out
}

impl<'e> Call<'e> {
    fn error(&mut self, code: &str, range: Range, message: impl Into<String>) {
        self.diagnostics
            .push(Diagnostic::error(code, range, message));
    }

    /// Reads a line under the heading; false where it is no longer the call's. `named` is the
    /// order of the table's columns, once its first line is read.
    fn take(
        &mut self,
        clean: &'e str,
        range: Range,
        row: &Row,
        named: &mut Option<Vec<usize>>,
        index: usize,
    ) -> bool {
        let nested = self.registration.within.is_some();
        let text = range.text(clean);
        if nested && is_keyword_row(text) {
            return false;
        }
        if let Some(problem) = &row.problem {
            if nested && self.registration.row(row.key.text(clean)).is_err() && row.value.is_some()
            {
                return false;
            }
            self.error(problem.code, problem.range, &problem.message);
            return true;
        }
        if let Some(value) = row.value {
            let key = row.key.text(clean);
            let field = match self.registration.row(key) {
                Ok(field) => field,
                Err(None) if nested => return false,
                Err(near) => {
                    let names = self.registration.rows.iter().map(|f| f.name.as_str());
                    let names: Vec<&str> = names.collect();
                    let message = format!(
                        "`{}` has no row `{key}`; it has {}",
                        self.registration.shown(),
                        names.join(", ")
                    );
                    let mut wrong = Diagnostic::error("unknown_field", row.key, message);
                    if let Some(near) = near {
                        wrong = wrong.suggest(row.key, &near.name);
                    }
                    self.diagnostics.push(wrong);
                    return true;
                }
            };
            let unit = field.kind == FieldKind::Unit;
            self.parts.push((range, Part::Row(unit)));
            if self.rows.iter().any(|(f, ..)| f.key == field.key) {
                let message = format!("`{}` is given twice", field.name);
                self.error("duplicate_field", range, message);
            } else {
                self.rows.push((field, value.text(clean), value));
            }
            return true;
        }
        let Some(table) = &self.registration.table else {
            if nested {
                return false;
            }
            let message = format!("`{}` has no such row", self.registration.shown());
            self.error("not_a_row", range, message);
            return true;
        };
        let cells = commas(clean, range);
        self.parts.push((range, Part::Cells(index)));
        let Some(order) = named else {
            *named = Some(self.columns(clean, table, &cells, range));
            return true;
        };
        if cells.len() != order.len() {
            let message = format!(
                "this line has {} cells and the table {} columns",
                cells.len(),
                order.len()
            );
            self.error("table", range, message);
            return true;
        }
        let mut sorted = vec![Range::new(range.end, range.end); table.columns.len()];
        for (column, cell) in order.iter().zip(cells) {
            if let Some(slot) = sorted.get_mut(*column) {
                *slot = cell;
            }
        }
        self.entries.push((range, sorted));
        true
    }

    /// Which column each name of the table's first line is; one past the last for a wrong one.
    fn columns(&mut self, clean: &str, table: &Table, cells: &[Range], range: Range) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for cell in cells {
            let typed = normal(cell.text(clean));
            let found = table.columns.iter().position(|c| normal(&c.name) == typed);
            if let Some(found) = found.filter(|found| out.contains(found)) {
                let message = format!("the column `{}` is given twice", table.columns[found].name);
                self.error("duplicate_field", *cell, message);
            }
            if found.is_none() {
                let names = table.columns.iter().map(|c| c.name.as_str());
                let message = format!(
                    "the table has no column `{}`; it has {}",
                    cell.text(clean),
                    names.clone().collect::<Vec<_>>().join(", ")
                );
                let near = nearest(cell.text(clean), names);
                let wrong = Diagnostic::error("table", *cell, message);
                self.diagnostics
                    .push(near.iter().fold(wrong, |d, near| d.suggest(*cell, near)));
            }
            out.push(found.unwrap_or(table.columns.len()));
        }
        let complete = !out.contains(&table.columns.len());
        for (i, column) in table.columns.iter().enumerate() {
            if complete && !out.contains(&i) && column.default.is_none() {
                let message = format!("the table needs a column `{}`", column.name);
                self.error("missing_field", range, message);
            }
        }
        out
    }

    /// What the module is given, with where each part was written.
    fn arguments(&mut self, clean: &str) -> Option<Value> {
        let mut names = Map::new();
        match self.registration.names(clean, self.heading) {
            None => {
                let message = format!("write `{}`", self.registration.shown());
                self.error("incomplete_heading", self.heading, message);
            }
            Some(found) => {
                for (key, range) in found {
                    let text = range.text(clean);
                    if !is_plain(text) {
                        let message = format!("`{text}` is not a plain name");
                        self.error("name", range, message);
                    }
                    names.insert(key, json!(text));
                }
            }
        }
        let mut rows = Map::new();
        let mut missing = Vec::new();
        for field in &self.registration.rows {
            let given = self.rows.iter().find(|(f, ..)| f.key == field.key);
            let (text, range) = match (given, &field.default) {
                (Some((_, text, range)), _) => (*text, *range),
                (None, Some(default)) => (default.as_str(), self.heading),
                (None, None) => {
                    missing.push(format!("`{}`", field.name));
                    continue;
                }
            };
            match field.read(text) {
                Ok(value) => {
                    rows.insert(field.key.clone(), value);
                }
                Err(message) => self.error("unreadable", range, message),
            }
        }
        if !missing.is_empty() {
            let shown = self.registration.shown();
            let message = format!("`{shown}` needs {}", missing.join(", "));
            self.error("missing_field", self.heading, message);
        }
        let columns = self.registration.table.iter().flat_map(|t| &t.columns);
        let columns: Vec<&Field> = columns.collect();
        let mut entries = Vec::new();
        for (line, cells) in std::mem::take(&mut self.entries) {
            let mut entry = Map::new();
            for (column, cell) in columns.iter().zip(&cells) {
                let text = match (cell.text(clean), &column.default) {
                    ("", Some(default)) => default,
                    (text, _) => text,
                };
                match column.read(text) {
                    Ok(value) => {
                        entry.insert(column.key.clone(), value);
                    }
                    Err(message) => {
                        let at = if cell.start == cell.end { line } else { *cell };
                        let message = format!("`{}`: {message}", column.name);
                        self.error("unreadable", at, message);
                    }
                }
            }
            entries.push(Value::Object(entry));
            self.entries.push((line, cells));
        }
        self.diagnostics
            .is_empty()
            .then(|| json!({"names": names, "rows": rows, "entries": entries}))
    }

    /// Where a part of the call was written.
    fn place(&self, origin: Option<&Origin>) -> Range {
        let Some(origin) = origin else {
            return self.heading;
        };
        if let Some(entry) = origin.entry {
            let columns = self.registration.table.iter().flat_map(|t| &t.columns);
            let column = columns.into_iter().position(|c| c.key == origin.key);
            let Some((line, cells)) = self.entries.get(entry.wrapping_sub(1)) else {
                return self.heading;
            };
            let cell = column.and_then(|i| cells.get(i));
            return cell.filter(|c| c.start < c.end).map_or(*line, |c| *c);
        }
        let row = self.rows.iter().find(|(f, ..)| f.key == origin.key);
        row.map_or(self.heading, |(_, _, range)| *range)
    }

    /// Holds what a module answered to what it registered: lines of the language, one each, of
    /// the kinds it may write, and no equation of a state the call did not name or introduce.
    fn hold(&self, written: &[Written], arguments: &Value) -> Result<(), String> {
        let bytes: usize = written.iter().map(|w| w.text.len()).sum();
        if written.len() > MAX_ROWS || bytes > MAX_BYTES {
            return Err(format!(
                "it wrote more than {MAX_ROWS} rows or {MAX_BYTES} bytes"
            ));
        }
        let nested = self.registration.within.is_some();
        let writes = &self.registration.writes;
        let allowed = |what: &str| writes.iter().any(|w| w.eq_ignore_ascii_case(what));
        let mut states: BTreeSet<String> = arguments["names"]
            .as_object()
            .into_iter()
            .flat_map(|names| names.values().filter_map(Value::as_str))
            .map(String::from)
            .collect();
        for line in written.iter().filter(|w| is_state_row(&w.text)) {
            let names = line.text["State".len()..].split('[').next();
            let names = names.unwrap_or_default().split(',');
            states.extend(names.map(|n| n.trim().to_string()));
        }
        let mut grouped = false;
        for (i, line) in written.iter().enumerate() {
            let text = line.text.trim();
            let refuse = |why: &str| Err(format!("its line `{text}` {why}"));
            if text.is_empty() || text.contains(['\n', '\r', '#']) {
                return refuse("is not one line of the language");
            }
            let read = syntax::read(text);
            let slot = match (line.kind, read.items.as_slice()) {
                (WrittenKind::Section, [Item::Heading(head)]) if head.problem.is_none() => {
                    if nested {
                        return refuse("begins a section, and the call stands in one");
                    }
                    let root = matches!(head.heading, Heading::Model | Heading::Composition);
                    if root || head.heading.is_beside_the_model() {
                        return refuse("is no section of a model");
                    }
                    head.heading.words().to_string()
                }
                (WrittenKind::Group, [Item::Row(_)]) if is_group_row(text) => {
                    grouped = true;
                    if !nested {
                        continue;
                    }
                    syntax::group_text(text)
                }
                (WrittenKind::Row, [Item::Row(row)]) if row.problem.is_none() => {
                    if is_group_row(text) {
                        return refuse("is a sub-heading");
                    }
                    if !nested {
                        if i == 0 {
                            return refuse("stands in no section");
                        }
                        continue;
                    }
                    let key = row.key.text(text);
                    let states_of = |names: &str| -> Vec<String> {
                        names.split(',').map(|n| n.trim().to_string()).collect()
                    };
                    let (slot, owns) = if is_state_row(text) {
                        ("State", Vec::new())
                    } else if is_dose_row(text) {
                        ("Dose into", Vec::new())
                    } else if let Some(rest) = key.strip_prefix("d(") {
                        let state = rest.split(')').next().unwrap_or_default();
                        ("derivative", states_of(state))
                    } else if let Some(names) = key.strip_prefix("Initial ") {
                        ("Initial", states_of(names))
                    } else if grouped {
                        continue;
                    } else {
                        (key, Vec::new())
                    };
                    if let Some(other) = owns.iter().find(|s| !states.contains(*s)) {
                        return refuse(&format!(
                            "is of `{other}`, which the call neither names nor introduces"
                        ));
                    }
                    slot.to_string()
                }
                _ => return refuse("is not one line of the language"),
            };
            if !allowed(&slot) {
                return refuse(&format!(
                    "is a `{slot}`, which it did not register among what it writes"
                ));
            }
        }
        Ok(())
    }
}

// ---- putting the core rows in the place of the calls -------------------------------------------

/// Where the generated lines of a document came from.
#[derive(Debug, Clone, Default)]
pub(crate) struct Generated {
    /// The length of the text as written: what begins past it was generated.
    written: usize,
    /// Each generated line with its origin, its text and the declaration that wrote it.
    lines: Vec<(Range, Range, String, String)>,
    pub calls: Vec<CallReport>,
    /// The whole document in core rows.
    pub core: String,
    /// What keeps a call or a `Use DSL extension` row from being read.
    pub refused: Vec<Diagnostic>,
}

impl Generated {
    fn line(&self, range: Range) -> Option<&(Range, Range, String, String)> {
        let inside = |line: &&(Range, Range, String, String)| {
            line.0.start <= range.start && range.start <= line.0.end
        };
        (range.start >= self.written)
            .then(|| self.lines.iter().find(inside))
            .flatten()
    }

    /// The place in the text as written.
    pub fn range(&self, range: Range) -> Range {
        self.line(range).map_or(range, |(_, origin, ..)| *origin)
    }

    /// A finding at the place in the text as written, saying which generated row it is in.
    pub fn place(&self, diagnostic: Diagnostic) -> Diagnostic {
        let mut out = diagnostic;
        if let Some((_, origin, text, by)) = self.line(out.range).cloned() {
            out.range = origin;
            out.message = format!("{} (in `{text}`, which {by} writes)", out.message);
        }
        out.suggestions.retain(|s| self.line(s.range).is_none());
        for Related { range, message } in &mut out.related {
            if let Some((_, origin, text, by)) = self.line(*range).cloned() {
                *range = origin;
                *message = format!("{message}, in `{text}`, which {by} writes");
            }
        }
        out
    }
}

/// The ids `Use DSL extension` rows name, with their places.
fn used(document: &Document) -> Vec<(String, Range)> {
    let clean = &document.clean;
    let rows = document.items.iter().filter_map(|item| match item {
        Item::Row(row) if row.value.is_none() && is_use_row(row.range.text(clean)) => Some(row),
        _ => None,
    });
    rows.filter_map(|row| {
        let id = *pieces(clean, row.range).get(3)?;
        Some((id.text(clean).to_string(), id))
    })
    .collect()
}

/// The extensions in force for a document, and what is wrong with those it names.
pub(crate) fn in_force(document: &Document, host: &dyn Host) -> (Vec<Extension>, Vec<Diagnostic>) {
    let mut out = host.bundled();
    let mut found = Vec::new();
    for (id, at) in used(document) {
        if out.iter().any(|e| e.id == id) {
            continue;
        }
        let read = host.extension(&id).and_then(|extension| {
            let mut others = out.iter();
            match others.find_map(|other| Some((&other.id, extension.meets(other)?))) {
                Some((other, why)) => Err(format!("it cannot stand beside `{other}`: {why}")),
                None => Ok(extension),
            }
        });
        match read {
            Ok(extension) => out.push(extension),
            Err(message) => found.push(Diagnostic::error(
                "extension",
                at,
                format!("`{id}` cannot be used: {message}"),
            )),
        }
    }
    (out, found)
}

/// Puts the core rows of each call in its place. The document that comes back is the one written
/// where there is no call.
pub(crate) fn expand(
    document: Document,
    host: &dyn Host,
) -> (Document, Option<Generated>, Vec<Diagnostic>) {
    let (extensions, mut found) = in_force(&document, host);
    let mut calls = calls(&document, &extensions);
    if calls.is_empty() && used(&document).is_empty() {
        return (document, None, found);
    }
    let clean = &document.clean;
    let mut generated = Generated {
        written: document.source.len(),
        ..Generated::default()
    };
    // The items that go in before each item, and the text they are read from.
    let mut inserted: BTreeMap<usize, Vec<Item>> = BTreeMap::new();
    let mut texts: BTreeMap<usize, String> = BTreeMap::new();
    let mut source = document.source.clone();
    let mut cleaned = document.clean.clone();
    let mut gone: BTreeSet<usize> = BTreeSet::new();
    for call in &mut calls {
        gone.extend(call.items.clone());
        let arguments = call.arguments(clean);
        found.append(&mut call.diagnostics);
        let Some(arguments) = arguments else {
            continue;
        };
        let by = format!(
            "`{}` of {} {}",
            call.registration.shown(),
            call.extension.id,
            call.extension.version
        );
        let answer = host
            .expand_call(&call.extension.id, &call.registration.id, &arguments)
            .and_then(|written| call.hold(&written, &arguments).map(|()| written));
        let written = match answer {
            Ok(written) => written,
            Err(message) => {
                let message = format!("the module of {by}: {message}");
                found.push(Diagnostic::error("extension", call.heading, message));
                continue;
            }
        };
        // Rows under a sub-heading go last, or the author's rows after the call would be its.
        let nested = call.registration.within.is_some();
        let split = written
            .iter()
            .position(|w| nested && w.kind == WrittenKind::Group)
            .unwrap_or(written.len());
        for (at, lines) in [
            (call.items.start, &written[..split]),
            (call.section_end, &written[split..]),
        ] {
            let mut text = String::new();
            for line in lines {
                let start = source.len() + text.len();
                let words = line.text.trim();
                let range = Range::new(start, start + words.len());
                let origin = call.place(line.of.as_ref());
                generated
                    .lines
                    .push((range, origin, words.into(), by.clone()));
                text.push_str(words);
                text.push('\n');
            }
            let read = syntax::read(&text).shifted(source.len());
            source.push_str(&text);
            cleaned.push_str(&text);
            inserted.entry(at).or_default().extend(read);
            texts.entry(at).or_default().push_str(&text);
        }
        generated.calls.push(CallReport {
            extension: call.extension.id.clone(),
            version: call.extension.version.clone(),
            declaration: call.registration.id.clone(),
            line: crate::diagnostic::Position::of(&document.source, call.heading.start).line,
            arguments,
            rows: written.iter().map(|w| w.text.trim().into()).collect(),
        });
    }
    generated.core = core(&document, &gone, &texts);
    let mut items = Vec::new();
    for at in 0..=document.items.len() {
        items.extend(inserted.remove(&at).unwrap_or_default());
        if let Some(item) = document.items.get(at).filter(|_| !gone.contains(&at)) {
            let uses = matches!(item, Item::Row(row) if row.value.is_none()
                && is_use_row(row.range.text(clean)));
            if !uses {
                items.push(item.clone());
            }
        }
    }
    let expanded = Document {
        source,
        clean: cleaned,
        items,
    };
    generated.refused.clone_from(&found);
    (expanded, Some(generated), found)
}

/// The document with the calls' lines replaced, laid out again.
fn core(document: &Document, gone: &BTreeSet<usize>, texts: &BTreeMap<usize, String>) -> String {
    let source = &document.source;
    let mut out = String::new();
    for at in 0..=document.items.len() {
        if let Some(text) = texts.get(&at) {
            out.push_str(text);
        }
        let Some(item) = document.items.get(at) else {
            break;
        };
        let (range, comment) = match item {
            Item::Blank => {
                if !gone.contains(&at) {
                    out.push('\n');
                }
                continue;
            }
            // What is said about a call is still said about its rows.
            Item::Comment(range) => (*range, None),
            Item::Heading(line) => (line.range, line.comment),
            Item::Row(row) => (row.range, row.comment),
        };
        let uses = is_use_row(range.text(&document.clean));
        if uses || gone.contains(&at) && !matches!(item, Item::Comment(_)) {
            if let Some(comment) = comment {
                out.push_str(comment.text(source));
                out.push('\n');
            }
            continue;
        }
        let end = comment.map_or(range.end, |c| c.end);
        out.push_str(&source[range.start..end]);
        out.push('\n');
    }
    crate::format::format(&out).text
}

/// What each line of a call is, by where the line begins, with the cells of its table.
pub(crate) fn parts(
    document: &Document,
    extensions: &[Extension],
) -> BTreeMap<usize, (Part, bool)> {
    let calls = calls(document, extensions);
    let parts = calls.iter().flat_map(|call| {
        let nested = call.registration.within.is_some();
        let parts = call.parts.iter();
        parts.map(move |(range, part)| (range.start, (*part, nested)))
    });
    parts.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, kind: FieldKind) -> Field {
        Field {
            name: name.into(),
            key: name.to_lowercase(),
            kind,
            default: None,
            minimum: None,
            above: None,
            words: Vec::new(),
            description: None,
        }
    }

    fn extension(heading: &str) -> Extension {
        Extension {
            id: "lab.x".into(),
            version: "1".into(),
            description: "x".into(),
            declarations: vec![Registration {
                id: "x".into(),
                description: "x".into(),
                heading: heading.into(),
                within: None,
                rows: vec![field("Rate", FieldKind::Expression)],
                table: None,
                writes: vec!["Outputs".into()],
            }],
        }
    }

    #[test]
    fn a_heading_of_the_language_cannot_be_taken() {
        assert!(extension("Transit {a} to {b}").validate().is_ok());
        for taken in [
            "Model {x}",
            "Outputs of {x}",
            "Individual {x}",
            "State {x}",
            "Connect {a} -> {b}",
            "Use DSL extension {x}",
            "{x} first",
        ] {
            assert!(extension(taken).validate().is_err(), "{taken}");
        }
    }

    #[test]
    fn a_field_that_cannot_be_held_to_is_refused() {
        let mut wrong = extension("Transit {a}");
        wrong.declarations[0]
            .rows
            .push(field("rate", FieldKind::Name));
        assert!(wrong.validate().unwrap_err().contains("twice"));
        let mut wrong = extension("Transit {a}");
        wrong.declarations[0].rows[0].minimum = Some(1.0);
        assert!(wrong.validate().unwrap_err().contains("bound"));
        let mut wrong = extension("Transit {a}");
        let mut count = field("Count", FieldKind::Integer);
        count.default = Some("two".into());
        wrong.declarations[0].rows.push(count);
        assert!(wrong.validate().unwrap_err().contains("default"));
    }

    #[test]
    fn a_number_keeps_its_digits_and_its_bounds() {
        let mut number = field("Cut", FieldKind::Number);
        assert_eq!(number.read(" 2.50 ").unwrap(), json!("2.50"));
        assert!(number.read("inf").is_err());
        number.above = Some(0.0);
        assert!(number.read("0").unwrap_err().contains("not above 0"));
    }
}
