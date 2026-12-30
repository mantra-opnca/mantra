//! From the lines of a document to the package it says.
//!
//! Names are collected first, so a use may come before its declaration and an unfinished
//! declaration still declares its name. A declaration that cannot be read is reported once and
//! stands in as a placeholder: what refers to it is checked, and no package comes of it. Order in
//! the document is order in the package, whatever heading a declaration sits under.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::expression_text::{self, node, Declarations, TextError, KEYWORDS};
use mantra_authoring::grammar_text::{self, Field, FieldShape};
use mantra_model::ScientificModel;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};

use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::forms::{self, Fault, Read};
use crate::rows::{self, Names, Owner};
use crate::spellings;
use crate::syntax::{
    is_dose_row, is_group_row, is_keyword_row, is_state_row, near_group, pieces, trim, unit_end,
    Document, HeadingLine, Item, Row,
};
use crate::vocabulary::{
    label, nearest, normal, phrase, quoted, Declaration, Heading, DECLARATIONS,
};

/// A name the document declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    /// `parameter`, `random_effect`, `individual`, `covariate`, `state`, `block`, `component`,
    /// `output`, `input`, `endpoint`, `model`, or the section key of any other declaration.
    pub class: &'static str,
    pub id: String,
    pub range: Range,
}

/// Where a path of the package was written, with the row's key where a row gave it.
#[derive(Debug, Clone)]
pub(crate) struct Place {
    pub path: String,
    pub range: Range,
    pub key: Option<String>,
}

pub(crate) struct Assembly {
    /// The package as JSON, placeholders included.
    pub document: Value,
    /// Whether `Requires` was given.
    pub requires: bool,
    pub places: Vec<Place>,
    pub declared: Vec<Declared>,
    pub diagnostics: Vec<Diagnostic>,
    /// The `Model` heading, or the start of the text.
    pub root: Range,
}

/// The names bare identifiers are looked up in: what the model declares, and never a covariate
/// that is only read. The assembler and the exporter share it, so what one writes bare the other
/// reads as the same leaf.
pub(crate) fn names_of(model: &Value) -> Names {
    let mut declarations = Declarations::of_value(&json!({
        "parameters": model["parameters"],
        "random_effects": model["random_effects"],
        "individual_parameters": model["individual_parameters"],
        "components": open_components(model),
        "spatial_fields": model["spatial_fields"],
    }));
    declarations.covariates = declared_covariates(model);
    declarations.states.extend(closed_form_states(model));
    let ids = |list: &Value| -> Vec<String> {
        let items = list.as_array().into_iter().flatten();
        items
            .filter_map(|e| e["id"].as_str().map(String::from))
            .collect()
    };
    let mixture = &model["population_mixture"];
    if let Some(id) = mixture["id"].as_str() {
        let classes = ids(&mixture["classes"]);
        declarations.mixtures.insert(id.into(), classes);
    }
    let residuals = model["parameters"].as_array().into_iter().flatten();
    Names {
        declarations,
        residuals: residuals
            .filter(|p| p["role"] == "residual")
            .filter_map(|p| p["id"].as_str().map(String::from))
            .collect(),
    }
}

fn declared_covariates(model: &Value) -> BTreeSet<String> {
    let of = |list: &Value, key: &str| -> Vec<String> {
        list.as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e[key].as_str().map(String::from))
            .collect()
    };
    let mut out: BTreeSet<String> = of(&model["covariates"], "id").into_iter().collect();
    out.extend(of(&model["interface"]["inputs"], "covariate"));
    out
}

fn open_components(model: &Value) -> Value {
    model["components"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] == "generic_ode")
        .cloned()
        .collect()
}

/// The states of a closed-form component: those of the `generic_ode` it solves, which depend on
/// its kind and slots alone, so every expression is a placeholder here.
fn closed_form_states(model: &Value) -> BTreeSet<String> {
    let closed: Vec<&Value> = model["components"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] != "generic_ode")
        .collect();
    if closed.is_empty() {
        return BTreeSet::new();
    }
    let individuals: Vec<Value> = model["individual_parameters"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|p| json!({"id": p["id"], "unit": p["unit"], "expression": placeholder()}))
        .collect();
    let states = Declarations::of_value(&json!({
        "id": "model", "parameters": [], "random_effects": [], "endpoints": [],
        "individual_parameters": individuals, "components": closed,
    }))
    .states;
    if !states.is_empty() {
        return states;
    }
    // A component still being written: the names its finished form could have.
    [
        "central",
        "depot",
        "peripheral_1",
        "peripheral_2",
        "peripheral_3",
    ]
    .map(String::from)
    .into()
}

fn placeholder() -> Value {
    json!({"op": "constant", "value": 1.0})
}

/// Whether a section's rows may stand under sub-headings.
fn has_groups(section: Option<&Section>) -> bool {
    section.is_some_and(|s| matches!(s.line.heading, Heading::Observe | Heading::Declaration(_)))
}

/// Whether a section may declare states and say where a dose goes. A `Component` may turn out to
/// be a closed form, which its own reader finds out.
fn has_states(section: Option<&Section>) -> bool {
    section.is_some_and(|s| {
        matches!(
            s.line.heading,
            Heading::DifferentialEquations | Heading::Component
        )
    })
}

/// What a `State` or `Dose into` row is told where it cannot be read.
const STATES_ELSEWHERE: &str =
    "`State` and `Dose into` rows belong under `Differential equations NAME`";

struct Section<'d> {
    line: &'d HeadingLine,
    id: Option<String>,
    rows: Vec<&'d Row>,
}

pub(crate) struct Assembler<'d> {
    clean: &'d str,
    names: Names,
    places: Vec<Place>,
    declared: Vec<Declared>,
    diagnostics: Vec<Diagnostic>,
    /// The keys the section being read has given, each under its sub-heading.
    seen: BTreeMap<String, Range>,
}

pub(crate) fn assemble(document: &Document) -> Assembly {
    let mut a = Assembler {
        clean: &document.clean,
        names: Names::default(),
        places: Vec::new(),
        declared: Vec::new(),
        diagnostics: Vec::new(),
        seen: BTreeMap::new(),
    };
    let sections = a.sections(document);
    a.package(&sections)
}

/// The end of a value's unit and the range before it: `CL * exp(ETA) [L/h]`.
pub(crate) fn split_unit(clean: &str, value: Range) -> (Range, Option<Range>) {
    let text = value.text(clean);
    if text.ends_with(']') {
        for (i, _) in text.match_indices('[') {
            let before = text[..i].trim_end();
            let operand = before
                .chars()
                .next_back()
                .is_some_and(|c| !"+-*/^,=([{".contains(c));
            if operand && unit_end(clean, value.start + i) == Some(value.end) {
                return (
                    Range::new(value.start, value.start + before.len()),
                    Some(Range::new(value.start + i + 1, value.end - 1)),
                );
            }
        }
    }
    (value, None)
}

/// The state a row's key gives the derivative of: `d(A)/dt`.
pub(crate) fn derivative_of(key: &str) -> Option<&str> {
    let inside = key
        .strip_prefix(['d', 'D'])?
        .trim_start()
        .strip_prefix('(')?;
    let (state, rest) = inside.rsplit_once(')')?;
    let rest: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
    rest.eq_ignore_ascii_case("/dt").then(|| state.trim())
}

/// `positive`, `between 0 and 1`, ... as the grammar's domain.
fn domain(text: &str) -> Option<Value> {
    let words: Vec<String> = text.split_whitespace().map(str::to_lowercase).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let x = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite());
    Some(match words.as_slice() {
        [word @ ("positive" | "nonnegative" | "real")] => json!(word),
        ["between", lower, "and", upper] => {
            json!({"bounded": {"lower": x(lower)?, "upper": x(upper)?}})
        }
        ["greater", "than", lower] => json!({"greater_than": {"lower": x(lower)?}}),
        ["less", "than", upper] => json!({"less_than": {"upper": x(upper)?}}),
        _ => return None,
    })
}

const DOMAINS: &str = "`positive`, `nonnegative`, `real`, `between 0 and 1`, `greater than 0` or \
                       `less than 1`";

/// The rows of a random-effect block, by effect.
#[derive(Default)]
struct Spread {
    effects: Vec<(String, Range)>,
    variances: BTreeMap<String, f64>,
    /// A correlation is kept as one until every variance is known.
    pairs: Vec<Pair>,
    factors: BTreeMap<String, Vec<f64>>,
    others: Option<f64>,
}

struct Pair {
    a: String,
    b: String,
    value: f64,
    correlation: bool,
    range: Range,
}

impl<'d> Assembler<'d> {
    fn report(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.push(diagnostic);
    }

    fn error(&mut self, code: &str, range: Range, message: impl Into<String>) {
        self.report(Diagnostic::error(code, range, message));
    }

    fn place(&mut self, path: impl Into<String>, range: Range, key: Option<&str>) {
        self.places.push(Place {
            path: path.into(),
            range,
            key: key.map(String::from),
        });
    }

    /// Declares a name, or reports the one already declared.
    fn declare(&mut self, class: &'static str, id: &str, range: Range) -> bool {
        let earlier = self
            .declared
            .iter()
            .find(|d| d.class == class && d.id == id);
        if let Some(earlier) = earlier {
            let first = earlier.range;
            self.report(
                Diagnostic::error(
                    "duplicate_declaration",
                    range,
                    format!("`{id}` is already declared as {}", class_words(class)),
                )
                .related(first, "first declared here"),
            );
            return false;
        }
        self.declared.push(Declared {
            class,
            id: id.into(),
            range,
        });
        true
    }

    /// Reports why a text could not be read, at the token its column names.
    fn unreadable(&mut self, base: Range, error: TextError) {
        let start = (base.start + error.column - 1).min(base.end);
        let rest = &self.clean[start..base.end.max(start)];
        let word = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
            .unwrap_or(rest.len());
        let first = rest.chars().next().map_or(0, char::len_utf8);
        let range = Range::new(start, start + word.max(first));
        let token = range.text(self.clean).to_string();
        let undeclared = !token.is_empty()
            && token.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && !KEYWORDS.contains(&token.as_str())
            && node(&token).is_none()
            && !rest[word..].trim_start().starts_with('(');
        let classes = self.names.classes(&token).len();
        let code = match (undeclared, classes) {
            (true, 0) => "undeclared_name",
            (true, 2..) => "ambiguous_name",
            _ => "unreadable",
        };
        let mut diagnostic = Diagnostic::error(code, range, error.message);
        if code == "undeclared_name" {
            let known = self
                .names
                .parameters
                .iter()
                .chain(&self.names.random_effects)
                .chain(&self.names.individuals)
                .chain(&self.names.covariates)
                .chain(&self.names.states)
                .map(String::as_str);
            for name in nearest(&token, known) {
                diagnostic = diagnostic.suggest(range, name);
            }
        }
        self.report(diagnostic);
    }

    /// A name written in `range`.
    fn name(&mut self, range: Range) -> Option<String> {
        match rows::name(range.text(self.clean)) {
            Ok(name) => Some(name),
            Err(error) => {
                self.error("name", range, error.message);
                None
            }
        }
    }

    /// Names between commas in `range`, each with its own range.
    fn names(&mut self, range: Range) -> Vec<(String, Range)> {
        match rows::names(range.text(self.clean)) {
            Ok(names) => names
                .into_iter()
                .map(|(name, offset)| {
                    let start = range.start + offset;
                    let rest = &self.clean[start..range.end];
                    let end = start + rest.find(',').unwrap_or(rest.len());
                    (name, trim(self.clean, Range::new(start, end)))
                })
                .collect(),
            Err(error) => {
                self.unreadable(range, error);
                Vec::new()
            }
        }
    }

    fn number(&mut self, range: Range) -> Option<f64> {
        let text = range.text(self.clean);
        let number = text.parse::<f64>().ok().filter(|x| x.is_finite());
        if number.is_none() || text.starts_with(|c: char| c.is_ascii_alphabetic()) {
            self.error("not_a_number", range, format!("`{text}` is not a number"));
            return None;
        }
        number
    }

    fn expression(&mut self, range: Range) -> Value {
        match expression_text::parse_value(range.text(self.clean), &self.names) {
            Ok(value) => value,
            Err(error) => {
                self.unreadable(range, error);
                placeholder()
            }
        }
    }

    // ---- sections ---------------------------------------------------------------------------

    fn sections(&mut self, document: &'d Document) -> Vec<Section<'d>> {
        let mut out: Vec<Section<'d>> = Vec::new();
        for item in &document.items {
            match item {
                Item::Blank | Item::Comment(_) => {}
                Item::Heading(line) => {
                    if let Some(problem) = &line.problem {
                        let mut diagnostic =
                            Diagnostic::error(problem.code, problem.range, &problem.message);
                        if let Some((range, text)) = &problem.replacement {
                            diagnostic = diagnostic.suggest(*range, text);
                        }
                        self.report(diagnostic);
                    }
                    let id = line.id.and_then(|range| match line.heading {
                        // A model's id is a label no expression reads.
                        Heading::Model if !range.text(self.clean).starts_with('"') => {
                            Some(range.text(self.clean).to_string())
                        }
                        _ => self.name(range),
                    });
                    out.push(Section {
                        line,
                        id,
                        rows: Vec::new(),
                    });
                }
                Item::Row(row) => {
                    if let Some(problem) = &row.problem {
                        self.error(problem.code, problem.range, &problem.message);
                    }
                    let text = row.range.text(self.clean);
                    if normal(text).starts_with("composition ") && row.value.is_none() {
                        self.error(
                            "unsupported",
                            row.range,
                            "a `Composition` document is not read yet (issue #503)",
                        );
                    } else if row.value.is_none()
                        && (!is_keyword_row(text) || is_group_row(text) && !has_groups(out.last()))
                    {
                        if row.problem.is_none() {
                            let mut diagnostic = Diagnostic::error(
                                "not_a_row",
                                row.range,
                                "neither a heading nor a row; a row is written `name = value`",
                            );
                            let near = near_group(text).filter(|_| has_groups(out.last()));
                            if let Some(near) = near {
                                diagnostic = diagnostic.suggest(row.range, near);
                            }
                            self.report(diagnostic);
                        }
                    } else if row.key.start == row.key.end {
                        self.error("not_a_row", row.range, "a name goes before the `=`");
                    } else if row.value.is_none()
                        && (is_state_row(text) || is_dose_row(text))
                        && !has_states(out.last())
                    {
                        self.error("not_a_row", row.range, STATES_ELSEWHERE);
                    } else if let Some(section) = out.last_mut() {
                        section.rows.push(row);
                    } else {
                        self.error("no_heading", row.range, "a row needs a heading above it");
                    }
                }
            }
        }
        out
    }

    /// The first pass: every name, in order.
    fn collect(&mut self, sections: &[Section<'d>]) {
        for section in sections {
            let heading = section.line.heading;
            let id_range = section.line.id.unwrap_or(section.line.range);
            let class = match heading {
                Heading::Model => Some("model"),
                Heading::SubjectVariability | Heading::Variability => Some("block"),
                Heading::Component | Heading::DifferentialEquations => Some("component"),
                Heading::Observe => Some("endpoint"),
                Heading::Declaration(d) if d.id => Some(d.key),
                _ => None,
            };
            if let (Some(class), Some(id)) = (class, &section.id) {
                self.declare(class, id, id_range);
            }
            for row in &section.rows {
                let key = row.key.text(self.clean);
                match heading {
                    Heading::Parameters(role) => {
                        if let Some(id) = self.name(row.key) {
                            self.declare("parameter", &id, row.key);
                            if role == "residual" {
                                self.names.residuals.insert(id.clone());
                            }
                            self.names.parameters.insert(id);
                        }
                    }
                    Heading::IndividualParameters => {
                        if let Some(id) = self.name(row.key) {
                            self.declare("individual", &id, row.key);
                            self.names.individuals.insert(id);
                        }
                    }
                    Heading::Outputs => {
                        if let Some(id) = self.name(row.key) {
                            self.declare("output", &id, row.key);
                        }
                    }
                    Heading::Inputs => {
                        if let Some(id) = self.name(row.key) {
                            self.declare("input", &id, row.key);
                        }
                        if let Some((covariate, range)) = self.input_covariate(row) {
                            self.names.covariates.insert(covariate.clone());
                            if !self.is_declared("covariate", &covariate) {
                                self.declare("covariate", &covariate, range);
                            }
                        }
                    }
                    Heading::Covariates => {
                        let id = pieces(self.clean, row.key).first().copied();
                        if let Some(id) = id.and_then(|r| rows::name(r.text(self.clean)).ok()) {
                            self.names.covariates.insert(id);
                        }
                    }
                    Heading::SubjectVariability | Heading::Variability => {
                        let words = pieces(self.clean, row.key);
                        let form = words.first().map(|w| normal(w.text(self.clean)));
                        let names = match form.as_deref() {
                            Some("variance" | "sd" | "factor") => words
                                .get(1)
                                .map(|first| Range::new(first.start, row.key.end)),
                            Some("effects") => row.value,
                            _ => None,
                        };
                        for (id, range) in names.map(|r| self.names(r)).unwrap_or_default() {
                            if self.names.random_effects.insert(id.clone()) {
                                self.declare("random_effect", &id, range);
                            }
                        }
                    }
                    Heading::DifferentialEquations => {
                        if is_state_row(key) && row.value.is_none() {
                            let (names, _) = self.state_row(row);
                            for (id, range) in self.names(names) {
                                self.declare("state", &id, range);
                                self.names.states.insert(id);
                            }
                        } else if normal(key) == "algebraic" {
                            let ids = self.ids_in(row, "id");
                            self.names.states.extend(ids);
                        } else if normal(key).starts_with("algebraic ") {
                            let id = pieces(self.clean, row.key)[1].text(self.clean);
                            self.names.states.extend(rows::name(id));
                        }
                    }
                    Heading::Declaration(d) if d.key == "population_mixture" => {
                        let words = pieces(self.clean, row.key);
                        let ids = match (normal(words[0].text(self.clean)).as_str(), words.get(1)) {
                            ("class", Some(id)) => {
                                rows::name(id.text(self.clean)).into_iter().collect()
                            }
                            ("classes", None) => self.ids_in(row, "id"),
                            _ => Vec::new(),
                        };
                        let mixture = section.id.clone().unwrap_or_default();
                        let classes = self.names.mixtures.entry(mixture).or_default();
                        for id in ids {
                            if !classes.contains(&id) {
                                classes.push(id);
                            }
                        }
                    }
                    Heading::Declaration(d) if d.key == "spatial_fields" => {
                        self.names.states.extend(section.id.clone());
                        let ids = match (normal(key).as_str(), row.value) {
                            ("coordinate", Some(id)) => {
                                rows::name(id.text(self.clean)).into_iter().collect()
                            }
                            _ => self.ids_in(row, "coordinate"),
                        };
                        self.names.individuals.extend(ids);
                    }
                    _ => {}
                }
            }
        }
    }

    fn is_declared(&self, class: &str, id: &str) -> bool {
        self.declared.iter().any(|d| d.class == class && d.id == id)
    }

    /// Every `field = NAME` in a row, for names a record declares.
    fn ids_in(&self, row: &Row, field: &str) -> Vec<String> {
        let text = row.range.text(self.clean);
        text.match_indices(field)
            .filter(|(i, _)| !text[..*i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
            .filter_map(|(i, _)| {
                let rest = text[i + field.len()..]
                    .trim_start()
                    .strip_prefix('=')?
                    .trim_start();
                let end = rest
                    .find([',', '}', ')', ']', ' ', '\n'])
                    .unwrap_or(rest.len());
                rows::name(&rest[..end]).ok()
            })
            .collect()
    }

    /// `State A, B [mg]`: the names, and the unit they share.
    fn state_row(&self, row: &Row) -> (Range, Option<Range>) {
        let words = pieces(self.clean, row.range);
        let start = words.get(1).map_or(row.range.end, |r| r.start);
        split_unit(self.clean, Range::new(start, row.range.end))
    }

    fn input_covariate(&self, row: &Row) -> Option<(String, Range)> {
        let (value, _) = split_unit(self.clean, row.value?);
        let text = value.text(self.clean);
        let open = text
            .find('(')
            .filter(|i| text[..*i].trim() == "covariate")?;
        let inside = text.strip_suffix(')')?;
        let range = trim(
            self.clean,
            Range::new(value.start + open + 1, value.start + inside.len()),
        );
        Some((rows::name(range.text(self.clean)).ok()?, range))
    }

    // ---- the package ------------------------------------------------------------------------

    fn package(mut self, sections: &[Section<'d>]) -> Assembly {
        self.collect(sections);
        let mut model = Map::new();
        for key in [
            "parameters",
            "random_effects",
            "individual_parameters",
            "components",
            "endpoints",
        ] {
            model.insert(key.into(), json!([]));
        }
        let models: Vec<&Section> = sections
            .iter()
            .filter(|s| s.line.heading == Heading::Model)
            .collect();
        let root = models.first().map_or(Range::new(0, 0), |s| s.line.range);
        let mut requires = None;
        match models.as_slice() {
            [] => self.error("no_model", root, "a document begins with `Model NAME`"),
            [_] => {}
            [_, second, ..] => {
                let range = second.line.range;
                let first = root;
                self.report(
                    Diagnostic::error("duplicate_model", range, "a document says one model")
                        .related(first, "the first is here"),
                );
            }
        }
        if let Some(section) = models.first() {
            model.insert(
                "id".into(),
                json!(section.id.clone().unwrap_or("model".into())),
            );
            requires = self.model_rows(section);
        } else {
            model.insert("id".into(), json!("model"));
        }

        // Closed-form components read no expression, and their states are names below.
        self.each(sections, &mut model, |a, section, model| {
            let kind = match section.line.heading {
                Heading::Component => a.component_kind(section),
                _ => None,
            };
            if let Some(kind) = kind.filter(|kind| kind != "generic_ode") {
                let component = a.component(section, &kind);
                push(model, "components", component);
            }
        });
        self.each(sections, &mut model, |a, section, model| {
            if let Heading::Parameters(role) = section.line.heading {
                a.parameters(section, role, model);
            }
        });
        let closed = json!({
            "components": model["components"],
            "individual_parameters": self
                .names
                .individuals
                .iter()
                .map(|id| json!({"id": id, "unit": {"symbol": "1"}}))
                .collect::<Vec<_>>(),
        });
        self.names.states.extend(closed_form_states(&closed));
        let broken = sections
            .iter()
            .any(|s| s.line.heading == Heading::Component && model["components"] == json!([]));
        if broken {
            self.names
                .states
                .extend(["central", "depot"].map(String::from));
        }

        self.each(sections, &mut model, |a, section, model| {
            match section.line.heading {
                Heading::Model | Heading::Parameters(_) => {}
                Heading::SubjectVariability | Heading::Variability => a.block(section, model),
                Heading::IndividualParameters => a.individuals(section, model),
                Heading::Component => {
                    if a.kind_of(section).as_deref() == Some("generic_ode") {
                        let component = a.equations(section);
                        push(model, "components", component);
                    }
                }
                Heading::DifferentialEquations => {
                    let component = a.equations(section);
                    push(model, "components", component);
                }
                Heading::Inputs => a.inputs(section, model),
                Heading::Outputs => a.outputs(section, model),
                Heading::Covariates => a.covariates(section, model),
                Heading::Observe => a.observe(section, model),
                Heading::Declaration(d) => a.declaration(section, d, model),
            }
        });
        self.typed(&model);
        Assembly {
            document: json!({
                "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
                "scientific_model": model,
                "data_bindings": [],
                "capability_requirements": requires.clone().unwrap_or_default(),
                "extensions": {},
            }),
            requires: requires.is_some(),
            places: self.places,
            declared: self.declared,
            diagnostics: self.diagnostics,
            root,
        }
    }

    fn each(
        &mut self,
        sections: &[Section<'d>],
        model: &mut Map<String, Value>,
        mut read: impl FnMut(&mut Self, &Section<'d>, &mut Map<String, Value>),
    ) {
        for section in sections {
            self.seen.clear();
            read(self, section, model);
        }
    }

    fn model_rows(&mut self, section: &Section<'d>) -> Option<Vec<String>> {
        let mut requires = None;
        for row in &section.rows {
            let Some(value) = row.value else { continue };
            match normal(row.key.text(self.clean)).as_str() {
                "language" => {
                    if value.text(self.clean) != crate::LANGUAGE_VERSION {
                        self.error(
                            "language_version",
                            value,
                            format!(
                                "this MANTRA reads language version {}",
                                crate::LANGUAGE_VERSION
                            ),
                        );
                    }
                }
                "requires" if value.text(self.clean) == "nothing" => requires = Some(Vec::new()),
                "requires" => {
                    let names = self.names(value);
                    requires = Some(names.into_iter().map(|(name, _)| name).collect());
                }
                _ => self.unknown_row(row.key, &["Language", "Requires"]),
            }
        }
        requires
    }

    fn unknown_row(&mut self, key: Range, accepted: &[&str]) {
        let typed = key.text(self.clean);
        let mut diagnostic = Diagnostic::error(
            "unknown_field",
            key,
            format!(
                "`{typed}` is no field here; the fields are {}",
                accepted.join(", ")
            ),
        );
        for name in nearest(&normal(typed), accepted.iter().copied()) {
            diagnostic = diagnostic.suggest(key, name);
        }
        self.report(diagnostic);
    }

    // ---- parameters, effects, expressions ---------------------------------------------------

    fn parameters(&mut self, section: &Section<'d>, role: &str, model: &mut Map<String, Value>) {
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            if has_id(&model["parameters"], &id) {
                continue;
            }
            let path = format!("scientific_model.parameters[id={id}]");
            self.place(&path, row.range, None);
            let mut parameter = json!({"id": id, "value": 1.0, "unit": {"symbol": "1"}, "domain": "real", "role": role});
            if let (Some(value), None) = (row.value, &row.problem) {
                self.parameter(value, row.range, &path, &mut parameter);
            }
            push(model, "parameters", parameter);
        }
    }

    fn parameter(&mut self, value: Range, row: Range, path: &str, parameter: &mut Value) {
        let text = value.text(self.clean);
        let open = text.find('[').map(|i| value.start + i);
        let close = open
            .and_then(|open| unit_end(self.clean, open))
            .filter(|end| *end <= value.end);
        let (Some(open), Some(close)) = (open, close) else {
            self.error(
                "missing_unit",
                value,
                "a parameter is written `NAME = value [unit] domain`; a parameter with no unit is \
                 `[1]`",
            );
            return;
        };
        let number = trim(self.clean, Range::new(value.start, open));
        if number.start == number.end {
            self.error(
                "missing_value",
                row,
                "a starting value goes before the unit",
            );
        } else if let Some(x) = self.number(number) {
            parameter["value"] = json!(x);
        }
        self.place(format!("{path}.value"), number, None);
        let unit = Range::new(open + 1, close - 1);
        parameter["unit"]["symbol"] = json!(unit.text(self.clean));
        self.place(format!("{path}.unit"), unit, None);
        let words = trim(self.clean, Range::new(close, value.end));
        self.place(format!("{path}.domain"), words, None);
        if words.start == words.end {
            let id = parameter["id"].as_str().unwrap_or_default().to_string();
            self.error(
                "missing_domain",
                Range::new(open, close),
                format!("say which values `{id}` may take, after the unit: {DOMAINS}"),
            );
        } else if let Some(domain) = domain(words.text(self.clean)) {
            parameter["domain"] = domain;
        } else {
            self.error(
                "unknown_domain",
                words,
                format!(
                    "`{}` is not a domain; write {DOMAINS}",
                    words.text(self.clean)
                ),
            );
        }
    }

    fn individuals(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            if has_id(&model["individual_parameters"], &id) {
                continue;
            }
            let path = format!("scientific_model.individual_parameters[id={id}]");
            self.place(&path, row.range, None);
            let mut parameter =
                json!({"id": id, "unit": {"symbol": "1"}, "expression": placeholder()});
            if let (Some(value), None) = (row.value, &row.problem) {
                let (expression, unit) = split_unit(self.clean, value);
                self.place(format!("{path}.expression"), expression, None);
                parameter["expression"] = self.expression(expression);
                match unit {
                    Some(unit) => {
                        self.place(format!("{path}.unit"), unit, None);
                        parameter["unit"]["symbol"] = json!(unit.text(self.clean));
                    }
                    None => self.error(
                        "missing_unit",
                        value,
                        format!("end the row with the unit of `{id}`, such as [L/h], or [1]"),
                    ),
                }
            }
            push(model, "individual_parameters", parameter);
        }
    }

    fn inputs(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let mut inputs = Vec::new();
        for row in &section.rows {
            let (Ok(id), Some(value), None) = (
                rows::name(row.key.text(self.clean)),
                row.value,
                &row.problem,
            ) else {
                continue;
            };
            self.place(
                format!("scientific_model.interface.inputs[id={id}]"),
                row.range,
                None,
            );
            match (self.input_covariate(row), split_unit(self.clean, value).1) {
                (Some((covariate, _)), Some(unit)) => inputs.push(
                    json!({"id": id, "covariate": covariate, "unit": {"symbol": unit.text(self.clean)}}),
                ),
                _ => self.error(
                    "input",
                    value,
                    "an input is a covariate with its unit: `covariate(CP) [mg/L]`",
                ),
            }
        }
        extend_interface(model, "inputs", inputs);
    }

    fn outputs(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let mut outputs = Vec::new();
        for row in &section.rows {
            let Ok(id) = rows::name(row.key.text(self.clean)) else {
                continue;
            };
            let path = format!("scientific_model.interface.outputs[id={id}]");
            self.place(&path, row.range, None);
            let mut output = json!({"id": id, "expression": placeholder()});
            if let (Some(value), None) = (row.value, &row.problem) {
                let (expression, unit) = split_unit(self.clean, value);
                self.place(format!("{path}.expression"), expression, None);
                output["expression"] = self.expression(expression);
                if let Some(unit) = unit {
                    output["unit"] = json!({"symbol": unit.text(self.clean)});
                    self.place(format!("{path}.unit"), unit, None);
                }
            }
            outputs.push(output);
        }
        extend_interface(model, "outputs", outputs);
    }

    fn covariates(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let owner = Owner {
            definition: "CovariateDeclaration",
            variant: None,
        };
        let field = field_named(&owner, "imputation");
        for row in &section.rows {
            let words = pieces(self.clean, row.key);
            let (Some(value), None) = (row.value, &row.problem) else {
                continue;
            };
            let [name, what] = words.as_slice() else {
                self.error(
                    "covariate",
                    row.key,
                    "a row here is `NAME imputation = step forward`",
                );
                continue;
            };
            if normal(what.text(self.clean)) != "imputation" {
                self.unknown_row(*what, &["imputation"]);
                continue;
            }
            let Some(id) = self.name(*name) else { continue };
            if has_id(model.get("covariates").unwrap_or(&Value::Null), &id) {
                self.error(
                    "duplicate_field",
                    row.key,
                    format!("`{id}` has an imputation already"),
                );
                continue;
            }
            if !self.is_declared("covariate", &id) {
                self.declare("covariate", &id, *name);
            }
            self.place(
                format!("scientific_model.covariates[id={id}]"),
                row.range,
                None,
            );
            match owner.read(&field, value.text(self.clean), &self.names) {
                Ok(imputation) => push(
                    model,
                    "covariates",
                    json!({"id": id, "imputation": imputation}),
                ),
                Err(error) => self.unreadable(value, error),
            }
        }
    }

    // ---- variability ------------------------------------------------------------------------

    fn block(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.random_effects[id={id}]");
        self.place(&path, section.line.range, None);
        let owner = Owner {
            definition: "RandomEffectBlock",
            variant: None,
        };
        let mut block = json!({ "id": id });
        let mut spread = Spread::default();
        let mut structure = None;
        let mut level = false;
        let mut per = Value::Null;
        let level_path = format!("{path}.level");
        let mut ok = true;
        for row in &section.rows {
            let (Some(value), None) = (row.value, &row.problem) else {
                ok = false;
                continue;
            };
            let before = self.diagnostics.len();
            level |= normal(row.key.text(self.clean)) == "level";
            if self.spelled_row("Level", Some(owner), None, row, &level_path, &mut per) {
                ok &= self.diagnostics.len() == before;
                continue;
            }
            if self.spelled_row(&owner.table(), Some(owner), None, row, &path, &mut block) {
                ok &= self.diagnostics.len() == before;
                continue;
            }
            let words = pieces(self.clean, row.key);
            let form = normal(words[0].text(self.clean));
            let rest = words
                .get(1)
                .map(|first| Range::new(first.start, row.key.end));
            let before = self.diagnostics.len();
            match (form.as_str(), rest) {
                ("variance" | "sd", Some(rest)) => {
                    let effect = self.name(rest);
                    if let (Some(effect), Some(x)) = (effect, self.number(value)) {
                        let variance = if form == "sd" { x * x } else { x };
                        if form == "sd" {
                            self.report(Diagnostic::new(
                                Severity::Note,
                                "resolved_value",
                                value,
                                format!(
                                    "an SD of {} is stored as the variance {}",
                                    rows::number(x),
                                    rows::number(variance)
                                ),
                            ));
                        }
                        if spread.variances.insert(effect.clone(), variance).is_some() {
                            self.error(
                                "duplicate_field",
                                row.key,
                                format!("the spread of `{effect}` is given twice"),
                            );
                        }
                        self.effect(&mut spread, effect, rest);
                    }
                }
                ("covariance" | "correlation", Some(rest)) => {
                    let names = self.names(rest);
                    let value_of = self.number(value);
                    if let ([(a, _), (b, _)], Some(x)) = (names.as_slice(), value_of) {
                        spread.pairs.push(Pair {
                            a: a.clone(),
                            b: b.clone(),
                            value: x,
                            correlation: form == "correlation",
                            range: row.range,
                        });
                    } else if names.len() != 2 && self.diagnostics.len() == before {
                        self.error(
                            "covariance",
                            row.key,
                            format!("`{form}` is between two effects: `{form} ETA_CL, ETA_V = 0`"),
                        );
                    }
                }
                ("factor", Some(rest)) => {
                    if let Some(effect) = self.name(rest) {
                        let mut cells = Vec::new();
                        let mut start = value.start;
                        for piece in value.text(self.clean).split(',') {
                            let cell = Range::new(start, start + piece.len());
                            cells.extend(self.number(trim(self.clean, cell)));
                            start += piece.len() + 1;
                        }
                        spread.factors.insert(effect.clone(), cells);
                        self.effect(&mut spread, effect, rest);
                    }
                }
                ("other", Some(rest)) if normal(rest.text(self.clean)) == "covariances" => {
                    spread.others = self.number(value).filter(|x| *x == 0.0);
                    if spread.others.is_none() && self.diagnostics.len() == before {
                        self.error("covariance", value, "`Other covariances` can only be 0");
                    }
                }
                ("effects", None) => {
                    for (effect, range) in self.names(value) {
                        self.effect(&mut spread, effect, range);
                    }
                }
                ("structure", None) => structure = self.structure(value).map(|s| (s, value)),
                ("level" | "covariance" | "same", None) => {
                    self.field_row(owner, row, value, &path, &mut block);
                }
                _ => {
                    let mut known: Vec<String> = [
                        "variance NAME",
                        "sd NAME",
                        "covariance A, B",
                        "correlation A, B",
                        "Other covariances",
                        "factor NAME",
                        "Structure",
                        "Level",
                        "Effects",
                        "Same",
                    ]
                    .map(String::from)
                    .into();
                    if section.line.heading == Heading::Variability {
                        for key in self.spelled_keys("Level", None) {
                            if !known.contains(&key) {
                                known.push(key);
                            }
                        }
                    }
                    let known: Vec<&str> = known.iter().map(String::as_str).collect();
                    self.unknown_row(row.key, &known);
                }
            }
            ok &= self.diagnostics[before..]
                .iter()
                .all(|d| d.severity != Severity::Error);
        }
        if !per.is_null() && ok {
            match spellings::packed("Level", per) {
                Ok(per) => block["level"] = per,
                Err(message) => {
                    ok = false;
                    self.error("missing_field", section.line.range, message);
                }
            }
            level = true;
        }
        if section.line.heading == Heading::Variability && !level && section.line.problem.is_none()
        {
            ok = false;
            self.error(
                "missing_field",
                section.line.range,
                "say what this block is drawn per with a `Level` row, or write `Subject variability`",
            );
        }
        for (i, (_, range)) in spread.effects.iter().enumerate() {
            self.places.push(Place {
                path: format!("{path}.effects[{i}]"),
                range: *range,
                key: None,
            });
        }
        let effects: Vec<&String> = spread.effects.iter().map(|(effect, _)| effect).collect();
        block["effects"] = json!(effects);
        if ok {
            self.covariance(section, &spread, structure, &mut block);
        }
        if block.get("covariance").is_none() && spread.factors.is_empty() {
            let n = effects.len();
            block["covariance"] = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| json!(f64::from(u8::from(i == j))))
                        .collect::<Value>()
                })
                .collect();
        }
        push(model, "random_effects", block);
    }

    fn effect(&mut self, spread: &mut Spread, effect: String, range: Range) {
        if !spread.effects.iter().any(|(e, _)| *e == effect) {
            spread.effects.push((effect, range));
        }
    }

    /// `dense`, or `blocks (A, B), (C)`.
    fn structure(&mut self, value: Range) -> Option<Value> {
        let text = value.text(self.clean);
        if normal(text) == "dense" {
            return Some(Value::Null);
        }
        let mut blocks: Vec<Vec<String>> = Vec::new();
        let mut rest = text
            .split_once('(')
            .filter(|(word, _)| normal(word) == "blocks")
            .map(|r| r.1);
        while let Some(open) = rest {
            let (inside, after) = open.split_once(')')?;
            blocks.push(
                rows::names(inside)
                    .ok()?
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect(),
            );
            let after = after.trim_start_matches([',', ' ', '\t', '\n', '\r']);
            rest = after.strip_prefix('(');
            if rest.is_none() && !after.is_empty() {
                blocks.clear();
            }
        }
        if blocks.is_empty() {
            self.error(
                "structure",
                value,
                "a structure is `dense` (every covariance is estimated) or `blocks (A, B), (C)` \
                 (covariances between groups are fixed at zero)",
            );
            return None;
        }
        Some(json!({"kind": "block_diagonal", "blocks": blocks}))
    }

    fn covariance(
        &mut self,
        section: &Section<'d>,
        spread: &Spread,
        structure: Option<(Value, Range)>,
        block: &mut Value,
    ) {
        let heading = section.line.range;
        let index = |name: &str| spread.effects.iter().position(|(e, _)| e == name);
        let n = spread.effects.len();
        let whole = block.get("covariance").is_some() || block.get("covariance_cholesky").is_some();
        if structure.is_none() && n > 1 && !whole && spread.factors.is_empty() {
            self.report(
                Diagnostic::error(
                    "structure_not_stated",
                    heading,
                    "say how these effects vary together: `Structure = dense` estimates every \
                     covariance, `Structure = blocks (A, B), (C)` fixes those between groups at zero",
                ),
            );
            return;
        }
        let groups: Option<Vec<Vec<String>>> = structure
            .as_ref()
            .and_then(|(s, _)| serde_json::from_value(s["blocks"].clone()).ok());
        if let Some((structure, range)) = structure.filter(|(s, _)| !s.is_null()) {
            block["structure"] = structure;
            let id = block["id"].as_str().unwrap_or_default();
            let path = format!("scientific_model.random_effects[id={id}].structure");
            self.place(path, range, Some("Structure"));
        }
        if !spread.factors.is_empty() {
            let mut factor = vec![vec![0.0; n]; n];
            for (i, (effect, range)) in spread.effects.iter().enumerate() {
                let cells = spread.factors.get(effect).map_or(&[][..], Vec::as_slice);
                if cells.len() != i + 1 {
                    self.error(
                        "factor",
                        *range,
                        format!(
                            "`factor {effect}` is row {} of a lower triangle: it has {} numbers",
                            i + 1,
                            i + 1
                        ),
                    );
                    return;
                }
                factor[i][..=i].copy_from_slice(cells);
            }
            block["covariance_cholesky"] = json!(factor);
            if spread.variances.is_empty() {
                return;
            }
        }
        if whole {
            return;
        }
        let together = |a: &str, b: &str| {
            groups.as_ref().is_none_or(|groups| {
                groups
                    .iter()
                    .any(|g| g.iter().any(|e| e == a) && g.iter().any(|e| e == b))
            })
        };
        let mut cells: Vec<Vec<Option<f64>>> = vec![vec![None; n]; n];
        for (i, (effect, range)) in spread.effects.iter().enumerate() {
            match spread.variances.get(effect) {
                Some(variance) => cells[i][i] = Some(*variance),
                None => self.error(
                    "missing_field",
                    *range,
                    format!("`{effect}` has no variance"),
                ),
            }
        }
        for pair in &spread.pairs {
            let (Some(i), Some(j)) = (index(&pair.a), index(&pair.b)) else {
                let unknown = if index(&pair.a).is_none() {
                    &pair.a
                } else {
                    &pair.b
                };
                self.error(
                    "undeclared_name",
                    pair.range,
                    format!("`{unknown}` is no effect of this block"),
                );
                continue;
            };
            if i == j || cells[i][j].is_some() {
                self.error(
                    "duplicate_field",
                    pair.range,
                    "this covariance is given twice, or is a variance",
                );
                continue;
            }
            let value = if pair.correlation {
                let (Some(vi), Some(vj)) = (cells[i][i], cells[j][j]) else {
                    continue;
                };
                let covariance = pair.value * (vi * vj).sqrt();
                self.report(Diagnostic::new(
                    Severity::Note,
                    "resolved_value",
                    pair.range,
                    format!(
                        "a correlation of {} is stored as the covariance {}",
                        rows::number(pair.value),
                        rows::number(covariance)
                    ),
                ));
                covariance
            } else {
                pair.value
            };
            if value != 0.0 && !together(&pair.a, &pair.b) {
                self.error(
                    "structural_zero",
                    pair.range,
                    format!(
                        "the structure fixes the covariance of `{}` and `{}` at zero",
                        pair.a, pair.b
                    ),
                );
            }
            cells[i][j] = Some(value);
            cells[j][i] = Some(value);
        }
        let mut unstated = Vec::new();
        for (i, row) in cells.iter().enumerate() {
            for (j, cell) in row[..i].iter().enumerate() {
                let (a, b) = (&spread.effects[j].0, &spread.effects[i].0);
                if cell.is_none() && together(a, b) && spread.others.is_none() {
                    unstated.push(format!("{a}, {b}"));
                }
            }
        }
        if !unstated.is_empty() {
            self.error(
                "covariance_not_stated",
                heading,
                format!(
                    "give a starting value for the covariance of {}; `Other covariances = 0` starts \
                     every one not listed at zero, and each is still estimated",
                    unstated.join("; ")
                ),
            );
        }
        block["covariance"] = cells
            .iter()
            .map(|row| {
                row.iter()
                    .map(|cell| json!(cell.unwrap_or(0.0)))
                    .collect::<Value>()
            })
            .collect();
    }

    // ---- fields through the schema ----------------------------------------------------------

    /// Reads one row as a field of `owner` into `into`; reports a key that is no field.
    /// Reports why a spelling does not take a row.
    fn fault(&mut self, fault: Fault) {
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
    fn spelled_row(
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
    fn spelled_rows(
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
    fn spelled_keys(&self, table: &str, header: Option<Range>) -> Vec<String> {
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

    fn field_row(&mut self, owner: Owner, row: &Row, value: Range, path: &str, into: &mut Value) {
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

    fn field(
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
    fn word(&mut self, field: &Field, value: Range, error: TextError) {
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
    fn required(&mut self, owner: Owner, what: &str, at: Range, value: &Value, given: &[String]) {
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

    fn keys(&self, section: &Section<'d>) -> Vec<String> {
        section
            .rows
            .iter()
            .map(|row| normal(row.key.text(self.clean)))
            .collect()
    }

    fn declaration(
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
        let given = self.keys(section);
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

    // ---- components -------------------------------------------------------------------------

    fn type_row(&self, section: &Section<'d>) -> Option<Range> {
        section
            .rows
            .iter()
            .find(|row| normal(row.key.text(self.clean)) == "type")
            .and_then(|row| row.value)
    }

    fn kind_of(&self, section: &Section<'d>) -> Option<String> {
        let typed = normal(self.type_row(section)?.text(self.clean));
        grammar_text::variants("StructuralComponent")
            .into_iter()
            .find(|kind| normal(kind) == typed)
    }

    /// The kind a `Component` section states, reported where it states none.
    fn component_kind(&mut self, section: &Section<'d>) -> Option<String> {
        let kind = self.kind_of(section);
        if kind.is_none() {
            let kinds: Vec<String> = grammar_text::variants("StructuralComponent")
                .iter()
                .map(|k| phrase(k))
                .collect();
            let list = kinds.join(", ");
            match self.type_row(section) {
                None => self.error(
                    "missing_field",
                    section.line.range,
                    format!("a component needs a `Type`: {list}"),
                ),
                Some(range) => {
                    let typed = range.text(self.clean);
                    let mut diagnostic = Diagnostic::error(
                        "unknown_word",
                        range,
                        format!("`{typed}` is no component type; the types are {list}"),
                    );
                    for near in nearest(typed, kinds.iter().map(String::as_str)) {
                        diagnostic = diagnostic.suggest(range, near);
                    }
                    self.report(diagnostic);
                }
            }
        }
        kind
    }

    /// `Initial A, B = R0_i` into `initial_state`; whether the row was one.
    fn initial_row(&mut self, row: &Row, value: Range, path: &str, component: &mut Value) -> bool {
        let words = pieces(self.clean, row.key);
        if words.len() < 2 || normal(words[0].text(self.clean)) != "initial" {
            return false;
        }
        let states = self.names(Range::new(words[1].start, row.key.end));
        let text = value.text(self.clean);
        let inside = text
            .strip_prefix("individual(")
            .and_then(|t| t.strip_suffix(')'));
        let source = if text.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.') {
            let Some(x) = self.number(value) else {
                return true;
            };
            json!({"source": "literal", "value": x})
        } else {
            match rows::name(inside.unwrap_or(text).trim()) {
                Ok(id) => json!({"source": "individual", "id": id}),
                Err(_) => {
                    self.error(
                        "initial",
                        value,
                        "a state starts at a number or at an individual parameter; give an \
                         expression a name under `Individual parameters`",
                    );
                    return true;
                }
            }
        };
        for (state, range) in states {
            if component["initial_state"].get(&state).is_some() {
                self.error(
                    "duplicate_field",
                    range,
                    format!("`{state}` starts at two values"),
                );
            }
            self.place(
                format!("{path}.initial_state.{state}"),
                value,
                Some("Initial"),
            );
            component["initial_state"][&state] = source.clone();
        }
        true
    }

    fn component(&mut self, section: &Section<'d>, kind: &str) -> Value {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.components[id={id}]");
        self.place(&path, section.line.range, None);
        let owner = Owner {
            definition: "StructuralComponent",
            variant: Some(kind),
        };
        let mut component = json!({"kind": kind, "id": id});
        let mut rest = Vec::new();
        for row in &section.rows {
            let (Some(value), None) = (row.value, &row.problem) else {
                if row.problem.is_none() {
                    self.error("not_a_row", row.range, STATES_ELSEWHERE);
                }
                continue;
            };
            if normal(row.key.text(self.clean)) != "type"
                && !self.initial_row(row, value, &path, &mut component)
            {
                rest.push(*row);
            }
        }
        self.spelled_rows(&owner.table(), owner, &rest, &path, &mut component);
        let given = self.keys(section);
        self.required(
            owner,
            &format!("a {}", phrase(kind)),
            section.line.range,
            &component,
            &given,
        );
        component
    }

    fn equations(&mut self, section: &Section<'d>) -> Value {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.components[id={id}]");
        self.place(&path, section.line.range, None);
        let owner = Owner {
            definition: "StructuralComponent",
            variant: Some("generic_ode"),
        };
        let mut component = json!({"kind": "generic_ode", "id": id});
        let mut states: Vec<(String, Range)> = Vec::new();
        let mut derivatives: BTreeMap<String, (Value, Range)> = BTreeMap::new();
        for row in &section.rows {
            let key = row.key.text(self.clean);
            if row.value.is_none() && is_state_row(key) {
                let (names, unit) = self.state_row(row);
                // The first pass has reported names that cannot be read.
                let readable = match rows::names(names.text(self.clean)) {
                    Ok(_) => self.names(names),
                    Err(_) => Vec::new(),
                };
                for (state, range) in readable {
                    if states.iter().any(|(s, _)| *s == state) {
                        continue;
                    }
                    if let Some(unit) = unit {
                        component["state_units"][&state] = json!({"symbol": unit.text(self.clean)});
                        self.place(format!("{path}.state_units.{state}"), unit, None);
                    }
                    self.place(
                        format!("{path}.compartments[{}]", states.len()),
                        range,
                        None,
                    );
                    states.push((state, range));
                }
                continue;
            }
            if row.value.is_none() && is_dose_row(key) {
                let words = pieces(self.clean, row.key);
                let range = Range::new(words[2].start, row.key.end);
                if component.get("dosing").is_some() {
                    self.error("duplicate_field", row.key, "the dosing is given twice");
                } else if let Some(state) = self.name(range) {
                    self.place(format!("{path}.dosing"), range, Some("Dose into"));
                    component["dosing"] = json!({"mode": "direct", "dose_compartment": state});
                }
                continue;
            }
            let Some(value) = row.value else { continue };
            if let Some(state) = derivative_of(key) {
                let start = row.key.start + key.find('(').map_or(0, |i| i + 1);
                let range = trim(self.clean, Range::new(start, start + state.len()));
                let Some(state) = self.name(range) else {
                    continue;
                };
                let right = if row.problem.is_none() {
                    self.expression(value)
                } else {
                    placeholder()
                };
                if let Some((_, first)) = derivatives.get(&state) {
                    let first = *first;
                    self.report(
                        Diagnostic::error(
                            "duplicate_derivative",
                            row.key,
                            format!("`d({state})/dt` is given twice"),
                        )
                        .related(first, "first given here"),
                    );
                    continue;
                }
                derivatives.insert(state, (right, row.key));
                continue;
            }
            if row.problem.is_some() || normal(key) == "type" {
                continue;
            }
            if !self.initial_row(row, value, &path, &mut component) {
                self.spelled_rows(&owner.table(), owner, &[row], &path, &mut component);
            }
        }
        for (i, (state, range)) in states.iter().enumerate() {
            match derivatives.remove(state) {
                Some((value, key)) => {
                    let value_range = section
                        .rows
                        .iter()
                        .find(|row| row.key == key)
                        .and_then(|row| row.value)
                        .unwrap_or(key);
                    self.place(format!("{path}.derivatives[{i}]"), value_range, None);
                    push_value(&mut component, "derivatives", value);
                }
                None => {
                    self.error(
                        "missing_derivative",
                        *range,
                        format!("`{state}` has no equation: write `d({state})/dt = ...`"),
                    );
                    push_value(&mut component, "derivatives", placeholder());
                }
            }
        }
        for (state, (_, key)) in derivatives {
            let mut diagnostic = Diagnostic::error(
                "undeclared_name",
                key,
                format!("`{state}` is not declared as a state; add it to `State`"),
            );
            for near in nearest(&state, states.iter().map(|(s, _)| s.as_str())) {
                diagnostic = diagnostic.suggest(key, format!("d({near})/dt"));
            }
            self.report(diagnostic);
        }
        component["compartments"] = json!(states.iter().map(|(s, _)| s).collect::<Vec<_>>());
        if component.get("derivatives").is_none() {
            component["derivatives"] = json!([]);
        }
        if states.is_empty() {
            self.error(
                "missing_field",
                section.line.range,
                "declare the states: `State A, B`",
            );
        }
        if component.get("dosing").is_none() && !self.keys(section).contains(&"dosing".into()) {
            self.error(
                "missing_field",
                section.line.range,
                "say where a dose goes: `Dose into A`, or a `Dosing` row",
            );
        }
        component
    }

    // ---- endpoints --------------------------------------------------------------------------

    fn observe(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let id = section.id.clone().unwrap_or_default();
        if has_id(&model["endpoints"], &id) {
            return;
        }
        let path = format!("scientific_model.endpoints[id={id}]");
        self.place(&path, section.line.range, None);
        let owner = Owner {
            definition: "Endpoint",
            variant: None,
        };
        let mut endpoint = json!({ "id": id });
        if let Some(from) = section.line.from {
            self.place(format!("{path}.component"), from, Some("Observe"));
            if let Some(component) = self.name(from) {
                endpoint["component"] = json!(component);
            }
        }
        let find = |a: &Self, name: &str| {
            section
                .rows
                .iter()
                .find(|row| normal(row.key.text(a.clean)) == name)
                .copied()
        };
        let kinds = grammar_text::variants("ObservationLikelihood");
        let row = find(self, "likelihood");
        let mut kind = None;
        if let Some((value, None)) = row.and_then(|row| Some((row.value?, &row.problem))) {
            let text = value.text(self.clean);
            self.place(format!("{path}.likelihood"), value, Some("Likelihood"));
            kind = kinds.iter().find(|k| normal(k) == normal(text)).cloned();
            match &kind {
                Some(kind) => endpoint["likelihood"] = json!({ "kind": kind }),
                None if text.contains('(') => {
                    let law = spellings::table("Law");
                    let parsed = match forms::read_phrase(law, self.clean, value, &self.names) {
                        Ok(law) => Ok(law),
                        Err(_) => {
                            grammar_text::parse_value("ObservationLikelihood", text, &self.names)
                        }
                    };
                    match parsed {
                        Ok(likelihood) => endpoint["likelihood"] = likelihood,
                        Err(error) => self.unreadable(value, error),
                    }
                }
                None => {
                    let phrases: Vec<String> = kinds.iter().map(|k| phrase(k)).collect();
                    let mut diagnostic = Diagnostic::error(
                        "unknown_word",
                        value,
                        format!(
                            "`{text}` is no likelihood; the likelihoods are {}",
                            phrases.join(", ")
                        ),
                    );
                    for near in nearest(text, phrases.iter().map(String::as_str)) {
                        diagnostic = diagnostic.suggest(value, near);
                    }
                    self.report(diagnostic);
                }
            }
        } else if row.is_none() {
            self.error(
                "missing_field",
                section.line.range,
                "say how the measurement varies about its prediction: a `Likelihood` row",
            );
        }
        let mut law_rows: Vec<&Row> = Vec::new();
        for row in &section.rows {
            let key = normal(row.key.text(self.clean));
            match (key.as_str(), row.value) {
                _ if row.problem.is_some() => {}
                ("likelihood", Some(_)) => {
                    if Some(row.range) != find(self, "likelihood").map(|r| r.range) {
                        self.error("duplicate_field", row.key, "`Likelihood` is given twice");
                    }
                }
                ("unit" | "prediction", Some(value)) => {
                    self.field_row(owner, row, value, &path, &mut endpoint);
                }
                _ => law_rows.push(row),
            }
        }
        if let Some(kind) = &kind {
            let law = Owner {
                definition: "ObservationLikelihood",
                variant: Some(kind),
            };
            let table = law.table();
            let at = format!("{path}.likelihood");
            let mut likelihood = endpoint["likelihood"].take();
            self.spelled_rows(&table, law, &law_rows, &at, &mut likelihood);
            endpoint["likelihood"] = spellings::packed(&table, likelihood).unwrap_or_default();
        } else if endpoint.get("likelihood").is_some() {
            for row in law_rows {
                self.unknown_row(row.key, &["Prediction", "Unit", "Likelihood"]);
            }
        }
        let given = self.keys(section);
        if let Some(kind) = &kind {
            let law = Owner {
                definition: "ObservationLikelihood",
                variant: Some(kind),
            };
            let at = row.and_then(|row| row.value).unwrap_or(section.line.range);
            let likelihood = endpoint["likelihood"].clone();
            self.required(
                law,
                &format!("a {} likelihood", phrase(kind)),
                at,
                &likelihood,
                &given,
            );
        }
        if endpoint.get("prediction").is_none() && !given.contains(&"prediction".into()) {
            self.error(
                "missing_field",
                section.line.range,
                "say what is measured: `Prediction = central concentration` or `output(NAME)`",
            );
        }
        push(model, "endpoints", endpoint);
    }

    // ---- the grammar's own types ------------------------------------------------------------

    /// Holds every declaration to its grammar type, so a refusal is placed at the declaration.
    fn typed(&mut self, model: &Map<String, Value>) {
        if self
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
        {
            return;
        }
        fn check<T: DeserializeOwned>(value: &Value) -> Result<(), String> {
            serde_json::from_value::<T>(value.clone())
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
        for (key, value) in model {
            let probe = |item: &Value| -> Result<(), String> {
                // One section alone in an otherwise empty model: the grammar's own reader.
                let mut alone = json!({
                    "id": "model", "parameters": [], "random_effects": [],
                    "individual_parameters": [], "components": [], "endpoints": [],
                });
                alone[key] = item.clone();
                check::<ScientificModel>(&alone)
            };
            let items: Vec<(Value, String)> = match value.as_array() {
                Some(items) => items
                    .iter()
                    .map(|item| {
                        let id = item["id"].as_str().unwrap_or_default();
                        (json!([item]), format!("scientific_model.{key}[id={id}]"))
                    })
                    .collect(),
                None => vec![(value.clone(), format!("scientific_model.{key}"))],
            };
            for (item, path) in items {
                if let Err(message) = probe(&item) {
                    let range = self
                        .places
                        .iter()
                        .find(|p| p.path == path)
                        .map_or(Range::new(0, 0), |p| p.range);
                    // A nested field no row gave, by the row that would give it.
                    let missing = message
                        .strip_prefix("missing field `")
                        .and_then(|rest| rest.split('`').next());
                    let section = DECLARATIONS.iter().find(|d| d.key == key);
                    let tables = [section.map_or("Level", |d| d.definition)];
                    match missing.and_then(|field| spellings::title(&tables, field)) {
                        Some(title) => {
                            self.error("missing_field", range, format!("this needs `{title}`"));
                        }
                        None => self.error("grammar", range, message),
                    }
                }
            }
        }
    }
}

pub(crate) fn class_words(class: &str) -> &str {
    match class {
        "parameter" => "a population parameter",
        "random_effect" => "a random effect",
        "individual" => "an individual parameter",
        "covariate" => "a covariate",
        "state" => "a state",
        "block" => "a random-effect block",
        "component" => "a component",
        "output" => "an output",
        "input" => "an input",
        "endpoint" => "a measurement",
        "model" => "the model",
        _ => "a declaration of this kind",
    }
}

fn field_named(owner: &Owner, name: &str) -> Field {
    owner
        .fields()
        .into_iter()
        .find(|f| f.name == name)
        .expect("the grammar has the field")
}

fn has_id(list: &Value, id: &str) -> bool {
    list.as_array()
        .into_iter()
        .flatten()
        .any(|item| item["id"] == id)
}

fn push(model: &mut Map<String, Value>, key: &str, value: Value) {
    let list = model.entry(key).or_insert_with(|| json!([]));
    list.as_array_mut().expect("a list section").push(value);
}

fn push_value(object: &mut Value, key: &str, value: Value) {
    if object.get(key).is_none() {
        object[key] = json!([]);
    }
    object[key].as_array_mut().expect("a list").push(value);
}

/// Adds ports; an empty heading still declares the interface.
fn extend_interface(model: &mut Map<String, Value>, key: &str, ports: Vec<Value>) {
    let interface = model.entry("interface").or_insert_with(|| json!({}));
    for port in ports {
        push_value(interface, key, port);
    }
}

/// A block's covariance rows: `None` where the matrix has no such form and is written whole.
pub(crate) fn symmetric(matrix: &[Vec<f64>], n: usize) -> bool {
    matrix.len() == n
        && matrix.iter().all(|row| row.len() == n)
        && (0..n).all(|i| (0..i).all(|j| matrix[i][j].to_bits() == matrix[j][i].to_bits()))
}

/// The name in the form a covariance row takes it.
pub(crate) fn pair(a: &str, b: &str) -> String {
    format!("{}, {}", quoted(a), quoted(b))
}
