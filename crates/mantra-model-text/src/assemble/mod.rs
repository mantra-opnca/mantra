//! From the lines of a document to the package it says.
//!
//! Two passes over the sections. The first ([`sections`]) collects every name, so a use may come
//! before its declaration and an unfinished declaration still declares its name. The second reads
//! each section into the package's JSON, one file per kind of section:
//!
//! - [`parameters`]: parameters, individual parameters, inputs, outputs and covariates;
//! - [`variability`]: random-effect blocks, their spread and structure;
//! - [`components`]: closed-form components and differential equations;
//! - [`endpoints`]: `Observe` sections and their likelihood;
//! - [`fields`]: rows read through the spelling table or the grammar's schema, which the others
//!   share, and every rare section, which needs nothing else;
//! - [`metadata`]: what the package carries beside the model;
//! - [`composition`]: a document that puts models of other files together;
//! - [`accessories`]: the requests, recipes and builds of the document, which are in no package.
//!
//! [`typed`] then holds each declaration to its grammar type. A declaration that cannot be read is
//! reported once and stands in as a placeholder: what refers to it is checked, and no package
//! comes of it. Order in the document is order in the package, whatever heading a declaration sits
//! under.

mod accessories;
mod components;
mod composition;
mod endpoints;
mod fields;
mod metadata;
mod names;
mod parameters;
mod sections;
mod typed;
mod variability;

use std::collections::BTreeMap;

use mantra_authoring::expression_text::{self, node, TextError, KEYWORDS};
use serde_json::{json, Map, Value};

use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::rows::{self, Names};
use crate::syntax::{trim, unit_end, Document, HeadingLine, Row};
use crate::vocabulary::{nearest, normal, quoted, Accessory, Heading};

pub(crate) use accessories::{Accessories, Beside, Content, Hold, Selection, FACTOR_BEGINS};
pub(crate) use composition::{Draft, CUMULATIVE, EXPOSURE};
pub(crate) use metadata::{json_of, json_text};
use names::closed_form_states;
pub(crate) use names::names_of;

/// A name the document declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    /// `parameter`, `random_effect`, `individual`, `covariate`, `state`, `block`, `component`,
    /// `output`, `input`, `endpoint`, `model`, `child`, `exposure`, or the section key of any other declaration.
    pub class: &'static str,
    pub id: String,
    pub range: Range,
}

/// Where a path of the package was written, with the row's key where a row gave it.
#[derive(Debug, Clone)]
pub(crate) struct Place {
    /// A path as `scientific_model.parameters[id=CL].unit`.
    pub path: String,
    pub range: Range,
    /// The key of the row that gave it, for a message that names the row.
    pub key: Option<String>,
}

/// What a document says, read as far as it can be.
pub(crate) struct Assembly {
    /// The package as JSON, placeholders included.
    pub document: Value,
    /// Whether `Capabilities` was given.
    pub requires: bool,
    pub places: Vec<Place>,
    pub declared: Vec<Declared>,
    pub diagnostics: Vec<Diagnostic>,
    /// The `Model` heading, or the start of the text.
    pub root: Range,
    /// Whether the document says no model of its own and expands one another file pins.
    pub rootless: bool,
    pub accessories: Accessories,
    /// What a composition says, which has no package before its children are read.
    pub composition: Option<Draft>,
}

/// A heading with the rows under it.
struct Section<'d> {
    line: &'d HeadingLine,
    /// The name after the heading, where it has one that can be read.
    id: Option<String>,
    rows: Vec<&'d Row>,
}

impl<'d> Section<'d> {
    /// The first row whose key is `name`, in any case and spacing.
    fn row(&self, clean: &str, name: &str) -> Option<&'d Row> {
        self.rows
            .iter()
            .find(|row| normal(row.key.text(clean)) == name)
            .copied()
    }

    /// Every key the section gives, for a field that is reported missing only where no row tried.
    fn keys(&self, clean: &str) -> Vec<String> {
        self.rows
            .iter()
            .map(|row| normal(row.key.text(clean)))
            .collect()
    }
}

/// The state both passes share.
struct Assembler<'d> {
    /// The text with its comments blanked, so every range is one of the file's.
    clean: &'d str,
    /// The names an expression may read.
    names: Names,
    places: Vec<Place>,
    declared: Vec<Declared>,
    diagnostics: Vec<Diagnostic>,
    /// What is wrong in a section beside the model.
    aside: Vec<Diagnostic>,
    /// The rows above the first heading.
    preamble: Vec<&'d Row>,
    /// The keys the section being read has given, each under its sub-heading.
    seen: BTreeMap<String, Range>,
}

/// Reads a document's lines as a package, with everything found wrong on the way.
pub(crate) fn assemble(document: &Document) -> Assembly {
    let mut a = Assembler {
        clean: &document.clean,
        names: Names::default(),
        places: Vec::new(),
        declared: Vec::new(),
        diagnostics: Vec::new(),
        aside: Vec::new(),
        preamble: Vec::new(),
        seen: BTreeMap::new(),
    };
    let sections = a.sections(document);
    if composition::is_composition(&sections) {
        return a.composed(&sections);
    }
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

/// What stands where an expression could not be read; no package is built from it.
fn placeholder() -> Value {
    json!({"op": "constant", "value": 1.0})
}

/// Reporting, and the values every section reads: names, numbers and expressions.
impl<'d> Assembler<'d> {
    /// Keeps a diagnostic.
    pub(super) fn report(&mut self, diagnostic: Diagnostic) {
        self.diagnostics.push(diagnostic);
    }

    /// Keeps an error that needs no suggestion and no second place.
    pub(super) fn error(&mut self, code: &str, range: Range, message: impl Into<String>) {
        self.report(Diagnostic::error(code, range, message));
    }

    /// Records where a path of the package was written.
    pub(super) fn place(&mut self, path: impl Into<String>, range: Range, key: Option<&str>) {
        self.places.push(Place {
            path: path.into(),
            range,
            key: key.map(String::from),
        });
    }

    /// Declares a name, or reports the one already declared.
    pub(super) fn declare(&mut self, class: &'static str, id: &str, range: Range) -> bool {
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
    pub(super) fn unreadable(&mut self, base: Range, error: TextError) {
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
    pub(super) fn name(&mut self, range: Range) -> Option<String> {
        match rows::name(range.text(self.clean)) {
            Ok(name) => Some(name),
            Err(error) => {
                self.error("name", range, error.message);
                None
            }
        }
    }

    /// Names between commas in `range`, each with its own range.
    pub(super) fn names(&mut self, range: Range) -> Vec<(String, Range)> {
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

    /// A finite number written in `range`; `inf` and `nan` are not numbers here.
    pub(super) fn number(&mut self, range: Range) -> Option<f64> {
        let text = range.text(self.clean);
        let number = text.parse::<f64>().ok().filter(|x| x.is_finite());
        if number.is_none() || text.starts_with(|c: char| c.is_ascii_alphabetic()) {
            self.error("not_a_number", range, format!("`{text}` is not a number"));
            return None;
        }
        number
    }

    /// An expression written in `range`, or the placeholder where it cannot be read.
    pub(super) fn expression(&mut self, range: Range) -> Value {
        match expression_text::parse_value(range.text(self.clean), &self.names) {
            Ok(value) => value,
            Err(error) => {
                self.unreadable(range, error);
                placeholder()
            }
        }
    }

    /// Whether an error, notes aside, was reported since there were `before` diagnostics.
    fn failed_since(&self, before: usize) -> bool {
        self.diagnostics[before..]
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    /// A key that is no field, with those that are and the nearest of them.
    pub(super) fn unknown_row(&mut self, key: Range, accepted: &[&str]) {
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
}

/// The second pass.
impl<'d> Assembler<'d> {
    /// Reads every section into one package. Closed-form components come first, because they read
    /// no expression and give the states that later expressions may name.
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
        let (root, requires) = self.root(sections, &mut model);
        let mut extensions = Map::new();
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
        self.name_closed_form_states(sections, &model);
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
                Heading::PackageMetadata => a.metadata(section, &mut extensions),
                Heading::Declaration(d) => a.declaration(section, d, model),
                Heading::Accessory(_) | Heading::Build => {}
                Heading::Composition | Heading::Plot(_) => {}
                Heading::Exposure => a.error(
                    "misplaced_section",
                    section.line.range,
                    "an `Exposure` stands in a `Composition`; a model reads a metric of its own \
                     output through `Processed value NAME`",
                ),
            }
        });
        self.typed(&model);
        let accessories = self.accessories(sections);
        Assembly {
            document: json!({
                "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
                "scientific_model": model,
                "data_bindings": [],
                "capability_requirements": requires.clone().unwrap_or_default(),
                "extensions": extensions,
            }),
            requires: requires.is_some(),
            places: self.places,
            declared: self.declared,
            diagnostics: self.diagnostics,
            root,
            rootless: is_rootless(sections),
            accessories,
            composition: None,
        }
    }

    /// Runs one step of the pass over every section, each with no key given yet.
    pub(super) fn each(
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

    /// The `Model` section: the model's id, and what its rows require. A document has one.
    fn root(
        &mut self,
        sections: &[Section<'d>],
        model: &mut Map<String, Value>,
    ) -> (Range, Option<Vec<String>>) {
        let models: Vec<&Section> = sections
            .iter()
            .filter(|s| s.line.heading == Heading::Model)
            .collect();
        let Some(first) = models.first() else {
            let start = Range::new(0, 0);
            if let Some(figure) = sections.first().map(|s| s.line) {
                if let Heading::Plot(_) = figure.heading {
                    let message = "this document is a figure and says no model";
                    self.error("no_model", figure.range, message);
                    return (figure.range, None);
                }
            }
            if !is_rootless(sections) {
                self.error("no_model", start, "a document begins with `Model NAME`");
            }
            model.insert("id".into(), json!("model"));
            return (start, None);
        };
        let root = first.line.range;
        if let Some(second) = models.get(1) {
            self.report(
                Diagnostic::error(
                    "duplicate_model",
                    second.line.range,
                    "a document says one model",
                )
                .related(root, "the first is here"),
            );
        }
        model.insert(
            "id".into(),
            json!(first.id.clone().unwrap_or("model".into())),
        );
        (root, self.model_rows(first))
    }

    /// `Language` and `Capabilities`; the capabilities where the latter is given.
    pub(super) fn model_rows(&mut self, section: &Section<'d>) -> Option<Vec<String>> {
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
                // `Requires` is the older spelling.
                "capabilities" | "requires" => {
                    let names: Vec<String> = if value.text(self.clean) == "nothing" {
                        Vec::new()
                    } else {
                        let names = self.names(value);
                        names.into_iter().map(|(name, _)| name).collect()
                    };
                    if requires.as_ref().is_some_and(|before| *before != names) {
                        let message = "`Capabilities` and its older spelling `Requires` say \
                                       different things; keep one";
                        self.error("duplicate_field", row.range, message);
                    }
                    requires = Some(names);
                }
                _ => self.unknown_row(row.key, &["Language", "Capabilities"]),
            }
        }
        requires
    }

    /// Adds the states of the closed-form components to the names an expression may read. A
    /// component that could not be read still gives the two its finished form most likely has.
    fn name_closed_form_states(&mut self, sections: &[Section<'d>], model: &Map<String, Value>) {
        let individuals = self.names.individuals.iter();
        let closed = json!({
            "components": model["components"],
            "individual_parameters": individuals
                .map(|id| json!({"id": id, "unit": {"symbol": "1"}}))
                .collect::<Vec<_>>(),
        });
        self.names.states.extend(closed_form_states(&closed));
        let unread = sections
            .iter()
            .any(|s| s.line.heading == Heading::Component && model["components"] == json!([]));
        if unread {
            let likely = ["central", "depot"].map(String::from);
            self.names.states.extend(likely);
        }
    }
}

/// Whether a document has builds and recipes alone, its model being one that a source pins.
fn is_rootless(sections: &[Section]) -> bool {
    let expands = Heading::Accessory(Accessory::ExpandModel);
    sections.iter().any(|s| s.line.heading == expands)
        && sections
            .iter()
            .all(|s| s.line.heading.is_beside_the_model())
}

/// A class of [`Declared`] as a message names it.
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
        "child" => "a model of this composition",
        "exposure" => "an exposure",
        _ => "a declaration of this kind",
    }
}

/// Whether a list of declarations has one named `id`.
fn has_id(list: &Value, id: &str) -> bool {
    list.as_array()
        .into_iter()
        .flatten()
        .any(|item| item["id"] == id)
}

/// Adds a declaration to a section of the model.
fn push(model: &mut Map<String, Value>, key: &str, value: Value) {
    let list = model.entry(key).or_insert_with(|| json!([]));
    list.as_array_mut().expect("a list section").push(value);
}

/// Adds a value to a list inside a declaration.
fn push_value(object: &mut Value, key: &str, value: Value) {
    if object.get(key).is_none() {
        object[key] = json!([]);
    }
    object[key].as_array_mut().expect("a list").push(value);
}

/// Whether `matrix` is `n` by `n` and equal to its transpose to the bit, which is what rows of
/// variances and covariances can say. Export writes any other matrix whole.
pub(crate) fn symmetric(matrix: &[Vec<f64>], n: usize) -> bool {
    matrix.len() == n
        && matrix.iter().all(|row| row.len() == n)
        && (0..n).all(|i| (0..i).all(|j| matrix[i][j].to_bits() == matrix[j][i].to_bits()))
}

/// Two effects as a covariance row names them.
pub(crate) fn pair(a: &str, b: &str) -> String {
    format!("{}, {}", quoted(a), quoted(b))
}
