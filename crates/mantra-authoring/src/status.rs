//! The status of a model under construction (issue #336).
//!
//! An editing arm applies under [`crate::Gate::Load`], so its result may load and not compile.
//! The compiler stops at its first failure and says it in one sentence; this module reads the
//! package document itself and lists every declaration the draft still lacks, each with the path
//! that names it, what was found there, what would be accepted and a command that repairs it.
//!
//! Whether a draft is ready is the production compiler's answer alone: `ready == compiles`. The
//! pass here explains a draft that does not compile and never certifies one. Where it finds
//! nothing and the compiler still refuses, the compiler's message is the one finding, verbatim.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

use crate::rename::{id_positions, IdClass, IdPosition};
use crate::render::Compilation;

/// The placeholder a repair command carries for the model's path; a front end that knows the
/// path writes it in.
pub const MODEL_PLACEHOLDER: &str = "MODEL";

/// One thing a draft lacks or declares wrongly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    /// A stable word for the kind of finding (`no_component`, `undeclared_individual`, `compiler`, ...).
    pub code: String,
    /// Where: a path in the structural diff's form (`scientific_model.endpoints[id=DV].likelihood.sigma_add`).
    pub path: String,
    pub message: String,
    /// The value found at the path, where there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found: Option<Value>,
    /// What would be accepted there, where that is a finite list.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed: Vec<String>,
    /// A command that repairs it, with upper-case placeholders for what only the author knows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repair: Option<String>,
    /// The index of the operation that introduced it, where a list of operations was traced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<usize>,
}

/// What a draft is, apart from whether an edit applied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftStatus {
    /// The package loads against the grammar. Always true of a status that exists: a package
    /// that does not load is refused before any status is read.
    pub loadable: bool,
    /// The production compiler accepts the package.
    pub compiles: bool,
    /// The model can be handed to a command that executes it: exactly `compiles`.
    pub ready: bool,
    /// The compiler's own message, never shortened, where it refuses.
    pub compile_error: Option<String>,
    /// Declarations the draft names and does not have.
    pub missing: Vec<Finding>,
    /// Declarations the draft has that the compiler refuses.
    pub invalid: Vec<Finding>,
    /// Declarations nothing reads. Never an error: a model is built in steps.
    pub unread: Vec<Finding>,
    /// The repair commands, in order, each once.
    pub next: Vec<String>,
}

impl DraftStatus {
    /// The findings that explain why the draft does not compile.
    pub fn blocking(&self) -> impl Iterator<Item = &Finding> {
        self.missing.iter().chain(&self.invalid)
    }

    /// One or two lines for a person: what state the draft is in and what to run next.
    pub fn summary(&self) -> String {
        if self.ready {
            return "model: compiles".into();
        }
        let mut out = format!(
            "draft: does not compile; {} missing, {} invalid",
            self.missing.len(),
            self.invalid.len()
        );
        match self.blocking().next() {
            Some(first) => {
                out.push_str(&format!("\n  first: {} ({})", first.message, first.path));
            }
            None => {
                if let Some(error) = &self.compile_error {
                    out.push_str(&format!("\n  compiler: {error}"));
                }
            }
        }
        if let Some(next) = self.next.first() {
            out.push_str(&format!("\n  next: {next}"));
        }
        out
    }

    /// The status with `MODEL` in every repair command replaced by `path`.
    pub fn for_model(mut self, path: &str) -> Self {
        let quoted = if path.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | '+' | ':' | '~')
        }) && !path.is_empty()
        {
            path.to_string()
        } else {
            format!("'{}'", path.replace('\'', "'\\''"))
        };
        let place = |text: &mut String| {
            *text = text.replacen(&format!(" {MODEL_PLACEHOLDER}"), &format!(" {quoted}"), 1);
        };
        for finding in self
            .missing
            .iter_mut()
            .chain(&mut self.invalid)
            .chain(&mut self.unread)
        {
            if let Some(repair) = &mut finding.repair {
                place(repair);
            }
        }
        self.next.iter_mut().for_each(place);
        self
    }
}

/// `$.scientific_model.components[0].clearance` as the diff writes it:
/// `scientific_model.components[id=PK].clearance`.
pub(crate) fn id_path(document: &Value, path: &str) -> String {
    let mut out = String::new();
    let mut at = Some(document);
    let rest = path.strip_prefix("$.").unwrap_or(path);
    for segment in rest.split('.') {
        let (key, indexes) = match segment.find('[') {
            Some(i) => (&segment[..i], &segment[i..]),
            None => (segment, ""),
        };
        if !out.is_empty() {
            out.push('.');
        }
        out.push_str(key);
        at = at.and_then(|v| v.get(key));
        for index in indexes.split('[').filter(|s| !s.is_empty()) {
            let index = index.trim_end_matches(']');
            let item = index
                .parse::<usize>()
                .ok()
                .and_then(|i| at.and_then(|v| v.get(i)));
            match item.and_then(|v| v.get("id")).and_then(Value::as_str) {
                Some(id) => out.push_str(&format!("[id={id}]")),
                None => out.push_str(&format!("[{index}]")),
            }
            at = item;
        }
    }
    out
}

/// The path with array positions removed: `scientific_model.components.clearance`.
fn shape(path: &str) -> String {
    let rest = path.strip_prefix("$.").unwrap_or(path);
    let mut out = String::new();
    let mut depth = 0usize;
    for c in rest.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// Whether the string at `shape` declares the id it holds.
fn declares(shape: &str, class: IdClass) -> bool {
    matches!(
        (shape, class),
        ("scientific_model.parameters.id", IdClass::Parameter)
            | ("scientific_model.random_effects.id", IdClass::Block)
            | (
                "scientific_model.random_effects.effects",
                IdClass::RandomEffect
            )
            | (
                "scientific_model.individual_parameters.id",
                IdClass::Individual
            )
            | ("scientific_model.components.id", IdClass::Component)
            | ("scientific_model.components.compartments", IdClass::State)
            | ("scientific_model.endpoints.id", IdClass::Endpoint)
            | ("scientific_model.covariates.id", IdClass::Covariate)
            | ("scientific_model.interface.outputs.id", IdClass::Output)
            | ("scientific_model.id", IdClass::Model)
    )
}

fn class_code(class: IdClass) -> &'static str {
    match class {
        IdClass::Parameter => "parameter",
        IdClass::RandomEffect => "random_effect",
        IdClass::Individual => "individual",
        IdClass::Block => "block",
        IdClass::State => "state",
        IdClass::Component => "component",
        IdClass::Endpoint => "endpoint",
        IdClass::Covariate => "covariate",
        IdClass::Output => "output",
        IdClass::Model => "model",
    }
}

/// The command that declares `id` in `class`, read at `shape`.
fn declaring_command(class: IdClass, id: &str, shape: &str) -> Option<String> {
    let m = MODEL_PLACEHOLDER;
    Some(match class {
        IdClass::Parameter => {
            let role = if shape.contains(".likelihood") {
                "residual"
            } else {
                "structural"
            };
            format!("mantra model add-parameter {m} {id} VALUE --unit UNIT --role {role}")
        }
        IdClass::RandomEffect => {
            format!("mantra model add-effect {m} {id} --block BLOCK --variance VARIANCE")
        }
        IdClass::Individual => {
            format!("mantra model add-individual {m} {id} --unit UNIT --expression EXPRESSION")
        }
        IdClass::Component => format!("mantra model add-component {m} KIND {id} --set FIELD=VALUE"),
        IdClass::Endpoint => format!(
            "mantra model add-endpoint {m} {id} --component COMPONENT --prediction PREDICTION \
             --likelihood KIND"
        ),
        IdClass::Output => {
            format!("mantra model add-output {m} {id} --expression EXPRESSION --unit UNIT")
        }
        IdClass::Block | IdClass::State | IdClass::Covariate | IdClass::Model => return None,
    })
}

/// Every reference of the document to an id its class does not declare. A covariate is declared
/// by being read and a block by its own entry, so neither is ever missing; a state is checked
/// only where a component declares its compartments.
pub(crate) fn undeclared_references(document: &Value) -> Vec<Finding> {
    let positions = id_positions(document);
    let mut declared: BTreeMap<&'static str, BTreeSet<&str>> = BTreeMap::new();
    for IdPosition { path, class, id } in &positions {
        if declares(&shape(path), *class) {
            declared.entry(class_code(*class)).or_default().insert(id);
        }
    }
    let empty = BTreeSet::new();
    let mut out = Vec::new();
    for IdPosition { path, class, id } in &positions {
        let shape = shape(path);
        if declares(&shape, *class) {
            continue;
        }
        let known = declared.get(class_code(*class)).unwrap_or(&empty);
        let checked = match class {
            IdClass::Covariate | IdClass::Block | IdClass::Model => false,
            IdClass::State => !known.is_empty(),
            _ => true,
        };
        if !checked || known.contains(id.as_str()) {
            continue;
        }
        out.push(Finding {
            code: format!("undeclared_{}", class_code(*class)),
            path: id_path(document, path),
            message: format!("`{id}` is read here and is no declared {}", class.word()),
            found: Some(json!(id)),
            allowed: known.iter().map(|s| s.to_string()).collect(),
            repair: declaring_command(*class, id, &shape),
            operation: None,
        });
    }
    out
}

/// Whether `message` holds `id` as a whole word.
fn mentions(message: &str, id: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    !id.is_empty()
        && message.match_indices(id).any(|(at, _)| {
            !message[..at].chars().next_back().is_some_and(word)
                && !message[at + id.len()..].chars().next().is_some_and(word)
        })
}

/// The declaration a compiler message is about, where it names one after its class's word
/// (`individual parameter CL_i`, `endpoint DV`): its class, id and path. The compiler's errors
/// carry no path; this reads only what its sentence says, and says nothing where it names none.
fn named_declaration(document: &Value, message: &str) -> Option<(IdClass, String, String)> {
    let mut best: Option<(usize, IdClass, String, String)> = None;
    for IdPosition { path, class, id } in id_positions(document) {
        if !declares(&shape(&path), class) {
            continue;
        }
        let words: &[&str] = match class {
            IdClass::Individual => &["individual parameter"],
            IdClass::Parameter => &["population parameter", "fixed parameter", "parameter"],
            IdClass::RandomEffect => &["random effect"],
            IdClass::Component => &["component"],
            IdClass::Endpoint => &["endpoint"],
            IdClass::Block => &["block"],
            IdClass::Output => &["output port", "output"],
            IdClass::State | IdClass::Covariate | IdClass::Model => continue,
        };
        for word in words {
            for form in [format!("{word} {id}"), format!("{word} `{id}`")] {
                if let Some(at) = message.find(&form) {
                    let end = at + form.len();
                    let whole = !message[end..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_alphanumeric() || c == '_');
                    // `parameter X` inside `individual parameter X` is the individual's.
                    let longer = best.as_ref().is_some_and(|(len, ..)| *len >= form.len());
                    if whole && !longer {
                        let declared = match class {
                            // An effect is declared inside its block's list.
                            IdClass::RandomEffect => id_path(document, &path),
                            _ => id_path(document, path.trim_end_matches(".id")),
                        };
                        best = Some((form.len(), class, id.clone(), declared));
                    }
                }
            }
        }
    }
    best.map(|(_, class, id, path)| (class, id, path))
}

fn unread(document: &Value) -> Vec<Finding> {
    let positions = id_positions(document);
    let read: BTreeSet<(&'static str, &str)> = positions
        .iter()
        .filter(|p| !declares(&shape(&p.path), p.class))
        .map(|p| (class_code(p.class), p.id.as_str()))
        .collect();
    positions
        .iter()
        .filter(|p| {
            matches!(
                p.class,
                IdClass::Parameter | IdClass::RandomEffect | IdClass::Individual
            ) && declares(&shape(&p.path), p.class)
                && !read.contains(&(class_code(p.class), p.id.as_str()))
        })
        .map(|p| Finding {
            code: format!("unread_{}", class_code(p.class)),
            path: id_path(document, &p.path),
            message: format!(
                "{} `{}` is declared and nothing reads it",
                p.class.word(),
                p.id
            ),
            found: None,
            allowed: Vec::new(),
            repair: None,
            operation: None,
        })
        .collect()
}

/// The status of the package `document` (a loaded package's serialized form), given what
/// compiling it said.
pub fn draft_status(document: &Value, compilation: &Compilation) -> DraftStatus {
    let compiles = compilation.compile_error.is_none();
    let model = &document["scientific_model"];
    let count = |key: &str| model[key].as_array().map_or(0, Vec::len);
    let mut missing = Vec::new();
    let mut invalid = Vec::new();
    if !compiles {
        let m = MODEL_PLACEHOLDER;
        if count("components") == 0 {
            missing.push(Finding {
                code: "no_component".into(),
                path: "scientific_model.components".into(),
                message: "the model has no structural component".into(),
                found: Some(json!([])),
                allowed: Vec::new(),
                repair: Some(format!(
                    "mantra model add-component {m} KIND ID --set FIELD=VALUE"
                )),
                operation: None,
            });
        }
        if count("random_effects") == 0 {
            missing.push(Finding {
                code: "no_random_effects".into(),
                path: "scientific_model.random_effects".into(),
                message: "the model has no random-effect block, and the compiler requires one \
                          subject-level block"
                    .into(),
                found: Some(json!([])),
                allowed: Vec::new(),
                repair: Some(format!(
                    "mantra model add-effect {m} EFFECT --block BLOCK --variance VARIANCE"
                )),
                operation: None,
            });
        }
        missing.extend(undeclared_references(document));
        if count("endpoints") == 0 {
            let component = model["components"][0]["id"].as_str().unwrap_or("COMPONENT");
            missing.push(Finding {
                code: "no_endpoint".into(),
                path: "scientific_model.endpoints".into(),
                message: "the model has no endpoint".into(),
                found: Some(json!([])),
                allowed: Vec::new(),
                repair: Some(format!(
                    "mantra model add-endpoint {m} ID --component {component} --prediction \
                     PREDICTION --likelihood KIND"
                )),
                operation: None,
            });
        }
        // The compiler's refusal is a finding of its own unless a missing declaration already
        // explains it: where nothing is missing, or where it names a declaration the model has
        // and none of the ids found missing.
        let message = compilation.compile_error.clone().unwrap_or_default();
        let named = named_declaration(document, &message);
        let explained = missing.iter().any(|f| {
            f.found
                .as_ref()
                .and_then(Value::as_str)
                .is_some_and(|id| mentions(&message, id))
        });
        if missing.is_empty() || (named.is_some() && !explained) {
            let (path, repair) = match &named {
                Some((class, id, path)) => (
                    path.clone(),
                    match class {
                        IdClass::Individual => {
                            format!("mantra model set-expression {m} {id} --expression EXPRESSION")
                        }
                        IdClass::Parameter => {
                            format!("mantra model set-parameter {m} {id} --unit UNIT")
                        }
                        _ => format!("mantra model show {m}"),
                    },
                ),
                None => (
                    "scientific_model".to_string(),
                    format!("mantra model show {m}"),
                ),
            };
            invalid.push(Finding {
                code: "compiler".into(),
                path,
                message,
                found: None,
                allowed: Vec::new(),
                repair: Some(repair),
                operation: None,
            });
        }
    }
    let mut next: Vec<String> = Vec::new();
    for finding in missing.iter().chain(&invalid) {
        if let Some(repair) = &finding.repair {
            if !next.contains(repair) {
                next.push(repair.clone());
            }
        }
    }
    DraftStatus {
        loadable: true,
        compiles,
        ready: compiles,
        compile_error: compilation.compile_error.clone(),
        missing,
        invalid,
        unread: unread(document),
        next,
    }
}

/// The status of a loaded package.
pub fn package_status(package: &mantra_model::ModelPackage) -> DraftStatus {
    let document = serde_json::to_value(package).expect("a package serializes");
    draft_status(&document, &crate::render::compilation(package))
}

#[cfg(test)]
mod tests;
