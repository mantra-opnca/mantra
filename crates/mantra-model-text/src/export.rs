//! From a package to the document that says it.
//!
//! An export is checked before it is returned: the text is read back and must give the same
//! package to the byte of its canonical form. What the language cannot say is refused by path.

use std::collections::BTreeMap;
use std::fmt;

use mantra_authoring::grammar_text::{self, Field, FieldShape};
use mantra_model::composition::document::ModelComposition;
use mantra_model::ModelPackage;
use serde_json::{json, Value};

use crate::analysis::package_of;
use crate::assemble::{assemble, json_text, names_of, pair, symmetric};
use crate::composition::laid_out;
use crate::diagnostic::Severity;
use crate::forms;
use crate::rows::{expression, number, Names, Owner};
use crate::spellings;
use crate::syntax;
use crate::vocabulary::{is_plain, label, normal, phrase, quoted, Heading, DECLARATIONS, ROLES};

mod beside;
pub use beside::{export_analysis, FitInputs};

/// Why a package has no document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportError {
    /// The path of what cannot be written, or `scientific_model` where the whole differs.
    pub path: String,
    pub message: String,
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

impl std::error::Error for ExportError {}

/// A refusal of what is at `path`.
fn refuse(path: impl Into<String>, message: impl Into<String>) -> ExportError {
    ExportError {
        path: path.into(),
        message: message.into(),
    }
}

/// Every key of a scientific model an export writes; any other is refused by name.
const COMMON: &[&str] = &[
    "id",
    "parameters",
    "random_effects",
    "individual_parameters",
    "components",
    "endpoints",
    "covariates",
    "interface",
];

/// Covariances at zero that are listed one by one before `Other covariances = 0` says them.
const LISTED_ZEROS: usize = 3;

/// Writes a package as a document in the formatter's own layout.
pub fn export(package: &ModelPackage) -> Result<String, ExportError> {
    // The systematic form says every package, so a spelling at fault never costs an export.
    export_in(package, true).or_else(|_| export_in(package, false))
}

/// An export with the readable spellings, or in the systematic form alone. A test holds the first
/// to need no second.
#[doc(hidden)]
pub fn export_in(package: &ModelPackage, readable: bool) -> Result<String, ExportError> {
    let document =
        serde_json::to_value(package).map_err(|e| refuse("scientific_model", e.to_string()))?;
    if !package.data_bindings.is_empty() {
        return Err(refuse(
            "data_bindings",
            "a document has no place for a data binding; keep it in a file of its own, which \
             `mantra bind-data` reads",
        ));
    }
    let model = &document["scientific_model"];
    for key in model
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, _)| key.as_str())
    {
        if !COMMON.contains(&key) && !DECLARATIONS.iter().any(|d| d.key == key) {
            return Err(refuse(
                format!("scientific_model.{key}"),
                "the language has no heading for this section",
            ));
        }
    }
    let mut writer = Writer {
        names: names_of(model),
        out: String::new(),
        groups: String::new(),
        readable,
    };
    writer.model(package, model);
    let text = crate::format::format(&writer.out).text;
    verify(package, &document, &text)?;
    Ok(text)
}

/// Writes a composition as a document that names each of its models by its path in `sources`, in
/// the formatter's own layout.
pub fn export_composition(
    composition: &ModelComposition,
    sources: &BTreeMap<String, String>,
) -> Result<String, ExportError> {
    composition
        .validate()
        .map_err(|e| refuse("composition", e.to_string()))?;
    for child in &composition.children {
        if !sources.contains_key(&child.namespace) {
            let message = "no file is named for this model";
            return Err(refuse(format!("children.{}", child.namespace), message));
        }
    }
    let mut writer = Writer {
        names: Names::default(),
        out: String::new(),
        groups: String::new(),
        readable: true,
    };
    let (said, exposures) = laid_out(composition, sources);
    writer.heading(Heading::Composition, &model_id(&composition.id.0));
    writer.rows_of(Heading::Composition, &said)?;
    for (node, said) in composition.processing.iter().zip(&exposures) {
        writer.heading(Heading::Exposure, &quoted(&node.id().0));
        writer.rows_of(Heading::Exposure, said)?;
    }
    let whole = serde_json::to_value(composition).expect("a composition serializes");
    writer.declarations(&whole, &["unit_definitions"]);
    let text = crate::format::format(&writer.out).text;
    let assembly = assemble(&syntax::read(&text));
    let mut errors = assembly.diagnostics.iter();
    if let Some(error) = errors.find(|d| d.severity == Severity::Error) {
        let message = format!("its text does not read back: {}", error.message);
        return Err(refuse("composition", message));
    }
    let draft = assembly.composition.expect("a composition");
    let mut read = draft.document;
    let mut whole = whole;
    for (i, child) in composition.children.iter().enumerate() {
        whole["children"][i]["source"] = json!(sources[&child.namespace]);
        let pin = draft.pins.iter().find(|p| p.0 == child.namespace);
        read["children"][i]["semantic_hash"] = json!(pin.map(|p| &p.1));
    }
    let typed = |value: Value| {
        let read = serde_json::from_value::<ModelComposition>(value);
        read.map_err(|e| refuse("composition", e.to_string()))
    };
    let (read, whole) = (typed(read)?, typed(whole)?);
    if read == whole {
        return Ok(text);
    }
    let value = |c: &ModelComposition| serde_json::to_value(c).expect("a composition serializes");
    let path = difference(&value(&whole), &value(&read), "");
    Err(refuse(
        path.unwrap_or("composition".into()),
        "its text reads back as something else",
    ))
}

/// Reads the text back and holds it to the package it came from.
fn verify(package: &ModelPackage, original: &Value, text: &str) -> Result<(), ExportError> {
    let assembly = assemble(&syntax::read(text));
    if let Some(error) = assembly
        .diagnostics
        .iter()
        .find(|d| d.severity == Severity::Error)
    {
        let place = assembly
            .places
            .iter()
            .filter(|p| p.range.start <= error.range.start && error.range.end <= p.range.end)
            .min_by_key(|p| p.range.end - p.range.start);
        return Err(refuse(
            place.map_or("scientific_model", |p| &p.path),
            format!("its text does not read back: {}", error.message),
        ));
    }
    let read = package_of(&assembly).map_err(|e| refuse("scientific_model", e))?;
    let digest = |p: &ModelPackage| {
        p.canonical_digest()
            .map_err(|e| refuse("package", e.to_string()))
    };
    if digest(&read)? == digest(package)? {
        return Ok(());
    }
    let again = serde_json::to_value(&read).map_err(|e| refuse("package", e.to_string()))?;
    let path = difference(original, &again, "").unwrap_or_else(|| "package".into());
    Err(refuse(path, "its text reads back as something else"))
}

/// The first path at which two documents differ.
pub fn difference(a: &Value, b: &Value, path: &str) -> Option<String> {
    let join = |key: &str| {
        if path.is_empty() {
            key.into()
        } else {
            format!("{path}.{key}")
        }
    };
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => x
            .keys()
            .chain(y.keys())
            .find_map(|key| difference(&a[key.as_str()], &b[key.as_str()], &join(key))),
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x
            .iter()
            .zip(y)
            .enumerate()
            .find_map(|(i, (x, y))| difference(x, y, &format!("{path}[{i}]"))),
        _ => (a != b).then(|| path.to_string()),
    }
}

/// A document as it is written, section by section.
struct Writer {
    /// What an expression may name bare, by the reader's own rule.
    names: Names,
    out: String,
    /// The rows under sub-headings, which stand after every other row of their section.
    groups: String,
    /// Whether the readable spellings are used where they say all of a field.
    readable: bool,
}

/// A string field, empty where it is absent.
fn text<'v>(value: &'v Value, key: &str) -> &'v str {
    value[key].as_str().unwrap_or_default()
}

/// A list field, empty where it is absent.
fn list<'v>(value: &'v Value, key: &str) -> &'v [Value] {
    value[key].as_array().map_or(&[], Vec::as_slice)
}

/// A matrix, empty where it is absent.
fn numbers(value: &Value) -> Vec<Vec<f64>> {
    serde_json::from_value(value.clone()).unwrap_or_default()
}

/// A model's id is a label no expression reads, so a hyphen needs no quotes.
pub(crate) fn model_id(id: &str) -> String {
    let simple = id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if simple && !id.is_empty() && !normal(id).starts_with("event") {
        id.to_string()
    } else {
        json!(id).to_string()
    }
}

impl Writer {
    /// A blank line and a heading, with what follows its words.
    fn heading(&mut self, heading: Heading, rest: &str) {
        let gap = if rest.is_empty() { "" } else { " " };
        self.out
            .push_str(&format!("\n{}{gap}{rest}\n", heading.words()));
    }

    /// One `key = value` row.
    fn row(&mut self, key: &str, value: &str) {
        self.out.push_str(&format!("    {key} = {value}\n"));
    }

    /// Every section in the order a person reads a model: parameters, variability, individual
    /// parameters, the component, then what is observed.
    fn model(&mut self, package: &ModelPackage, model: &Value) {
        self.heading(Heading::Model, &model_id(text(model, "id")));
        let derived = mantra_authoring::capabilities::derived_capability_requirements(package);
        if derived != package.capability_requirements {
            let names: Vec<String> = package
                .capability_requirements
                .iter()
                .map(|c| quoted(c))
                .collect();
            let value = if names.is_empty() {
                "nothing".into()
            } else {
                names.join(", ")
            };
            self.row("Capabilities", &value);
        }
        self.parameters(model);
        self.declarations(model, &["unit_definitions", "parameter_relations"]);
        for block in list(model, "random_effects") {
            self.block(block);
        }
        self.declarations(
            model,
            &[
                "bounded_variability",
                "random_effect_transforms",
                "iov_lumped",
                "networks",
            ],
        );
        self.covariates(model);
        self.inputs(model);
        if !list(model, "individual_parameters").is_empty() {
            self.heading(Heading::IndividualParameters, "");
        }
        for parameter in list(model, "individual_parameters") {
            let value = expression(&parameter["expression"], &self.names);
            let unit = text(&parameter["unit"], "symbol");
            self.row(&quoted(text(parameter, "id")), &format!("{value} [{unit}]"));
        }
        for component in list(model, "components") {
            self.component(component);
        }
        self.declarations(
            model,
            &[
                "spatial_fields",
                "dose_values",
                "model_event_registers",
                "model_events",
                "processed_values",
            ],
        );
        self.outputs(model);
        self.declarations(model, &["hidden_markov_chains"]);
        for endpoint in list(model, "endpoints") {
            self.endpoint(endpoint);
        }
        self.declarations(
            model,
            &[
                "residual_effects",
                "population_mixture",
                "gauss_hermite_cohort",
                "frem",
            ],
        );
        if !package.extensions.is_empty() {
            self.heading(Heading::PackageMetadata, "");
        }
        for (name, value) in &package.extensions {
            self.row(&quoted(name), &json_text(value));
        }
    }

    /// Parameters in their order, a heading wherever the role changes.
    fn parameters(&mut self, model: &Value) {
        let mut role = "";
        for parameter in list(model, "parameters") {
            if text(parameter, "role") != role {
                role = text(parameter, "role");
                let known = ROLES
                    .iter()
                    .find(|(r, _)| *r == role)
                    .map_or("structural", |(r, _)| r);
                self.heading(Heading::Parameters(known), "");
            }
            let domain = &parameter["domain"];
            let bound = |variant: &str, end: &str| {
                number(domain[variant][end].as_f64().unwrap_or(f64::NAN))
            };
            let domain = match domain.as_str() {
                Some(word) => word.to_string(),
                None if domain.get("bounded").is_some() => {
                    format!(
                        "between {} and {}",
                        bound("bounded", "lower"),
                        bound("bounded", "upper")
                    )
                }
                None if domain.get("greater_than").is_some() => {
                    format!("greater than {}", bound("greater_than", "lower"))
                }
                None => format!("less than {}", bound("less_than", "upper")),
            };
            let value = number(parameter["value"].as_f64().unwrap_or(f64::NAN));
            let unit = text(&parameter["unit"], "symbol");
            self.row(
                &quoted(text(parameter, "id")),
                &format!("{value} [{unit}] {domain}"),
            );
        }
    }

    /// One random-effect block. Its covariance is written effect by effect where that says it to the
    /// bit, and as a whole matrix otherwise.
    fn block(&mut self, block: &Value) {
        let owner = Owner {
            definition: "RandomEffectBlock",
            variant: None,
        };
        let fields = owner.fields();
        let subject = block.get("level").is_none();
        let heading = if subject {
            Heading::SubjectVariability
        } else {
            Heading::Variability
        };
        self.heading(heading, &quoted(text(block, "id")));
        let field = |name: &str| fields.iter().find(|f| f.name == name);
        if let (false, Some(level)) = (subject, field("level")) {
            if self.spelled("Level", &block["level"]).is_empty() {
                self.field(&owner, level, &block["level"]);
            }
        }
        let effects: Vec<&str> = list(block, "effects")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let n = effects.len();
        let groups: Option<Vec<Vec<String>>> =
            serde_json::from_value(block["structure"]["blocks"].clone()).ok();
        match &groups {
            Some(groups) => {
                let groups: Vec<String> = groups
                    .iter()
                    .map(|g| {
                        let names: Vec<String> = g.iter().map(|e| quoted(e)).collect();
                        format!("({})", names.join(", "))
                    })
                    .collect();
                self.row("Structure", &format!("blocks {}", groups.join(", ")));
            }
            None if n > 1 => self.row("Structure", "dense"),
            None => {}
        }
        let factor = numbers(&block["covariance_cholesky"]);
        let covariance = numbers(&block["covariance"]);
        let together = |a: &str, b: &str| {
            groups.as_ref().is_none_or(|groups| {
                groups
                    .iter()
                    .any(|g| g.iter().any(|e| e == a) && g.iter().any(|e| e == b))
            })
        };
        let triangular = factor.len() == n
            && factor
                .iter()
                .enumerate()
                .all(|(i, row)| row.len() == n && row[i + 1..].iter().all(|x| x.to_bits() == 0));
        let by_effect = covariance.is_empty() && triangular
            || symmetric(&covariance, n)
                && (factor.is_empty() || triangular)
                && (0..n).all(|i| {
                    (0..i).all(|j| {
                        covariance[i][j].to_bits() == 0 || together(effects[i], effects[j])
                    })
                });
        if by_effect && n > 0 {
            self.spread(&effects, &covariance, &factor, together);
        } else {
            let names: Vec<String> = effects.iter().map(|e| quoted(e)).collect();
            self.row("Effects", &names.join(", "));
            for name in ["covariance", "covariance_cholesky"] {
                if let (Some(field), Some(value)) = (field(name), block.get(name)) {
                    self.field(&owner, field, value);
                }
            }
        }
        let same = json!({ "same": block["same"] });
        if self.spelled(&owner.table(), &same).is_empty() {
            if let (Some(field), Some(value)) = (field("same"), block.get("same")) {
                self.field(&owner, field, value);
            }
        }
    }

    /// The spread of a block row by row: variances, then covariances the structure leaves free,
    /// those at zero last, then the rows of a declared Cholesky factor.
    fn spread(
        &mut self,
        effects: &[&str],
        covariance: &[Vec<f64>],
        factor: &[Vec<f64>],
        together: impl Fn(&str, &str) -> bool,
    ) {
        for (i, row) in covariance.iter().enumerate() {
            self.row(&format!("variance {}", quoted(effects[i])), &number(row[i]));
        }
        let mut zeros = Vec::new();
        for i in 0..covariance.len() {
            for j in 0..i {
                let key = format!("covariance {}", pair(effects[j], effects[i]));
                if !together(effects[i], effects[j]) {
                    continue;
                }
                if covariance[i][j].to_bits() == 0 {
                    zeros.push(key);
                } else {
                    self.row(&key, &number(covariance[i][j]));
                }
            }
        }
        if zeros.len() > LISTED_ZEROS {
            self.row("Other covariances", "0");
        } else {
            zeros.iter().for_each(|key| self.row(key, "0"));
        }
        for (i, row) in factor.iter().enumerate() {
            let cells: Vec<String> = row[..=i].iter().map(|x| number(*x)).collect();
            self.row(&format!("factor {}", quoted(effects[i])), &cells.join(", "));
        }
    }

    /// `NAME imputation = RULE` rows.
    fn covariates(&mut self, model: &Value) {
        let owner = Owner {
            definition: "CovariateDeclaration",
            variant: None,
        };
        let fields = owner.fields();
        let declared = list(model, "covariates");
        if !declared.is_empty() {
            self.heading(Heading::Covariates, "");
        }
        for covariate in declared {
            let id = quoted(text(covariate, "id"));
            for field in fields.iter().filter(|f| f.name != "id") {
                if let Some(value) = covariate.get(&field.name).filter(|v| !v.is_null()) {
                    for row in owner.write(field, value, &self.names) {
                        self.row(&format!("{id} {}", field.name), &row);
                    }
                }
            }
        }
    }

    /// The interface's inputs, each a covariate with its unit.
    fn inputs(&mut self, model: &Value) {
        let inputs = list(&model["interface"], "inputs");
        if !inputs.is_empty() {
            self.heading(Heading::Inputs, "");
        }
        for input in inputs {
            let value = format!(
                "covariate({}) [{}]",
                quoted(text(input, "covariate")),
                text(&input["unit"], "symbol")
            );
            self.row(&quoted(text(input, "id")), &value);
        }
    }

    /// The interface's outputs.
    fn outputs(&mut self, model: &Value) {
        let Some(interface) = model.get("interface") else {
            return;
        };
        let outputs = list(interface, "outputs");
        // An interface with no port is still declared.
        if !outputs.is_empty() || list(interface, "inputs").is_empty() {
            self.heading(Heading::Outputs, "");
        }
        for output in outputs {
            let mut value = expression(&output["expression"], &self.names);
            if let Some(unit) = output["unit"]["symbol"].as_str() {
                value.push_str(&format!(" [{unit}]"));
            }
            self.row(&quoted(text(output, "id")), &value);
        }
    }

    // ---- fields through the schema ----------------------------------------------------------

    /// One field in its systematic form, a list over as many rows as it has items.
    fn field(&mut self, owner: &Owner, field: &Field, value: &Value) {
        for row in owner.write(field, value, &self.names) {
            self.row(&label(&field.name), &row);
        }
    }

    /// Writes what the spellings of `table` say of `value`, and gives the fields they say.
    fn spelled(&mut self, table: &str, value: &Value) -> Vec<String> {
        let Some(laid) = spellings::laid_out(table, value).filter(|_| self.readable) else {
            return Vec::new();
        };
        let (lines, left) = forms::write_rows(spellings::table(table), &laid, &self.names);
        // A value laid out anew is written whole or not at all: its parts are no fields.
        if spellings::is_whole(table) && left.iter().any(|field| field != "id") {
            return Vec::new();
        }
        let mut header = None;
        for line in lines {
            let value = line.value.unwrap_or_default();
            let row = format!("    {} = {value}\n", line.key);
            let Some(words) = line.header else {
                self.out.push_str(&row);
                continue;
            };
            if header.as_ref() != Some(&words) {
                self.groups.push_str(&format!("\n    {words}\n"));
                header = Some(words);
            }
            self.groups.push_str(&row);
        }
        let fields = value.as_object().into_iter().flatten();
        fields
            .map(|(key, _)| key.clone())
            .filter(|key| !left.contains(key))
            .collect()
    }

    /// Every row of a section whose table says all there is; what no readable row says is written
    /// in its systematic form.
    fn rows_of(&mut self, heading: Heading, value: &Value) -> Result<(), ExportError> {
        let table = spellings::table(heading.words());
        let (lines, left) = forms::write_rows(table, value, &self.names);
        let mut header = None;
        for line in lines {
            if line.header != header {
                let words = line.header.as_deref().unwrap_or_default();
                self.groups.push_str(&format!("\n    {words}\n"));
                header.clone_from(&line.header);
            }
            let row = match line.value {
                Some(value) => format!("    {} = {value}\n", line.key),
                None => format!("    {}\n", line.key),
            };
            let out = if line.header.is_some() {
                &mut self.groups
            } else {
                &mut self.out
            };
            out.push_str(&row);
        }
        for field in left.iter().filter(|field| *field != "id") {
            let (key, definition) = match field.as_str() {
                "metric" => ("Metric", "MetricKind"),
                "window" => ("Window", "ProcessedWindow"),
                "availability" => ("Available", "Availability"),
                other => return Err(refuse(other, "the language has no row for this")),
            };
            let text = grammar_text::print_compact(definition, &value[field], &self.names);
            self.row(key, &text);
        }
        self.out.push_str(&std::mem::take(&mut self.groups));
        Ok(())
    }

    /// The fields of `value` not in `written`, those its kind needs first.
    fn fields(&mut self, owner: &Owner, value: &Value, written: &[&str]) {
        let mut fields = owner.fields();
        fields.sort_by_key(|f| (!f.required, f.shape == FieldShape::Items));
        for field in fields
            .iter()
            .filter(|f| !written.contains(&f.name.as_str()))
        {
            if let Some(value) = value.get(&field.name).filter(|v| !v.is_null()) {
                self.field(owner, field, value);
            }
        }
        self.out.push_str(&std::mem::take(&mut self.groups));
    }

    /// The sections `keys` names, those the spelling table has rows for and the others alike.
    fn declarations(&mut self, model: &Value, keys: &[&str]) {
        for key in keys {
            let Some(d) = DECLARATIONS.iter().find(|d| d.key == *key) else {
                continue;
            };
            let Some(section) = model.get(*key).filter(|v| !v.is_null()) else {
                continue;
            };
            let one = std::slice::from_ref(section);
            for value in section
                .as_array()
                .filter(|_| d.list)
                .map_or(one, Vec::as_slice)
            {
                let id = if d.id {
                    quoted(text(value, "id"))
                } else {
                    String::new()
                };
                self.heading(Heading::Declaration(d), &id);
                let owner = Owner {
                    definition: d.definition,
                    variant: None,
                };
                let mut written = self.spelled(d.definition, value);
                written.push("id".into());
                let written: Vec<&str> = written.iter().map(String::as_str).collect();
                self.fields(&owner, value, &written);
            }
        }
    }

    // ---- components and endpoints -----------------------------------------------------------

    /// Starting values, the states that start alike on one row.
    fn initial(&mut self, component: &Value, order: &[&str]) {
        let Some(initial) = component["initial_state"].as_object() else {
            return;
        };
        let mut states: Vec<&String> = initial.keys().collect();
        states.sort_by_key(|s| order.iter().position(|o| o == s));
        let mut groups: Vec<(&Value, Vec<String>)> = Vec::new();
        for state in states {
            match groups
                .last_mut()
                .filter(|(source, _)| **source == initial[state])
            {
                Some((_, names)) => names.push(quoted(state)),
                None => groups.push((&initial[state], vec![quoted(state)])),
            }
        }
        for (source, names) in groups {
            let value = match source["source"].as_str() {
                Some("individual") => quoted(text(source, "id")),
                _ => number(source["value"].as_f64().unwrap_or(f64::NAN)),
            };
            self.row(&format!("Initial {}", names.join(", ")), &value);
        }
    }

    /// A closed form by its slots, or differential equations written out.
    fn component(&mut self, component: &Value) {
        let kind = text(component, "kind");
        let id = quoted(text(component, "id"));
        let owner = Owner {
            definition: "StructuralComponent",
            variant: Some(kind),
        };
        if kind != "generic_ode" {
            self.heading(Heading::Component, &id);
            self.row("Type", &phrase(kind));
            let mut written = self.spelled(&owner.table(), component);
            written.extend(["id", "initial_state"].map(String::from));
            let written: Vec<&str> = written.iter().map(String::as_str).collect();
            self.fields(&owner, component, &written);
            self.initial(component, &[]);
            return;
        }
        self.heading(Heading::DifferentialEquations, &id);
        let states: Vec<&str> = list(component, "compartments")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let mut groups: Vec<(Option<&str>, Vec<String>)> = Vec::new();
        for state in &states {
            let unit = component["state_units"][*state]["symbol"].as_str();
            match groups.last_mut().filter(|(u, _)| *u == unit) {
                Some((_, names)) => names.push(quoted(state)),
                None => groups.push((unit, vec![quoted(state)])),
            }
        }
        for (unit, names) in groups {
            let unit = unit.map_or(String::new(), |u| format!(" [{u}]"));
            self.out
                .push_str(&format!("    State {}{unit}\n", names.join(", ")));
        }
        let dosing = &component["dosing"];
        let direct = dosing["dose_compartment"].as_str().filter(|_| {
            dosing["mode"] == "direct" && dosing.as_object().is_some_and(|d| d.len() == 2)
        });
        let mut written = vec![
            "id",
            "compartments",
            "derivatives",
            "state_units",
            "initial_state",
        ];
        if let Some(state) = direct {
            self.out
                .push_str(&format!("    Dose into {}\n", quoted(state)));
            written.push("dosing");
        }
        self.initial(component, &states);
        // `Dose into A` stands above; no spelling says a direct dosing.
        let spelled = self.spelled(&owner.table(), component);
        written.extend(spelled.iter().map(String::as_str));
        self.fields(&owner, component, &written);
        self.out.push('\n');
        for (state, derivative) in states.iter().zip(list(component, "derivatives")) {
            self.row(
                &format!("d({})/dt", quoted(state)),
                &expression(derivative, &self.names),
            );
        }
    }

    /// One `Observe` section: the law as a phrase where it has one, else its kind and fields.
    fn endpoint(&mut self, endpoint: &Value) {
        let id = quoted(text(endpoint, "id"));
        self.heading(
            Heading::Observe,
            &format!("{id} from {}", quoted(text(endpoint, "component"))),
        );
        let owner = Owner {
            definition: "Endpoint",
            variant: None,
        };
        self.fields(&owner, endpoint, &["id", "component", "likelihood"]);
        let likelihood = &endpoint["likelihood"];
        let kind = text(likelihood, "kind");
        let law = Owner {
            definition: "ObservationLikelihood",
            variant: Some(kind),
        };
        let taken = ["prediction", "unit", "likelihood"];
        let clashes = law
            .fields()
            .iter()
            .any(|f| taken.contains(&f.name.as_str()) && likelihood.get(&f.name).is_some());
        if clashes || !is_plain(kind) {
            let whole = crate::rows::whole_numbers(likelihood);
            let text = grammar_text::print_value("ObservationLikelihood", &whole, &self.names);
            self.row("Likelihood", &text);
        } else if let Some(text) =
            forms::write_phrase(spellings::table("Law"), likelihood, &self.names)
                .filter(|_| self.readable)
        {
            self.row("Likelihood", &text);
        } else {
            self.row("Likelihood", &phrase(kind));
            let written = self.spelled(&law.table(), likelihood);
            let written: Vec<&str> = written.iter().map(String::as_str).collect();
            self.fields(&law, likelihood, &written);
        }
    }
}
