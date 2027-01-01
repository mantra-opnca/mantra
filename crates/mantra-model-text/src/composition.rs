//! Putting a composition's models together, and writing a composition as a document.
//!
//! The document names files and this crate reads none, so each child is asked of the [`Host`].
//! What puts them together is `mantra-model`'s `flatten`, the one `mantra compose` runs; its
//! refusal is placed at the row without which it goes away, never by its wording.

use std::collections::BTreeMap;

use mantra_model::composition::document::{ModelComposition, PROCESSING_NAMESPACE};
use mantra_model::composition::flatten::{flatten, CompositionRecord};
use mantra_model::{ModelPackage, ScientificModel};
use mantra_types::Unit;
use serde_json::{json, Value};

use crate::analysis::{analyze_in, Analysis};
use crate::assemble::{Draft, CUMULATIVE, EXPOSURE};
use crate::builds::Host;
use crate::diagnostic::{Diagnostic, Position, Range, Severity};
use crate::vocabulary::{nearest, quoted};

/// A model a composition names, as its file gives it.
#[derive(Debug, Clone)]
pub struct Child {
    pub package: ModelPackage,
    /// The line of each output and input, where the file is a document.
    lines: BTreeMap<(&'static str, String), usize>,
}

impl Child {
    /// The child a package file is.
    pub fn of_package(package: ModelPackage) -> Self {
        Self {
            package,
            lines: BTreeMap::new(),
        }
    }

    /// The child a document is: its model as written, with no build of it made. `host` reads what
    /// that document names in its turn.
    pub fn of_document(text: &str, host: &dyn Host) -> Result<Self, String> {
        let analysis = analyze_in(text, 1, host);
        let error = analysis
            .diagnostics
            .iter()
            .find(|d| d.severity == Severity::Error);
        if let Some(error) = error {
            let line = Position::of(text, error.range.start).line;
            return Err(format!("line {line}: {}", error.message));
        }
        let lines = analysis.declared.iter();
        let lines = lines.filter(|d| ["output", "input"].contains(&d.class));
        let lines = lines
            .map(|d| {
                let line = Position::of(text, d.range.start).line;
                ((d.class, d.id.clone()), line)
            })
            .collect();
        let package = analysis.package.ok_or("the document says no model")?;
        Ok(Self { package, lines })
    }
}

/// A model of a composition that was made.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposedChild {
    pub namespace: String,
    /// Its file, by the path the document writes.
    pub source: String,
    pub semantic_hash: String,
    pub package: ModelPackage,
}

/// A composition made into one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Composed {
    /// The `mantra.model-composition` document the rows say.
    pub document: ModelComposition,
    pub children: Vec<ComposedChild>,
    pub record: CompositionRecord,
}

/// The model of a composition and how it was made, or everything found wrong.
pub(crate) fn compose(
    draft: &Draft,
    host: &dyn Host,
) -> Result<(ModelPackage, Composed), Vec<Diagnostic>> {
    let mut found = Vec::new();
    let mut read: BTreeMap<String, Child> = BTreeMap::new();
    let mut document = draft.document.clone();
    let children = document.get_mut("children").and_then(Value::as_array_mut);
    let children = children.into_iter().flatten();
    for (i, child) in children.enumerate() {
        let name = word(&child["namespace"]);
        let source = word(&child["source"]);
        let at = draft.place(&format!("children[{i}].source"));
        let model = host.child(&source).and_then(|model| {
            let hash = model.package.semantic_hash().map_err(|e| e.to_string())?;
            Ok((model, hash))
        });
        let (model, hash) = match model {
            Ok(model) => model,
            Err(message) => {
                found.push(Diagnostic::error(
                    "child",
                    at,
                    format!("{source}: {message}"),
                ));
                continue;
            }
        };
        if let Some((_, pinned, range)) = draft.pins.iter().find(|(c, _, _)| *c == name) {
            if *pinned != hash {
                let message = format!(
                    "`{name}` is another model than the one pinned here: {source} has the hash \
                     {hash} now; take it over if the change is meant"
                );
                found.push(
                    Diagnostic::error("stale_child", *range, message)
                        .related(at, "the model is named here")
                        .suggest(*range, json!(hash).to_string()),
                );
            }
        }
        child["semantic_hash"] = json!(hash);
        read.insert(name, model);
    }
    if !found.is_empty() {
        return Err(found);
    }
    ports(draft, &read, &mut found);
    if !found.is_empty() {
        return Err(found);
    }
    let wrong = |at: Range, message: String| vec![Diagnostic::error("composition", at, message)];
    let document: ModelComposition =
        serde_json::from_value(document).map_err(|e| wrong(draft.heading, e.to_string()))?;
    let packages: BTreeMap<String, ModelPackage> = read
        .iter()
        .map(|(name, child)| (name.clone(), child.package.clone()))
        .collect();
    let flat = flatten(&document, &packages).map_err(|error| {
        let message = error.to_string();
        let path = at_fault(&document, &packages, &message);
        let at = path
            .as_deref()
            .map_or(draft.heading, |path| draft.place(path));
        let message = match path.as_deref().and_then(|p| index(p, "links")) {
            Some(i) => format!("{message}{}", both_ends(&document, i, &read)),
            None => message,
        };
        wrong(at, message)
    })?;
    let children = document
        .children
        .iter()
        .map(|c| ComposedChild {
            namespace: c.namespace.clone(),
            source: c.source.clone().unwrap_or_default(),
            semantic_hash: c.semantic_hash.clone(),
            package: packages[&c.namespace].clone(),
        })
        .collect();
    Ok((
        flat.package,
        Composed {
            document,
            children,
            record: flat.record,
        },
    ))
}

fn word(value: &Value) -> String {
    value.as_str().unwrap_or_default().into()
}

/// The place in the list `list` that `path` is.
fn index(path: &str, list: &str) -> Option<usize> {
    let rest = path.strip_prefix(list)?.strip_prefix('[')?;
    rest.split(']').next()?.parse().ok()
}

/// The ids a child offers as `field`, each with its unit where it has one.
fn offered<'m>(model: &'m ScientificModel, field: &str) -> Vec<(&'m str, Option<&'m Unit>)> {
    let interface = model.interface.as_ref();
    match field {
        "parameter" => {
            let parameters = model.parameters.iter();
            parameters.map(|p| (p.id.0.as_str(), None)).collect()
        }
        "output" => interface
            .into_iter()
            .flat_map(|i| &i.outputs)
            .map(|o| (o.id.0.as_str(), o.unit.as_ref()))
            .collect(),
        _ => interface
            .into_iter()
            .flat_map(|i| &i.inputs)
            .map(|i| (i.id.0.as_str(), Some(&i.unit)))
            .collect(),
    }
}

/// Reports each port, parameter and child a row names that is not there, with what is.
fn ports(draft: &Draft, read: &BTreeMap<String, Child>, found: &mut Vec<Diagnostic>) {
    let document = &draft.document;
    let list = |key: &str| document[key].as_array().cloned().unwrap_or_default();
    let mut wanted: Vec<(Value, &str, &str, String)> = Vec::new();
    for (i, link) in list("links").iter().enumerate() {
        let at = |end: &str| format!("links[{i}].{end}");
        wanted.push((link["from"].clone(), "port", "output", at("from")));
        wanted.push((link["to"].clone(), "port", "input", at("to")));
    }
    for (i, node) in list("processing").iter().enumerate() {
        let at = format!("processing[{i}].from");
        wanted.push((node["from"].clone(), "port", "output", at));
    }
    for (i, shared) in list("shared_parameters").iter().enumerate() {
        for member in shared["members"].as_array().into_iter().flatten() {
            let at = format!("shared_parameters[{i}].members");
            wanted.push((member.clone(), "parameter", "parameter", at));
        }
    }
    let exposures: Vec<String> = list("processing").iter().map(|n| word(&n["id"])).collect();
    for (reference, field, class, path) in wanted {
        let (child, name) = (word(&reference["child"]), word(&reference[field]));
        let at = draft.place(&path);
        let given = format!("{}.{}", quoted(&child), quoted(&name));
        if child == PROCESSING_NAMESPACE && path.ends_with(".from") && path.starts_with("links") {
            if !exposures.contains(&name) {
                let message = format!("there is no `Exposure {}` here", quoted(&name));
                let near = nearest(&name, exposures.iter().map(String::as_str));
                let wrong = Diagnostic::error("undeclared_name", at, message);
                found.push(near.iter().fold(wrong, |d, near| {
                    d.suggest(at, format!("{EXPOSURE}.{}", quoted(near)))
                }));
            }
            continue;
        }
        let Some(model) = read.get(&child) else {
            let names: Vec<&str> = read.keys().map(String::as_str).collect();
            let message = format!(
                "`{given}` names no model of this composition; there is {}",
                names.join(", ")
            );
            let near = nearest(&child, names);
            let wrong = Diagnostic::error("undeclared_name", at, message);
            found.push(near.iter().fold(wrong, |d, near| {
                d.suggest(at, format!("{}.{}", quoted(near), quoted(&name)))
            }));
            continue;
        };
        let model = &model.package.scientific_model;
        let known = offered(model, class);
        if known.iter().any(|(id, _)| *id == name) {
            continue;
        }
        let names: Vec<String> = known
            .iter()
            .map(|(id, unit)| match unit {
                Some(unit) => format!("{} [{}]", quoted(id), unit.symbol),
                None => quoted(id),
            })
            .collect();
        let has = if names.is_empty() {
            "it has none".into()
        } else {
            format!("it has {}", names.join(", "))
        };
        let mut message = format!("`{child}` has no {class} `{name}`; {has}");
        let mut near = nearest(&name, known.iter().map(|(id, _)| *id));
        // The covariate an input reads is a likely slip for the input itself.
        let inputs = model.interface.iter().flat_map(|i| &i.inputs);
        let meant = inputs.filter(|_| class == "input");
        if let Some(input) = meant.clone().find(|i| i.covariate.0 == name) {
            message.push_str(&format!(
                "; `{name}` is the covariate that `{}` reads",
                input.id.0
            ));
            near = vec![input.id.0.clone()];
        }
        let wrong = Diagnostic::error("port", at, message);
        let whole = class != "parameter";
        found.push(near.iter().filter(|_| whole).fold(wrong, |d, near| {
            d.suggest(at, format!("{}.{}", quoted(&child), quoted(near)))
        }));
    }
}

/// Puts one entry of a list of a composition into another.
type Put = fn(&mut ModelComposition, &ModelComposition, usize);

/// The path of the row that `message` is about: the first that alone draws the same refusal where
/// a composition without it does not.
fn at_fault(
    document: &ModelComposition,
    packages: &BTreeMap<String, ModelPackage>,
    message: &str,
) -> Option<String> {
    let refused = |document: &ModelComposition, packages: &BTreeMap<String, ModelPackage>| {
        flatten(document, packages).is_err_and(|e| e.to_string() == message)
    };
    let mut bare = document.clone();
    bare.links.clear();
    bare.processing.clear();
    bare.shared_parameters.clear();
    bare.joint_blocks.clear();
    if refused(&bare, packages) {
        // A child that cannot be composed at all is refused alone too.
        return document.children.iter().enumerate().find_map(|(i, child)| {
            let mut alone = bare.clone();
            alone.children = vec![child.clone()];
            alone.dosing = None;
            let of = |(name, _): &(&String, &ModelPackage)| **name == child.namespace;
            let own = packages.iter().filter(of);
            let own = own.map(|(k, v)| (k.clone(), v.clone())).collect();
            refused(&alone, &own).then(|| format!("children[{i}]"))
        });
    }
    let lists: [(&str, usize, Put); 4] = [
        ("processing", document.processing.len(), |to, from, i| {
            to.processing = vec![from.processing[i].clone()];
        }),
        ("links", document.links.len(), |to, from, i| {
            to.processing.clone_from(&from.processing);
            to.links = vec![from.links[i].clone()];
        }),
        (
            "shared_parameters",
            document.shared_parameters.len(),
            |to, from, i| to.shared_parameters = vec![from.shared_parameters[i].clone()],
        ),
        (
            "joint_blocks",
            document.joint_blocks.len(),
            |to, from, i| {
                to.joint_blocks = vec![from.joint_blocks[i].clone()];
            },
        ),
    ];
    for (list, count, put) in lists {
        for i in 0..count {
            let mut one = bare.clone();
            put(&mut one, document, i);
            if refused(&one, packages) {
                return Some(format!("{list}[{i}]"));
            }
        }
    }
    None
}

/// Where the two ends of a connection are declared, with the unit each has.
fn both_ends(document: &ModelComposition, link: usize, read: &BTreeMap<String, Child>) -> String {
    let link = &document.links[link];
    let end = |child: &str, class: &'static str, port: &str| -> Option<String> {
        let model = read.get(child)?;
        let known = offered(&model.package.scientific_model, class);
        let (_, unit) = known.iter().find(|(id, _)| *id == port)?;
        let unit = unit.map_or("no unit".into(), |u| format!("[{}]", u.symbol));
        let source = document.children.iter().find(|c| c.namespace == child)?;
        let mut file = source.source.clone().unwrap_or_default();
        if let Some(line) = model.lines.get(&(class, port.to_string())) {
            file.push_str(&format!(":{line}"));
        }
        Some(format!("{class} {port} {unit} in {file}"))
    };
    let ends: Vec<String> = [
        end(&link.from.child, "output", &link.from.port.0),
        end(&link.to.child, "input", &link.to.port.0),
    ]
    .into_iter()
    .flatten()
    .collect();
    if ends.is_empty() {
        String::new()
    } else {
        format!(" ({})", ends.join("; "))
    }
}

impl Analysis {
    /// The composition this document is, once its models are read and put together.
    pub fn composition(&self) -> Option<&Composed> {
        self.composed.as_ref()
    }
}

/// A composition as the tables of its two sections have it: the rows' own JSON, and one for each
/// exposure.
pub(crate) fn laid_out(
    composition: &ModelComposition,
    sources: &BTreeMap<String, String>,
) -> (Value, Vec<Value>) {
    let mut said = serde_json::to_value(composition).expect("a composition serializes");
    let taken = composition.children.iter().any(|c| c.namespace == EXPOSURE);
    let fields = said.as_object_mut().expect("a document");
    for key in ["id", "unit_definitions", "processing"] {
        fields.remove(key);
    }
    let version = word(&fields.remove("schema_version").unwrap_or_default());
    if version != mantra_model::composition::document::MODEL_COMPOSITION_SCHEMA {
        let version = version.rsplit('/').next().unwrap_or_default();
        fields.insert("version".into(), json!(version));
    }
    let children = composition.children.iter();
    let hashes: Vec<Value> = children
        .clone()
        .map(|c| json!({"namespace": c.namespace, "semantic_hash": c.semantic_hash}))
        .collect();
    let children: Vec<Value> = children
        .map(|c| json!({"namespace": c.namespace, "source": sources.get(&c.namespace)}))
        .collect();
    fields.insert("hashes".into(), json!(hashes));
    fields.insert("children".into(), json!(children));
    if !taken {
        let links = said.get_mut("links").and_then(Value::as_array_mut);
        for link in links.into_iter().flatten() {
            if link["from"]["child"] == PROCESSING_NAMESPACE {
                link["from"]["child"] = json!(EXPOSURE);
            }
        }
    }
    let exposures = composition.processing.iter().map(|node| {
        let mut node = serde_json::to_value(node).expect("a node serializes");
        if node["kind"] == "integral" {
            node["metric"] = json!({ "kind": CUMULATIVE });
        }
        let fields = node.as_object_mut().expect("a node");
        fields.remove("kind");
        // The one estimand that drives a model is the grammar's default.
        if fields.get("source") == Some(&json!("continuous_prediction")) {
            fields.remove("source");
        }
        node
    });
    (said, exposures.collect())
}
