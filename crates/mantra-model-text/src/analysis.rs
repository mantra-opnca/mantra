//! The one entry point over a document's text: its tree, its names, what is wrong with it and,
//! where nothing is, the package and what the production compiler says of it.
//!
//! The compiler is the only judge of a model. What it refuses is placed at the declaration its
//! finding's path names (`mantra-authoring`'s draft status), at the `Model` heading where it names
//! none, and never at a place guessed from its wording.

use mantra_authoring::render::Compilation;
use mantra_authoring::{draft_status, Finding};
use mantra_model::ModelPackage;
use serde::Serialize;
use serde_json::Value;

use crate::assemble::{assemble, class_words, Accessories, Assembly, Declared, Place};
use crate::builds::{settle, Host, Targets};
use crate::composition::{compose, Composed};
use crate::diagnostic::{Diagnostic, Position, Range, Severity};
use crate::extension::{self, CallReport, Generated};
use crate::syntax::{self, Document};
use crate::vocabulary::nearest;

/// What the compiler says of a complete document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Compiled {
    pub semantic_hash: String,
    pub canonical_digest: String,
    /// The plan's compilation notices.
    pub notices: Vec<Value>,
}

/// A document as one version of its text says it.
#[derive(Debug, Clone)]
pub struct Analysis {
    /// The caller's version of the text, handed back so a late answer can be told from a current one.
    pub version: i64,
    pub document: Document,
    /// Every name declared, in order.
    pub declared: Vec<Declared>,
    /// What is wrong with the model, in the order of the text; errors first where two begin
    /// together. What is wrong beside it is [`Analysis::check_builds`]'s to say.
    pub diagnostics: Vec<Diagnostic>,
    /// The package, where the document says a whole one the grammar takes.
    pub package: Option<ModelPackage>,
    /// `None` where the compiler refused, or was not run because the document has errors.
    pub compiled: Option<Compiled>,
    /// The model's id; none where the document has recipes alone and a source of one of them
    /// pins the model.
    pub model_id: Option<String>,
    pub(crate) accessories: Accessories,
    pub(crate) targets: Targets,
    pub(crate) composed: Option<Composed>,
    pub(crate) generated: Option<Generated>,
    /// What the compiler says of a model that only a build's expansion completes.
    pub(crate) draft: Option<Diagnostic>,
}

impl Analysis {
    /// Whether the model has an error.
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }

    /// The document in core rows alone, where it is written with extensions: each call replaced
    /// by the rows it stands for.
    pub fn core(&self) -> Option<&str> {
        self.generated.as_ref().map(|g| g.core.as_str())
    }

    /// What keeps the document from being written in core rows alone.
    pub fn unexpanded(&self) -> &[Diagnostic] {
        self.generated.as_ref().map_or(&[], |g| &g.refused)
    }

    /// Each call of an extension, as it was expanded.
    pub fn calls(&self) -> &[CallReport] {
        self.generated.as_ref().map_or(&[], |g| &g.calls)
    }
}

/// The typed package an assembly without errors says.
pub(crate) fn package_of(assembly: &Assembly) -> Result<ModelPackage, String> {
    let mut package: ModelPackage =
        serde_json::from_value(assembly.document.clone()).map_err(|e| e.to_string())?;
    if !assembly.requires {
        package.capability_requirements =
            mantra_authoring::capabilities::derived_capability_requirements(&package);
    }
    Ok(package)
}

/// Reads and checks a document, however unfinished. A composition, whose models are other files,
/// needs [`analyze_in`].
pub fn analyze(text: &str, version: i64) -> Analysis {
    read(text, version, None)
}

/// Reads and checks a document, its composition's models read by `host`.
pub fn analyze_in(text: &str, version: i64, host: &dyn Host) -> Analysis {
    read(text, version, Some(host))
}

fn read(text: &str, version: i64, host: Option<&dyn Host>) -> Analysis {
    let document = syntax::read(text);
    let (document, generated, refused) = match host {
        Some(host) => extension::expand(document, host),
        None => (document, None, Vec::new()),
    };
    let text = document.source.as_str();
    let mut assembly = assemble(&document);
    let mut diagnostics = std::mem::take(&mut assembly.diagnostics);
    // What a call that could not be expanded would have written is not missing.
    let waiting = [
        "missing_derivative",
        "undeclared_name",
        "no_endpoint",
        "no_component",
    ];
    let stands = |d: &Diagnostic| refused.is_empty() || !waiting.contains(&d.code.as_str());
    diagnostics.retain(stands);
    diagnostics.extend(refused.iter().cloned());
    let mut compiled = None;
    let mut package = None;
    let mut composed = None;
    if assembly.rootless {
        // The builds have what there is to check.
    } else if let Some(draft) = &assembly.composition {
        if !diagnostics.iter().any(|d| d.severity == Severity::Error) {
            let made = match host {
                Some(host) => compose(draft, host),
                None => Err(vec![Diagnostic::error(
                    "child",
                    draft.heading,
                    "the models of this composition are other files, and nothing here reads them",
                )]),
            };
            match made {
                Err(found) => diagnostics.extend(found),
                // What each model leaves unread is its own file's to say.
                Ok((made, how)) => {
                    match compile(&made) {
                        Ok((result, unverified)) => {
                            compiled = Some(result);
                            diagnostics.extend(unverified.into_iter().map(|note| {
                                let note = (Severity::Note, "unverified_unit", draft.heading, note);
                                Diagnostic::new(note.0, note.1, note.2, note.3)
                            }));
                        }
                        Err(message) => {
                            diagnostics.push(Diagnostic::error("compiler", draft.heading, message));
                        }
                    }
                    package = Some(made);
                    composed = Some(how);
                }
            }
        }
    } else if !diagnostics.iter().any(|d| d.severity == Severity::Error) {
        match package_of(&assembly) {
            Err(message) => diagnostics.push(Diagnostic::error("grammar", assembly.root, message)),
            Ok(built) => {
                let value = serde_json::to_value(&built).expect("a package serializes");
                match compile(&built) {
                    Ok((result, unverified)) => {
                        compiled = Some(result);
                        for note in unverified {
                            diagnostics.push(Diagnostic::new(
                                Severity::Note,
                                "unverified_unit",
                                assembly.root,
                                note,
                            ));
                        }
                        let unread = draft_status(&value, &says(None)).unread;
                        diagnostics.extend(unread.iter().map(|finding| {
                            let range = place(&assembly.places, &finding.path, assembly.root);
                            Diagnostic::new(
                                Severity::Warning,
                                &finding.code,
                                range,
                                &finding.message,
                            )
                        }));
                    }
                    Err(message) => {
                        let status = draft_status(&value, &says(Some(message)));
                        for finding in status.blocking() {
                            diagnostics.push(refusal(finding, &assembly, text, generated.as_ref()));
                        }
                    }
                }
                package = Some(built);
            }
        }
    } else {
        // The rest of an unfinished document is still checked: a name nothing declares is wrong
        // whatever else is, and one whose own declaration could not be read is not.
        let status = draft_status(&assembly.document, &says(Some(String::new())));
        for finding in &status.missing {
            let Some(class) = finding.code.strip_prefix("undeclared_") else {
                continue;
            };
            let id = finding
                .found
                .as_ref()
                .and_then(Value::as_str)
                .unwrap_or_default();
            let known = assembly
                .declared
                .iter()
                .any(|d| d.class == class && d.id == id);
            let diagnostic = refusal(finding, &assembly, text, generated.as_ref());
            let reported = diagnostics.iter().any(|d| {
                d.severity == Severity::Error
                    && d.range.start < diagnostic.range.end
                    && diagnostic.range.start < d.range.end
            });
            if !known && !reported && stands(&diagnostic) {
                diagnostics.push(diagnostic);
            }
        }
    }
    if let Some(generated) = &generated {
        let found = diagnostics.into_iter();
        diagnostics = found.map(|d| generated.place(d)).collect();
        for declared in &mut assembly.declared {
            declared.range = generated.range(declared.range);
        }
    }
    diagnostics.sort_by_key(|d| (d.range.start, d.severity));
    let id = assembly.document["scientific_model"]["id"].as_str();
    let model_id = id.filter(|_| !assembly.rootless).map(String::from);
    let targets = settle(&mut assembly.accessories, model_id.as_deref());
    let draft = draft(&mut diagnostics, &assembly.accessories, &targets);
    Analysis {
        version,
        document,
        declared: assembly.declared,
        diagnostics,
        package,
        compiled,
        model_id,
        accessories: assembly.accessories,
        targets,
        composed,
        generated,
        draft,
    }
}

/// What the compiler refuses in a model that a build expands before anything else, which is then no
/// error of the document: a package macro may begin from a model that is not whole.
fn draft(
    diagnostics: &mut [Diagnostic],
    accessories: &Accessories,
    targets: &Targets,
) -> Option<Diagnostic> {
    let errors = diagnostics.iter().filter(|d| d.severity == Severity::Error);
    if !errors.into_iter().all(|d| d.code == "compiler")
        || !targets.targets.iter().any(|t| accessories.expands(t))
    {
        return None;
    }
    let refusal = diagnostics
        .iter_mut()
        .find(|d| d.severity == Severity::Error)?;
    let whole = refusal.clone();
    refusal.severity = Severity::Note;
    refusal.code = "draft".into();
    refusal
        .message
        .push_str("; only a build that expands the model can be made");
    Some(whole)
}

/// A draft-status input that says only whether the compiler refused.
fn says(compile_error: Option<String>) -> Compilation {
    Compilation {
        compile_error,
        semantic_hash: None,
        notices: Vec::new(),
    }
}

/// What the compiler says, with the places whose unit it could not verify.
fn compile(package: &ModelPackage) -> Result<(Compiled, Vec<String>), String> {
    let plan = package.compile().map_err(|e| e.to_string())?;
    let compiled = Compiled {
        semantic_hash: package.semantic_hash().map_err(|e| e.to_string())?,
        canonical_digest: package.canonical_digest().map_err(|e| e.to_string())?,
        notices: plan
            .compilation_notices()
            .iter()
            .map(|n| serde_json::to_value(n).expect("a notice serializes"))
            .collect(),
    };
    Ok((compiled, plan.unit_report.unverified.clone()))
}

/// The narrowest place whose path holds `path`.
fn nearest_place<'p>(places: &'p [Place], path: &str) -> Option<&'p Place> {
    places
        .iter()
        .filter(|p| {
            path.strip_prefix(p.path.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
        })
        .max_by_key(|p| p.path.len())
}

/// The range of the narrowest place holding `path`, or `otherwise`.
fn place(places: &[Place], path: &str, otherwise: Range) -> Range {
    nearest_place(places, path).map_or(otherwise, |p| p.range)
}

/// `id` as a whole word inside `range`, or the range itself.
fn word_in(text: &str, range: Range, id: &str) -> Range {
    let inside = range.text(text);
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    inside
        .match_indices(id)
        .find(|(at, _)| {
            !id.is_empty()
                && !inside[..*at].ends_with(word)
                && !inside[at + id.len()..].starts_with(word)
        })
        .map_or(range, |(at, _)| {
            Range::new(range.start + at, range.start + at + id.len())
        })
}

/// A finding of the draft status as a diagnostic at the place it names.
fn refusal(
    finding: &Finding,
    assembly: &Assembly,
    text: &str,
    generated: Option<&Generated>,
) -> Diagnostic {
    let found = finding.found.as_ref().and_then(Value::as_str);
    let at = nearest_place(&assembly.places, &finding.path);
    let whole = at.map_or(assembly.root, |p| p.range);
    let (Some(id), Some(class)) = (found, finding.code.strip_prefix("undeclared_")) else {
        return Diagnostic::error(&finding.code, whole, &finding.message);
    };
    let range = word_in(text, whole, id);
    let field = at
        .and_then(|p| p.key.as_deref())
        .map_or("This".to_string(), |key| format!("`{key}`"));
    let wanted = class_words(class);
    if let Some(other) = assembly
        .declared
        .iter()
        .find(|d| d.id == id && d.class != class)
    {
        let written = generated.map_or(other.range, |g| g.range(other.range));
        let line = Position::of(text, written.start).line;
        let mut diagnostic = Diagnostic::error(
            "wrong_class",
            range,
            format!(
                "{field} reads {wanted}; `{id}` is {} (line {line})",
                class_words(other.class)
            ),
        )
        .related(other.range, format!("`{id}` is declared here"));
        if class == "individual" {
            for name in readers(&assembly.document, id) {
                diagnostic = diagnostic.suggest(range, name);
            }
        }
        return diagnostic;
    }
    let mut diagnostic = Diagnostic::error(
        "undeclared_name",
        range,
        format!("{field} reads {wanted}; nothing here declares `{id}`"),
    );
    for name in nearest(id, finding.allowed.iter().map(String::as_str)) {
        diagnostic = diagnostic.suggest(range, name);
    }
    diagnostic
}

/// The individual parameters whose expressions read `id`.
fn readers(document: &Value, id: &str) -> Vec<String> {
    fn reads(value: &Value, id: &str) -> bool {
        match value {
            Value::Object(map) => {
                map.get("id").is_some_and(|v| v == id) || map.values().any(|v| reads(v, id))
            }
            Value::Array(items) => items.iter().any(|v| reads(v, id)),
            _ => false,
        }
    }
    document["scientific_model"]["individual_parameters"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|p| reads(&p["expression"], id))
        .filter_map(|p| p["id"].as_str().map(String::from))
        .collect()
}
