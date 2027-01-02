//! `mantra dsl build` and `mantra dsl builds` (issue #503, `docs/model-text.md`): what a build
//! asks of the rest of MANTRA, and where its files go. Which sections a build has, and what is
//! wrong with them, is `mantra-model-text`'s.

use super::dsl_extensions::{Modules, Pin};
use super::Ctx;
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::bundle::compute_sha256;
use mantra_api::fit::population_prior::{
    check_population_prior, PopulationPriorDocument, POPULATION_PRIOR_SCHEMA,
};
use mantra_api::frem::{self, FremConstructionRequest};
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::{
    held::{resolve_held_parameters, HeldParameterRequest},
    load_model_package, ModelPackage,
};
use mantra_macros::{LoadedSource, ModelSource, ModuleRef, PinnedFile, MODEL_SOURCE_SCHEMA};
use mantra_model_text::{
    AfterFit, Built, Child, ChosenBy, Construction, Created, EventsFrom, Expansion, Extension,
    Host, Listed, SetChosenBy, Settings, Takes, Written, DEFAULT_SET,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub use mantra_api::project::BUILD_MANIFEST_SCHEMA;
/// The form of `manifest.json`.
use mantra_api::project::{BuildDerivation, RecipeStep};
pub(super) const MANIFEST: &str = "manifest.json";
const MODEL: &str = "model.json";
const HELD: &str = "held.json";
const PRIOR: &str = "prior.json";
const EXPANDED: &str = "expanded.mantra";
const COMPOSITION: &str = "composition.json";
const RECORD: &str = "composition-record.json";
/// How many created names a build prints; the manifest has them all.
const SHOWN: usize = 40;

/// `manifest.json`: what a build is made of, what it made and the fit it is for.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct BuildManifest {
    schema_version: &'static str,
    mantra_version: &'static str,
    document: DocumentRecord,
    build: BuildRecord,
    /// Of `model.json`.
    semantic_hash: String,
    /// What the document and its recipes read, which is spent: a fit is given none of it for their
    /// sake.
    build_inputs: Vec<BuildInput>,
    /// The files beside this one.
    artifacts: Vec<BuildArtifact>,
    /// What a fit reads that no file here is.
    fit_inputs: Vec<FitInput>,
    settings: Settings,
    /// What the recipes added to the model.
    created: Vec<Created>,
    /// How the model came to be: the files here of the model as written and of each recipe's. A
    /// project records a revision for each (`mantra project add-build`).
    derivation: BuildDerivation,
    /// The fit of this build, word by word.
    fit_command: Vec<String>,
    /// The Lua modules the document is written with.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    extensions: Vec<Pin>,
}

/// A document by its name and its bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub(crate) struct DocumentRecord {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
struct BuildRecord {
    /// `base` for the model as written.
    name: String,
    chosen_by: ChosenBy,
    /// The sections it is made of, recipes first.
    sections: Vec<String>,
}

/// A file the build read.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "role")]
enum BuildInput {
    /// What an `Expand model` recipe ran.
    ModelSource { path: String, sha256: String },
    /// A model of a composition.
    ChildModel {
        child: String,
        path: String,
        sha256: String,
        semantic_hash: String,
    },
    /// The events a recipe read.
    Events {
        from: Option<EventsFrom>,
        path: String,
        sha256: String,
    },
}

/// A file the build wrote.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
struct BuildArtifact {
    role: &'static str,
    path: String,
    sha256: String,
    /// The arguments that take it, none for a report.
    used_by: Vec<Use>,
}

/// An argument of a command, and whether it takes one file or several.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
struct Use {
    command: &'static str,
    argument: String,
    multiplicity: Multiplicity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Multiplicity {
    One,
    Many,
}

/// A file a fit of the build reads.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
struct FitInput {
    role: String,
    #[serde(flatten)]
    used: Use,
    /// Who names the events; absent for a setting's file, and where nobody does yet.
    #[serde(skip_serializing_if = "Option::is_none")]
    from: Option<EventsFrom>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    /// Absent where the file is not there: a build needs none of them.
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}

/// What a build asks of this program.
pub(super) struct Runner<'a> {
    pub ctx: &'a Ctx<'a>,
    /// Where the document's own paths begin: its directory.
    pub directory: PathBuf,
    /// The events the caller gave, which a fit takes before the document's.
    pub events: Option<&'a Path>,
    /// The Lua modules a document here may use.
    pub modules: Modules,
    /// The documents being read, each named by the one before it.
    reading: Vec<PathBuf>,
}

impl<'a> Runner<'a> {
    pub fn new(ctx: &'a Ctx<'a>, file: &Path, events: Option<&'a Path>, trusted: bool) -> Self {
        let directory = file.parent().map(Path::to_path_buf).unwrap_or_default();
        Self {
            ctx,
            modules: Modules::of(&directory, trusted),
            directory,
            events,
            reading: file.canonicalize().into_iter().collect(),
        }
    }

    /// A path of the document, from where the program runs.
    fn path(&self, written: &str) -> PathBuf {
        self.directory.join(written)
    }

    /// The events a fit of the build takes.
    pub fn fit_events(&self, built: &Built) -> Option<PathBuf> {
        let given = self.events.map(Path::to_path_buf);
        given.or_else(|| built.data.as_deref().map(|path| self.path(path)))
    }

    /// The events a recipe of the build read.
    fn recipe_events(&self, built: &Built) -> Option<PathBuf> {
        match built.read_events.as_ref()? {
            EventsFrom::Document(path) => Some(self.path(path)),
            EventsFrom::Caller => self.events.map(Path::to_path_buf),
        }
    }

    /// Every events file the build read or names.
    pub fn events_read(&self, built: &Built) -> Vec<PathBuf> {
        let both = [self.recipe_events(built), self.fit_events(built)];
        both.into_iter().flatten().collect()
    }
}

impl Host for Runner<'_> {
    fn prior(
        &self,
        package: &ModelPackage,
        held: Option<&HeldParameterRequest>,
        document: &Value,
    ) -> Result<Value, String> {
        let mut written = document.clone();
        written["schema_version"] = json!(POPULATION_PRIOR_SCHEMA);
        let document: PopulationPriorDocument =
            serde_json::from_value(written).map_err(|e| e.to_string())?;
        let mut plan = package.compile().map_err(|e| e.to_string())?;
        if let Some(request) = held {
            let held = resolve_held_parameters(&package.scientific_model, request)
                .map_err(|e| e.to_string())?;
            plan = plan
                .with_held_parameters(&held)
                .map_err(|e| e.to_string())?;
        }
        check_population_prior(&document, &plan).map_err(|e| e.to_string())?;
        serde_json::to_value(&document).map_err(|e| e.to_string())
    }

    fn expand(&self, path: &str) -> Result<Expansion, String> {
        let loaded = LoadedSource::load(&self.path(path))?;
        let expansion = mantra_macros::expand(&loaded).map_err(|e| format!("{path}: {e}"))?;
        let package = |bytes: &[u8]| {
            load_model_package(bytes)
                .map(|loaded| loaded.package)
                .map_err(|e| format!("{path}: {e}"))
        };
        // A pinned package may be a draft that only its expansion completes.
        let base = package(&loaded.base)
            .or_else(|refused| serde_json::from_slice(&loaded.base).map_err(|_| refused))?;
        Ok(Expansion {
            base,
            package: package(&expansion.model)?,
            report: serde_json::to_value(&expansion.report).map_err(|e| e.to_string())?,
        })
    }

    fn has_events(&self) -> bool {
        self.events.is_some()
    }

    fn construct_frem(
        &self,
        package: &ModelPackage,
        request: &Value,
        events: Option<&str>,
    ) -> Result<Construction, String> {
        let written = events.map(|path| self.path(path));
        let events = written.as_deref().or(self.events);
        let events = events.ok_or("a FREM construction reads the events")?;
        let mut request = request.clone();
        request["schema_version"] = json!(frem::FREM_CONSTRUCTION_REQUEST_SCHEMA);
        let request: FremConstructionRequest =
            serde_json::from_value(request).map_err(|e| e.to_string())?;
        let population = self
            .ctx
            .load_events_for(package, events)
            .map_err(|e| format!("{e:#}"))?;
        let bytes = serde_json::to_vec(package).map_err(|e| e.to_string())?;
        let made = frem::construct(&bytes, &population, &request).map_err(|e| e.to_string())?;
        let held = made.held_request;
        let report = frem::FremConstructionReport {
            schema_version: frem::FREM_CONSTRUCTION_REPORT_SCHEMA.into(),
            package: MODEL.into(),
            held_request: held.as_ref().map(|_| HELD.into()),
            diff: made.diff,
            record: made.record,
        };
        Ok(Construction {
            package: load_model_package(&made.package)
                .map_err(|e| e.to_string())?
                .package,
            held,
            report: serde_json::to_value(&report).map_err(|e| e.to_string())?,
        })
    }

    fn settings(&self, arguments: &[String]) -> Result<(), String> {
        super::dsl_fit::takes(arguments)
    }

    fn after_fit(&self, figure: &AfterFit) -> Result<(), String> {
        super::dsl_after_fit::can_be_made(figure, &self.directory).map_err(|e| format!("{e:#}"))
    }

    fn child(&self, path: &str) -> Result<Child, String> {
        let file = self.path(path);
        let bytes = std::fs::read(&file).map_err(|e| e.to_string())?;
        if !is_document(&file, &bytes) {
            let loaded = load_model_package(&bytes).map_err(|e| e.to_string())?;
            return Ok(Child::of_package(loaded.package));
        }
        let real = file.canonicalize().map_err(|e| e.to_string())?;
        if let Some(first) = self.reading.iter().position(|read| *read == real) {
            let names = self.reading[first..].iter().chain([&real]);
            let names: Vec<String> = names
                .map(|p| p.file_name().unwrap_or_default().to_string_lossy().into())
                .collect();
            return Err(format!(
                "these files name each other without end: {}",
                names.join(" -> ")
            ));
        }
        let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
        let mut reading = self.reading.clone();
        reading.push(real);
        let directory = file.parent().map(Path::to_path_buf).unwrap_or_default();
        let within = Runner {
            ctx: self.ctx,
            modules: Modules::of(&directory, self.modules.trusted),
            directory,
            events: None,
            reading,
        };
        Child::of_document(&text, &within)
    }

    fn expand_calls(&self, base: &ModelPackage, calls: &Value) -> Result<Expansion, String> {
        let mut modules: Vec<ModuleRef> = Vec::new();
        let mut texts = Vec::new();
        for call in calls.as_array().into_iter().flatten() {
            let id = call["module"].as_str().unwrap_or_default();
            if modules.iter().any(|m| m.id == id) {
                continue;
            }
            let found = self.modules.model_macro(id);
            let (version, path, text) = found.map_err(|why| {
                let name = call["namespace"].as_str().unwrap_or_default();
                format!("`Call {id} as {name}`: {why}")
            })?;
            modules.push(ModuleRef {
                id: id.into(),
                version,
                path,
                sha256: String::new(),
            });
            texts.push(text);
        }
        let source = ModelSource {
            schema_version: MODEL_SOURCE_SCHEMA.into(),
            description: None,
            base: PinnedFile {
                path: "base.model.json".into(),
                sha256: String::new(),
            },
            modules,
            calls: serde_json::from_value(calls.clone()).map_err(|e| e.to_string())?,
        };
        let bytes = json_text(base).map_err(|e| e.to_string())?.into_bytes();
        let expansion = mantra_macros::expand(&LoadedSource::of(source, bytes, texts)?)?;
        let loaded = load_model_package(&expansion.model).map_err(|e| e.to_string())?;
        Ok(Expansion {
            base: base.clone(),
            package: loaded.package,
            report: serde_json::to_value(&expansion.report).map_err(|e| e.to_string())?,
        })
    }

    fn bundled(&self) -> Vec<Extension> {
        self.modules.bundled()
    }

    fn extension(&self, id: &str) -> Result<Extension, String> {
        self.modules.extension(id)
    }

    fn expand_call(&self, id: &str, of: &str, arguments: &Value) -> Result<Vec<Written>, String> {
        self.modules.expand(id, of, arguments)
    }
}

/// Whether a file a composition names is a document and no package.
fn is_document(path: &Path, bytes: &[u8]) -> bool {
    let named = path.extension().is_some_and(|e| e == "mantra");
    named || bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{')
}

/// `document` as a file has it.
pub(super) fn json_text(document: &impl serde::Serialize) -> Result<String> {
    Ok(format!("{}\n", serde_json::to_string_pretty(document)?))
}

/// The one line that says what was built and why that.
pub(super) fn headline(built: &Built) -> String {
    let why = match built.chosen_by {
        ChosenBy::Name => "named by --build",
        ChosenBy::Default => "the document's default build",
        ChosenBy::Base => "the model as written; the document names no default",
        ChosenBy::Only => "the document's one build",
    };
    let mut line = format!("built `{}`, {why}", built.target);
    if !built.sections.is_empty() {
        line.push_str(&format!(": {}", built.sections.join(", ")));
    }
    line
}

/// What the recipes added, by name and role.
pub(super) fn created(built: &Built) -> Vec<String> {
    let mut lines: Vec<String> = built
        .created
        .iter()
        .take(SHOWN)
        .map(|c| {
            if c.role == c.class {
                format!("  added {} `{}`", c.class, c.id)
            } else {
                format!("  added {} `{}`: {}", c.class, c.id, c.role)
            }
        })
        .collect();
    if let Some(more) = built.created.len().checked_sub(SHOWN + 1).map(|n| n + 1) {
        lines.push(format!(
            "  and {more} more; `--out-dir` lists all in {MANIFEST}"
        ));
    }
    lines
}

/// What the build and its fit read, where either reads events.
pub(super) fn read(built: &Built, runner: &Runner<'_>) -> Vec<String> {
    let whose = |document: bool| {
        if document {
            "named by the document"
        } else {
            "given on the command line"
        }
    };
    let mut lines = Vec::new();
    let fit = runner.fit_events(built);
    if let Some(events) = runner.recipe_events(built) {
        let named = matches!(built.read_events, Some(EventsFrom::Document(_)));
        let shown = events.display();
        let same = if fit.as_ref() == Some(&events) {
            "the fit reads the same file"
        } else {
            "the fit reads other events"
        };
        let same = if fit.is_some() {
            same
        } else {
            "no events are named for a fit"
        };
        lines.push(format!(
            "  constructed from {shown}, {}; {same}",
            whose(named)
        ));
    }
    if let Some(events) = fit {
        let mut line = format!(
            "  fit events {}, {}",
            events.display(),
            whose(runner.events.is_none())
        );
        if let Some(own) = built.data.as_deref().filter(|_| runner.events.is_some()) {
            line.push_str(&format!(" in place of the document's {own}"));
        }
        lines.push(line);
    }
    lines
}

/// The settings that hold, each with who said it; none where nothing gives any.
pub(super) fn settings(built: &Built) -> Option<String> {
    let settings = &built.settings;
    if settings.values.is_empty() && settings.set == DEFAULT_SET {
        return None;
    }
    let why = match settings.chosen_by {
        SetChosenBy::Name => "named by --settings",
        SetChosenBy::Build => "the build's own",
        SetChosenBy::Default => "the document's default settings",
        SetChosenBy::Common => "the common settings; nothing names a set",
    };
    let mut rows = vec![["SETTING".into(), "VALUE".into(), "FROM".to_string()]];
    for value in &settings.values {
        let mut from = value.source.words();
        if let Some((was, whose)) = &value.instead_of {
            from.push_str(&format!(" over {whose} ({})", was.join("; ")));
        }
        rows.push([value.setting.into(), value.value.join("; "), from]);
    }
    let table = aligned(&rows);
    Some(format!(
        "fit settings `{}`, {why}\n{table}MANTRA's defaults hold for every other setting",
        settings.set
    ))
}

/// What a build has that a model file alone does not carry.
pub(super) fn left_behind(built: &Built) -> Option<String> {
    let mut parts = Vec::new();
    if built.held.is_some() {
        parts.push("held parameters");
    }
    if built.prior.is_some() {
        parts.push("a population prior");
    }
    if !built.settings.values.is_empty() {
        parts.push("the fit settings");
    }
    (!parts.is_empty()).then(|| {
        format!(
            "warning: the model alone leaves out {} of `{}`, and a fit of it would not have them; \
             `--out-dir DIR` writes the whole build",
            listed(&parts),
            built.target
        )
    })
}

/// `text` as one word of a shell command.
fn shell_word(text: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_-./=:,+@%".contains(c);
    if !text.is_empty() && text.chars().all(plain) {
        text.into()
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
}

/// `a, b and c`.
fn listed(parts: &[&str]) -> String {
    match parts {
        [] => String::new(),
        [one] => (*one).into(),
        [first @ .., last] => format!("{} and {last}", first.join(", ")),
    }
}

/// `words` as one line a shell reads.
pub(super) fn shell_line(words: &[String]) -> String {
    let words: Vec<String> = words.iter().map(|w| shell_word(w)).collect();
    words.join(" ")
}

/// One file of a build.
struct Artifact {
    name: String,
    role: &'static str,
    text: String,
    /// The argument of `mantra fit` that takes it, where one does.
    argument: Option<&'static str>,
}

/// Every file of a build but its manifest.
fn artifacts(built: &Built) -> Result<Vec<Artifact>> {
    let mut out = vec![Artifact {
        name: MODEL.into(),
        role: "model",
        text: json_text(&built.package)?,
        argument: Some("MODEL"),
    }];
    if let Some(held) = &built.held {
        out.push(Artifact {
            name: HELD.into(),
            role: "held_parameters",
            text: json_text(held)?,
            argument: Some("--held-request"),
        });
    }
    if let Some(prior) = &built.prior {
        out.push(Artifact {
            name: PRIOR.into(),
            role: "population_prior",
            text: json_text(prior)?,
            argument: Some("--population-prior"),
        });
    }
    if let Some(composed) = &built.composition {
        // By these names `mantra compose` gives the model as written again.
        let mut document = composed.document.clone();
        for (child, read) in document.children.iter_mut().zip(&composed.children) {
            let name = format!("child-{}.json", child.namespace);
            out.push(Artifact {
                name: name.clone(),
                role: "child_model",
                text: json_text(&read.package)?,
                argument: None,
            });
            child.source = Some(name);
        }
        out.push(Artifact {
            name: COMPOSITION.into(),
            role: "composition",
            text: json_text(&document)?,
            argument: None,
        });
        out.push(Artifact {
            name: RECORD.into(),
            role: "composition_record",
            text: json_text(&composed.record)?,
            argument: None,
        });
    }
    if let Some(core) = &built.core {
        out.push(Artifact {
            name: EXPANDED.into(),
            role: "expanded_document",
            text: core.clone(),
            argument: None,
        });
    }
    // The model as written, and what each recipe made but the last: that is the model.
    for (i, step) in built.steps.iter().enumerate() {
        out.push(Artifact {
            name: given_name(i),
            role: "model_before",
            text: json_text(&step.given)?,
            argument: None,
        });
    }
    for (i, report) in built.reports.iter().enumerate() {
        out.push(Artifact {
            name: report_name(i),
            role: report.role,
            text: json_text(&report.document)?,
            argument: None,
        });
    }
    Ok(out)
}

/// The file of the model recipe `i` is given.
fn given_name(i: usize) -> String {
    format!("before-{}.model.json", i + 1)
}

fn report_name(i: usize) -> String {
    format!("report-{}.json", i + 1)
}

/// How the model of a build came to be, by the files of [`artifacts`].
fn derivation(built: &Built, events_sha256: Option<&str>) -> BuildDerivation {
    let given = |i: usize| match i < built.steps.len() {
        true => given_name(i),
        false => MODEL.to_string(),
    };
    let children = built.composition.iter().flat_map(|c| &c.children);
    let recipes = built.steps.iter().enumerate().map(|(i, step)| RecipeStep {
        section: step.by.clone(),
        given: given(i),
        made: given(i + 1),
        operations: step.operations.clone(),
        report: step.report.map(report_name),
        events_sha256: events_sha256
            .filter(|_| step.reads_events)
            .map(String::from),
    });
    BuildDerivation {
        written: given(0),
        children: children
            .map(|c| (c.namespace.clone(), format!("child-{}.json", c.namespace)))
            .collect(),
        recipes: recipes.collect(),
    }
}

/// The fit of a build in `directory`, as words.
pub(super) fn fit_words(
    built: &Built,
    runner: &Runner<'_>,
    directory: &Path,
) -> Result<Vec<String>> {
    Ok(fit_command(&artifacts(built)?, built, runner, directory))
}

fn fit_command(
    artifacts: &[Artifact],
    built: &Built,
    runner: &Runner<'_>,
    directory: &Path,
) -> Vec<String> {
    let events = runner.fit_events(built);
    let mut words = vec!["mantra".into(), "fit".into()];
    for artifact in artifacts {
        let Some(argument) = artifact.argument else {
            continue;
        };
        if argument.starts_with("--") {
            words.push(argument.into());
        }
        words.push(directory.join(&artifact.name).display().to_string());
        if artifact.role == "model" {
            let events = events.as_ref().map(|e| e.display().to_string());
            words.push(events.unwrap_or_else(|| "EVENTS.json".into()));
        }
    }
    let place = |path: &str| runner.path(path).display().to_string();
    words.extend(built.settings.values.iter().flat_map(|v| v.words(place)));
    words
}

/// Where a build came from, for its manifest.
pub(super) struct Origin<'a> {
    /// The document as findings name it.
    pub name: &'a str,
    pub file: &'a Path,
    pub text: &'a str,
}

/// Writes a build into `directory`, whole or not at all, and gives the words of its fit.
pub(super) fn write_directory(
    built: &Built,
    origin: &Origin<'_>,
    runner: &Runner<'_>,
    directory: &Path,
    overwrite: bool,
) -> Result<Vec<String>> {
    // A link is followed, so what is replaced is the directory and not its name.
    let there = directory.canonicalize().ok();
    let target = there.clone().unwrap_or_else(|| directory.to_path_buf());
    if there.is_some() {
        may_be_replaced(&target, origin.file, overwrite)?;
    }
    let artifacts = artifacts(built)?;
    let digest = |path: &Path| -> Result<String> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Ok(compute_sha256(&bytes))
    };
    let mut inputs = Vec::new();
    for source in &built.sources {
        let path = runner.path(source);
        inputs.push(BuildInput::ModelSource {
            path: source.clone(),
            sha256: digest(&path)?,
        });
    }
    for child in built.composition.iter().flat_map(|c| &c.children) {
        inputs.push(BuildInput::ChildModel {
            child: child.namespace.clone(),
            path: child.source.clone(),
            sha256: digest(&runner.path(&child.source))?,
            semantic_hash: child.semantic_hash.clone(),
        });
    }
    if let Some(events) = runner.recipe_events(built) {
        inputs.push(BuildInput::Events {
            from: built.read_events.clone(),
            path: events.display().to_string(),
            sha256: digest(&events)?,
        });
    }
    let read = inputs.iter().find_map(|input| match input {
        BuildInput::Events { sha256, .. } => Some(sha256.as_str()),
        _ => None,
    });
    let derivation = derivation(built, read);
    let command = fit_command(&artifacts, built, runner, directory);
    let files = artifacts.iter().map(|a| BuildArtifact {
        role: a.role,
        path: a.name.clone(),
        sha256: compute_sha256(a.text.as_bytes()),
        used_by: a
            .argument
            .map(|a| of_fit(a.into(), false))
            .into_iter()
            .collect(),
    });
    let extensions = runner
        .modules
        .pins(built.extensions.iter().map(String::as_str));
    let extensions = extensions.map_err(|e| anyhow!("{e}"))?;
    let manifest = BuildManifest {
        schema_version: BUILD_MANIFEST_SCHEMA,
        mantra_version: env!("CARGO_PKG_VERSION"),
        document: DocumentRecord {
            path: origin.name.into(),
            sha256: compute_sha256(origin.text.as_bytes()),
        },
        build: BuildRecord {
            name: built.target.clone(),
            chosen_by: built.chosen_by,
            sections: built.sections.clone(),
        },
        semantic_hash: built.package.semantic_hash().map_err(|e| anyhow!("{e}"))?,
        build_inputs: inputs,
        artifacts: files.collect(),
        fit_inputs: fit_inputs(built, runner),
        settings: built.settings.clone(),
        created: built.created.clone(),
        derivation,
        fit_command: command.clone(),
        extensions,
    };
    let name = target
        .file_name()
        .ok_or_else(|| anyhow!("{} names no directory", directory.display()))?;
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
    let beside = |what: &str| {
        let name = name.to_string_lossy();
        parent.join(format!(".{name}.{what}-{}", std::process::id()))
    };
    let manifest = json_text(&manifest)?;
    let files = artifacts.iter().map(|a| (a.name.as_str(), a.text.as_str()));
    let files: Vec<(&str, &str)> = files.chain([(MANIFEST, manifest.as_str())]).collect();
    // Another process may make the same build at the same time. What is there is left where it is
    // this build already, so a fit that reads it never finds it gone.
    let is_there = || {
        let same = |(name, text): &(&str, &str)| {
            std::fs::read(target.join(name)).is_ok_and(|there| there == text.as_bytes())
        };
        let count = std::fs::read_dir(&target).map_or(0, Iterator::count);
        count == files.len() && files.iter().all(same)
    };
    if is_there() {
        return Ok(command);
    }
    let staged = Staged(beside("new"));
    std::fs::create_dir(&staged.0).with_context(|| format!("create {}", staged.0.display()))?;
    for (name, text) in &files {
        write_file_atomically(&staged.0.join(name), text.as_bytes())?;
    }
    let moved = |from: &Path, to: &Path| {
        std::fs::rename(from, to).with_context(|| format!("write {}", directory.display()))
    };
    if there.is_some() {
        let old = beside("old");
        moved(&target, &old)?;
        if let Err(error) = moved(&staged.0, &target) {
            if !is_there() {
                moved(&old, &target)?;
                return Err(error);
            }
        }
        std::fs::remove_dir_all(&old).with_context(|| format!("remove {}", old.display()))?;
    } else if let Err(error) = moved(&staged.0, &target) {
        if !is_there() {
            return Err(error);
        }
    }
    Ok(command)
}

/// An argument of `mantra fit`.
fn of_fit(argument: String, many: bool) -> Use {
    Use {
        command: "mantra fit",
        argument,
        multiplicity: if many {
            Multiplicity::Many
        } else {
            Multiplicity::One
        },
    }
}

/// The files a fit of the build reads beside its own: the events, and each that a setting names. A
/// file that is not there has no digest; a build needs none of them.
fn fit_inputs(built: &Built, runner: &Runner<'_>) -> Vec<FitInput> {
    let input = |role: String, used: Use, from: Option<EventsFrom>, path: Option<PathBuf>| {
        let bytes = path.as_ref().and_then(|path| std::fs::read(path).ok());
        FitInput {
            role,
            used,
            from,
            path: path.map(|path| path.display().to_string()),
            sha256: bytes.map(|bytes| compute_sha256(&bytes)),
        }
    };
    let events = runner.fit_events(built);
    let from = events
        .is_some()
        .then(|| match (runner.events, &built.data) {
            (None, Some(path)) => EventsFrom::Document(path.clone()),
            _ => EventsFrom::Caller,
        });
    let mut out = vec![input(
        "events".into(),
        of_fit("EVENTS".into(), false),
        from,
        events,
    )];
    for value in &built.settings.values {
        let setting = value.definition();
        if !matches!(setting.takes, Takes::File | Takes::Files) {
            continue;
        }
        for path in &value.arguments {
            let path = if value.from_document {
                runner.path(path)
            } else {
                PathBuf::from(path)
            };
            let used = of_fit(format!("--{}", setting.flag), setting.repeats());
            out.push(input(
                setting.flag.replace('-', "_"),
                used,
                None,
                Some(path),
            ));
        }
    }
    out
}

/// Refuses a directory that holds another build than `built` of the document: a fit replaces the
/// last build of its own name and no other.
pub(super) fn is_this_builds(directory: &Path, origin: &Origin<'_>, built: &Built) -> Result<()> {
    let Some(manifest) = std::fs::read(directory.join(MANIFEST))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
    else {
        // What is there is not a build, which the writer itself refuses to replace.
        return Ok(());
    };
    let (name, document) = (&manifest["build"]["name"], &manifest["document"]["path"]);
    let same = |path: &str| {
        let real = |path: &Path| path.canonicalize().ok();
        path == origin.name
            || real(Path::new(path)).is_some_and(|there| real(origin.file) == Some(there))
    };
    if *name == built.target.as_str() && document.as_str().is_some_and(same) {
        return Ok(());
    }
    let word = |value: &Value| value.as_str().unwrap_or("?").to_string();
    bail!(
        "{} holds the build `{}` of {}; name another directory with --out-dir",
        directory.display(),
        word(name),
        word(document)
    )
}

/// A directory being filled, removed if it is never moved into place.
pub(super) struct Staged(pub PathBuf);

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Refuses to replace a directory unless it is empty, or is one of these and holds nothing else.
fn may_be_replaced(directory: &Path, document: &Path, overwrite: bool) -> Result<()> {
    let shown = directory.display();
    if !directory.is_dir() {
        bail!("{shown} is a file; `--out-dir` names a directory");
    }
    let mut names = Vec::new();
    for entry in std::fs::read_dir(directory).with_context(|| format!("read {shown}"))? {
        names.push(entry?.file_name().to_string_lossy().into_owned());
    }
    if names.is_empty() {
        return Ok(());
    }
    if !overwrite {
        bail!("{shown} exists; pass --overwrite to replace it");
    }
    let manifest: Value = std::fs::read(directory.join(MANIFEST))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    if manifest["schema_version"] != BUILD_MANIFEST_SCHEMA {
        bail!("{shown} is not a directory `mantra dsl build` wrote; name another");
    }
    let known = |name: &String| {
        let mut artifacts = manifest["artifacts"].as_array().into_iter().flatten();
        name == MANIFEST || artifacts.any(|a| a["path"] == name.as_str())
    };
    if let Some(other) = names.iter().find(|name| !known(name)) {
        bail!("{shown} also has {other}, which this command did not write; name another directory");
    }
    if document
        .canonicalize()
        .is_ok_and(|d| d.starts_with(directory))
    {
        bail!("{shown} holds the document being read; name another directory");
    }
    Ok(())
}

/// Rows with their columns lined up, each on a line of its own.
fn aligned<R: AsRef<[String]>>(rows: &[R]) -> String {
    let columns = rows.iter().map(|r| r.as_ref().len()).max().unwrap_or(0);
    let width = |column: usize| {
        let cells = rows.iter().filter_map(|r| r.as_ref().get(column));
        cells.map(|cell| cell.chars().count()).max().unwrap_or(0)
    };
    let widths: Vec<usize> = (0..columns).map(width).collect();
    let mut out = String::new();
    for row in rows {
        let cells = row.as_ref().iter().zip(&widths);
        let cells: Vec<String> = cells
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

/// The builds of a document as a table.
pub(super) fn listing(builds: &[Listed], sets: &[String]) -> String {
    let dash = |text: String| {
        if text.is_empty() {
            "\u{2014}".into()
        } else {
            text
        }
    };
    let titles = [
        "BUILD",
        "MODEL",
        "ACCESSORIES",
        "BUILD INPUTS",
        "FIT SETTINGS",
    ];
    // Without settings there is nothing to say of them.
    let columns = if sets.is_empty() { 4 } else { 5 };
    let mut rows = vec![titles.map(String::from)[..columns].to_vec()];
    for b in builds {
        let mark = if b.default { " *" } else { "" };
        let broken = if b.broken { " (has an error)" } else { "" };
        let cells = [
            format!("{}{mark}{broken}", b.build),
            dash(b.model.clone()),
            dash(b.accessories.join(", ")),
            dash(b.inputs.join(", ")),
            dash(b.settings.clone().unwrap_or_default()),
        ];
        rows.push(cells[..columns].to_vec());
    }
    let mut out = aligned(&rows);
    if builds.iter().any(|b| b.default) {
        out.push_str("* built where --build names none");
    } else {
        out.push_str("--build must name one");
    }
    if !sets.is_empty() {
        out.push_str(&format!(
            "\nfit settings to choose with --settings: {}",
            sets.join(", ")
        ));
    }
    for b in builds.iter().filter(|b| !b.after_fit.is_empty()) {
        out.push_str(&format!("\nafter a fit of {}", b.build));
        for figure in &b.after_fit {
            out.push_str(&format!("\n  {}: {}", figure.name, figure.shown()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_is_quoted_where_a_shell_would_split_or_read_it() {
        assert_eq!(shell_word("runs/one.json"), "runs/one.json");
        assert_eq!(shell_word("my runs/$x"), "'my runs/$x'");
        assert_eq!(shell_word("it's"), r"'it'\''s'");
        assert_eq!(shell_word(""), "''");
    }

    #[test]
    fn a_table_lines_up_and_marks_the_default() {
        let row = |build: &str, default, accessories: &[&str], broken| Listed {
            after_fit: Vec::new(),
            build: build.into(),
            default,
            model: "oral".into(),
            accessories: accessories.iter().map(|a| a.to_string()).collect(),
            inputs: Vec::new(),
            settings: None,
            broken,
        };
        let builds = [
            row("base", true, &[], false),
            row("fixed_ka", false, &["held (Ka)"], true),
        ];
        assert_eq!(
            listing(&builds, &[]),
            "BUILD                    MODEL  ACCESSORIES  BUILD INPUTS\n\
             base *                   oral   \u{2014}            \u{2014}\n\
             fixed_ka (has an error)  oral   held (Ka)    \u{2014}\n\
             * built where --build names none"
        );
        assert!(listing(&builds[1..], &[]).ends_with("--build must name one"));
    }
}
