//! `mantra dsl build` and `mantra dsl builds` (issue #503, `docs/model-text.md`): what a build
//! asks of the rest of MANTRA, and where its files go. Which sections a build has, and what is
//! wrong with them, is `mantra-model-text`'s.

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
use mantra_macros::LoadedSource;
use mantra_model_text::{
    Built, Child, ChosenBy, Construction, EventsFrom, Expansion, Host, Listed, SetChosenBy, Takes,
    DEFAULT_SET,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The form of `manifest.json`.
pub const BUILD_MANIFEST_SCHEMA: &str = "mantra.model-text-build/v1alpha1";
const MANIFEST: &str = "manifest.json";
const MODEL: &str = "model.json";
const HELD: &str = "held.json";
const PRIOR: &str = "prior.json";
const COMPOSITION: &str = "composition.json";
const RECORD: &str = "composition-record.json";
/// How many created names a build prints; the manifest has them all.
const SHOWN: usize = 40;

/// What a build asks of this program.
pub(super) struct Runner<'a> {
    pub ctx: &'a Ctx<'a>,
    /// Where the document's own paths begin: its directory.
    pub directory: PathBuf,
    /// The events the caller gave, which a fit takes before the document's.
    pub events: Option<&'a Path>,
    /// The documents being read, each named by the one before it.
    reading: Vec<PathBuf>,
}

impl<'a> Runner<'a> {
    pub fn new(ctx: &'a Ctx<'a>, file: &Path, events: Option<&'a Path>) -> Self {
        let directory = file.parent().map(Path::to_path_buf).unwrap_or_default();
        Self {
            ctx,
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
        factors: &[Value],
    ) -> Result<Value, String> {
        let written = json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": factors});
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
        let within = Runner {
            ctx: self.ctx,
            directory: file.parent().map(Path::to_path_buf).unwrap_or_default(),
            events: None,
            reading,
        };
        Child::of_document(&text, &within)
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
    for (i, report) in built.reports.iter().enumerate() {
        out.push(Artifact {
            name: format!("report-{}.json", i + 1),
            role: report.role,
            text: json_text(&report.document)?,
            argument: None,
        });
    }
    Ok(out)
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
        inputs.push(json!({
            "role": "model_source",
            "path": source,
            "sha256": digest(&path)?,
        }));
    }
    for child in built.composition.iter().flat_map(|c| &c.children) {
        inputs.push(json!({
            "role": "child_model",
            "child": child.namespace,
            "path": child.source,
            "sha256": digest(&runner.path(&child.source))?,
            "semantic_hash": child.semantic_hash,
        }));
    }
    if let Some(events) = runner.recipe_events(built) {
        inputs.push(json!({
            "role": "events",
            "from": built.read_events,
            "path": events.display().to_string(),
            "sha256": digest(&events)?,
        }));
    }
    let command = fit_command(&artifacts, built, runner, directory);
    let files: Vec<Value> = artifacts
        .iter()
        .map(|a| {
            let used = a.argument.map(|argument| {
                json!({"command": "mantra fit", "argument": argument, "multiplicity": "one"})
            });
            json!({
                "role": a.role,
                "path": a.name,
                "sha256": compute_sha256(a.text.as_bytes()),
                "used_by": used.into_iter().collect::<Vec<_>>(),
            })
        })
        .collect();
    let manifest = json!({
        "schema_version": BUILD_MANIFEST_SCHEMA,
        "mantra_version": env!("CARGO_PKG_VERSION"),
        "document": {"path": origin.name, "sha256": compute_sha256(origin.text.as_bytes())},
        "build": {
            "name": built.target,
            "chosen_by": built.chosen_by,
            "sections": built.sections,
        },
        "semantic_hash": built.package.semantic_hash().map_err(|e| anyhow!("{e}"))?,
        // What the recipes read, which is spent: a fit is given none of it for their sake.
        "build_inputs": inputs,
        "artifacts": files,
        // What a fit reads that no file here is.
        "fit_inputs": fit_inputs(built, runner),
        "settings": built.settings,
        "created": built.created,
        "fit_command": command,
    });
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
    let staged = Staged(beside("new"));
    std::fs::create_dir(&staged.0).with_context(|| format!("create {}", staged.0.display()))?;
    for artifact in &artifacts {
        write_file_atomically(&staged.0.join(&artifact.name), artifact.text.as_bytes())?;
    }
    write_file_atomically(&staged.0.join(MANIFEST), json_text(&manifest)?.as_bytes())?;
    let moved = |from: &Path, to: &Path| {
        std::fs::rename(from, to).with_context(|| format!("write {}", directory.display()))
    };
    if there.is_some() {
        let old = beside("old");
        moved(&target, &old)?;
        if let Err(error) = moved(&staged.0, &target) {
            moved(&old, &target)?;
            return Err(error);
        }
        std::fs::remove_dir_all(&old).with_context(|| format!("remove {}", old.display()))?;
    } else {
        moved(&staged.0, &target)?;
    }
    Ok(command)
}

/// The files a fit of the build reads beside its own: the events, and each that a setting names. A
/// file that is not there has no digest; a build needs none of them.
fn fit_inputs(built: &Built, runner: &Runner<'_>) -> Vec<Value> {
    let file = |path: &Path| {
        let bytes = std::fs::read(path).ok();
        json!({
            "path": path.display().to_string(),
            "sha256": bytes.map(|bytes| compute_sha256(&bytes)),
        })
    };
    let mut events = json!({
        "role": "events", "command": "mantra fit", "argument": "EVENTS", "multiplicity": "one",
    });
    if let Some(path) = runner.fit_events(built) {
        let found = file(&path);
        events["path"] = found["path"].clone();
        events["sha256"] = found["sha256"].clone();
        events["from"] = match (runner.events, &built.data) {
            (None, Some(path)) => json!(EventsFrom::Document(path.clone())),
            _ => json!(EventsFrom::Caller),
        };
    }
    let mut out = vec![events];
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
            let mut input = file(&path);
            input["role"] = json!(setting.flag.replace('-', "_"));
            input["command"] = json!("mantra fit");
            input["argument"] = json!(format!("--{}", setting.flag));
            let many = setting.repeats();
            input["multiplicity"] = json!(if many { "many" } else { "one" });
            out.push(input);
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
struct Staged(PathBuf);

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
