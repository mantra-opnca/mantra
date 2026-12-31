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
use mantra_model_text::{Built, ChosenBy, Construction, Expansion, Host, Listed};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The form of `manifest.json`.
pub const BUILD_MANIFEST_SCHEMA: &str = "mantra.model-text-build/v1alpha1";
const MANIFEST: &str = "manifest.json";
const MODEL: &str = "model.json";
const HELD: &str = "held.json";
const PRIOR: &str = "prior.json";
/// How many created names a build prints; the manifest has them all.
const SHOWN: usize = 40;

/// What a build asks of this program.
pub(super) struct Runner<'a> {
    pub ctx: &'a Ctx<'a>,
    /// Where the document's own paths begin: its directory.
    pub directory: PathBuf,
    pub events: Option<&'a Path>,
}

impl<'a> Runner<'a> {
    pub fn new(ctx: &'a Ctx<'a>, file: &Path, events: Option<&'a Path>) -> Self {
        let directory = file.parent().map(Path::to_path_buf).unwrap_or_default();
        Self {
            ctx,
            directory,
            events,
        }
    }

    /// A path of the document, from where the program runs.
    fn path(&self, written: &str) -> PathBuf {
        self.directory.join(written)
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
    ) -> Result<Construction, String> {
        let events = self.events.ok_or("a FREM construction reads the events")?;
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

/// What a build has that a model file alone does not carry.
pub(super) fn left_behind(built: &Built) -> Option<String> {
    let mut parts = Vec::new();
    if built.held.is_some() {
        parts.push("held parameters");
    }
    if built.prior.is_some() {
        parts.push("a population prior");
    }
    (!parts.is_empty()).then(|| {
        format!(
            "warning: the model alone leaves out {} of `{}`, and a fit of it would not have them; \
             `--out-dir DIR` writes the whole build",
            parts.join(" and "),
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
fn fit_command(artifacts: &[Artifact], directory: &Path, events: Option<&Path>) -> Vec<String> {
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
            words.push(events.map_or("EVENTS.json".into(), |e| e.display().to_string()));
        }
    }
    words
}

/// Where a build came from, for its manifest.
pub(super) struct Origin<'a> {
    /// The document as findings name it.
    pub name: &'a str,
    pub file: &'a Path,
    pub text: &'a str,
}

/// Writes a build into `directory`, whole or not at all, and gives the fit command.
pub(super) fn write_directory(
    built: &Built,
    origin: &Origin<'_>,
    runner: &Runner<'_>,
    directory: &Path,
    overwrite: bool,
) -> Result<String> {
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
    let read = runner.events.filter(|_| built.read_events);
    if let Some(events) = read {
        inputs.push(json!({
            "role": "events",
            "path": events.display().to_string(),
            "sha256": digest(events)?,
        }));
    }
    let mut command = fit_command(&artifacts, directory, runner.events);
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
        // What a fit needs that no file here is.
        "fit_inputs": [{
            "role": "events", "command": "mantra fit", "argument": "EVENTS", "multiplicity": "one",
        }],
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
    for word in &mut command {
        *word = shell_word(word);
    }
    Ok(command.join(" "))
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

/// The builds of a document as a table.
pub(super) fn listing(builds: &[Listed]) -> String {
    let dash = |text: String| {
        if text.is_empty() {
            "\u{2014}".into()
        } else {
            text
        }
    };
    let mut rows = vec![["BUILD", "MODEL", "ACCESSORIES", "BUILD INPUTS"].map(String::from)];
    for b in builds {
        let mark = if b.default { " *" } else { "" };
        let broken = if b.broken { " (has an error)" } else { "" };
        rows.push([
            format!("{}{mark}{broken}", b.build),
            dash(b.model.clone()),
            dash(b.accessories.join(", ")),
            dash(b.inputs.join(", ")),
        ]);
    }
    let width = |column: usize| rows.iter().map(|r| r[column].chars().count()).max();
    let widths: Vec<usize> = (0..4).map(|c| width(c).unwrap_or(0)).collect();
    let mut out = String::new();
    for row in &rows {
        let cells: Vec<String> = row
            .iter()
            .zip(&widths)
            .map(|(cell, width)| format!("{cell:<width$}"))
            .collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    if builds.iter().any(|b| b.default) {
        out.push_str("* built where --build names none");
    } else {
        out.push_str("--build must name one");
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
            broken,
        };
        let builds = [
            row("base", true, &[], false),
            row("fixed_ka", false, &["held (Ka)"], true),
        ];
        assert_eq!(
            listing(&builds),
            "BUILD                    MODEL  ACCESSORIES  BUILD INPUTS\n\
             base *                   oral   \u{2014}            \u{2014}\n\
             fixed_ka (has an error)  oral   held (Ka)    \u{2014}\n\
             * built where --build names none"
        );
        assert!(listing(&builds[1..]).ends_with("--build must name one"));
    }
}
