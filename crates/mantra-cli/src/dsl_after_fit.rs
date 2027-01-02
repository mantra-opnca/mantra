//! The figures that accompany a fit (issue #516, `docs/model-text.md` "Figures after a fit"): what
//! the `After fit` rows of a build ask for, checked before the fit, drawn from its finished run, and
//! reported beside them. `mantra dsl fit` draws them once its fit has ended, and `mantra dsl
//! figures` draws them again from a run on disk, fitting nothing.
//!
//! No figure is part of a run: each is drawn by the commands a person would use, from the verified
//! bundle alone, into a directory beside it. A figure that cannot be drawn is reported and stops no
//! other, and the fit is left as it is.

use super::dsl_build::{json_text, DocumentRecord, Runner};
use super::dsl_plot::{self, Inputs, PlotFiles};
use super::figure_cli::{self, PlotRendering, RenderOptions};
use super::plot_cli::verified_manifest;
use super::{build_record, project_cli, Cli, Ctx, Exit, Frontend};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Arg, ArgAction, CommandFactory, Parser};
use mantra_api::bundle::{compute_sha256, RunBundleManifest};
use mantra_api::jobs::write_file_atomically;
use mantra_api::plot::{canonical_digest, Figure};
use mantra_api::plot_render::SUPPORTED_CAPABILITIES;
use mantra_api::project::{self, figures::SourceRule, RunRecord, Store};
use mantra_model_text::syntax::is_plot;
use mantra_model_text::{
    analyze_in, analyze_plot, AfterFit, Argument, BuildRefusal, FigureFrom, OfFit, Position,
    Severity,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::any::TypeId;
use std::path::{Path, PathBuf};

pub(crate) const POST_FIT_SCHEMA: &str = "mantra.post-fit-figures/v1alpha1";
/// The report, in the figures' directory.
const REPORT: &str = "post-fit-figures.json";
/// Where a run goes that is given no directory and has figures to draw, under the document's own.
const RUNS: &str = "runs";

/// What is drawn after one fit, settled before it starts.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Plan {
    document: DocumentRecord,
    /// Where the document's own paths begin.
    directory: PathBuf,
    build: String,
    /// The run the fit writes; none where no figure reads it and the caller asked for none.
    pub bundle: Option<PathBuf>,
    /// Whether `bundle` is this command's choice.
    pub managed: bool,
    /// Where the figures go.
    pub figures: PathBuf,
    project: Option<PathBuf>,
    rows: Vec<Planned>,
}

/// A row with what it names as it was when the plan was made.
#[derive(Debug, Serialize, Deserialize)]
struct Planned {
    row: AfterFit,
    /// The text of the document of a `file(...)`.
    text: Option<String>,
    /// The plotset that a name stood for.
    plotset_id: Option<String>,
}

/// What a command line says of the figures.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Places<'a> {
    pub bundle: Option<&'a Path>,
    pub figures: Option<&'a Path>,
    pub project: Option<&'a Path>,
}

/// The report `post-fit-figures.json`: what was drawn after a fit, from what, and what was not.
#[derive(Debug, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PostFitFigures {
    schema_version: &'static str,
    mantra_version: &'static str,
    document: DocumentRecord,
    /// The build's name; `base` for the model as written.
    build: String,
    fit: FitRecord,
    /// The attempt a project has of the run, where a figure is one of a project.
    #[serde(skip_serializing_if = "Option::is_none")]
    attempt_id: Option<String>,
    figures: Vec<FigureRecord>,
    written: usize,
    unchanged: usize,
    failed: usize,
    /// Those that read a run there is none of.
    skipped: usize,
}

/// The fit as the figures found it. A figure that was drawn says nothing about it.
#[derive(Debug, Default, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FitRecord {
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    objective: Option<String>,
    /// Absent where the run has no result that says so.
    #[serde(skip_serializing_if = "Option::is_none")]
    converged: Option<bool>,
    /// Why the fit has no run to draw from, or did not end well.
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Written,
    /// What is there is the same, byte for byte.
    Unchanged,
    Failed,
    Skipped,
}

/// One `After fit` row, drawn or not.
#[derive(Debug, Serialize, JsonSchema)]
struct FigureRecord {
    #[serde(flatten)]
    row: AfterFit,
    outcome: Outcome,
    /// Why it was not drawn.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    /// The document of a figure, with its digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<DocumentRecord>,
    /// Of the figure's specification.
    #[serde(skip_serializing_if = "Option::is_none")]
    figure_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plotset_id: Option<String>,
    /// What was written, by its path from this report.
    files: Vec<FileRecord>,
    /// The plots of a plotset, each with its own outcome.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    plots: Vec<PlotRendering>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct FileRecord {
    path: String,
    sha256: String,
}

// ---- what a row may say -------------------------------------------------------------------------

/// Where each part of a run is.
struct RunPaths {
    bundle: PathBuf,
    model: PathBuf,
    events: PathBuf,
}

impl RunPaths {
    fn of(bundle: &Path, manifest: &RunBundleManifest) -> Self {
        Self {
            bundle: bundle.into(),
            model: bundle.join(&manifest.model.path),
            events: bundle.join(&manifest.events.path),
        }
    }

    /// Stand-ins for a run that is not there yet.
    fn unfinished() -> Self {
        Self {
            bundle: "RUN".into(),
            model: "RUN/model.json".into(),
            events: "RUN/events.json".into(),
        }
    }

    fn part(&self, part: OfFit) -> String {
        let path = match part {
            OfFit::Bundle => &self.bundle,
            OfFit::Model => &self.model,
            OfFit::Events => &self.events,
        };
        path.display().to_string()
    }
}

/// The words of `mantra plot BUILDER` with `arguments`, as the command's own definition takes them.
fn builder_words(
    builder: &str,
    arguments: &[mantra_model_text::Named],
    run: &RunPaths,
    directory: &Path,
) -> Result<Vec<String>> {
    let mut root = Cli::command();
    root.build();
    let plot = root.find_subcommand("plot").expect("there is a plot group");
    let builders = plot.get_subcommands().map(clap::Command::get_name);
    let builders: Vec<&str> = builders
        .filter(|name| !figure_cli::NOT_BUILDERS.contains(name) && *name != "help")
        .collect();
    let command = plot.find_subcommand(builder);
    let Some(command) = command.filter(|c| builders.contains(&c.get_name())) else {
        bail!(
            "`mantra plot` has no builder `{builder}`; it has {}",
            builders.join(", ")
        );
    };
    let own = |arg: &&Arg| !arg.is_global_set() && !arg.is_hide_set();
    let named = |arg: &Arg| {
        let id = arg.get_id().as_str().replace('_', "-");
        arg.get_long().map_or(id, String::from)
    };
    let known = || {
        let known = command.get_arguments().filter(own).map(named);
        let known = known.filter(|name| !matches!(name.as_str(), "output" | "help"));
        known.collect::<Vec<_>>().join(", ")
    };
    let (mut places, mut flags) = (Vec::new(), Vec::new());
    for argument in arguments {
        let name = argument.name.replace([' ', '_'], "-").to_lowercase();
        if name == "output" {
            bail!("`output` is where the figure goes, which is settled for every figure alike");
        }
        let mut all = command.get_arguments().filter(own);
        let Some(arg) = all.find(|arg| named(arg) == name) else {
            bail!(
                "`mantra plot {builder}` takes no `{}`; it takes {}",
                argument.name,
                known()
            );
        };
        // A file a document names is found from the document.
        let is_path = arg.get_value_parser().type_id() == TypeId::of::<PathBuf>();
        let text = |text: &String| match is_path {
            true => directory.join(text).display().to_string(),
            false => text.clone(),
        };
        let flag = format!("--{name}");
        if !arg.get_action().takes_values() {
            match &argument.value {
                Argument::Text(said) if ["yes", "true"].contains(&said.as_str()) => {
                    flags.push(flag);
                }
                Argument::Text(said) if ["no", "false"].contains(&said.as_str()) => {}
                _ => bail!("`{}` is `yes` or `no`", argument.name),
            }
            continue;
        }
        let values = match &argument.value {
            Argument::Fit(part) => vec![run.part(*part)],
            Argument::Text(said) => vec![text(said)],
            Argument::List(all) => all.iter().map(text).collect(),
        };
        if let Some(index) = arg.get_index() {
            places.push((index, values));
        } else if values.len() > 1 && !matches!(arg.get_action(), ArgAction::Append) {
            bail!(
                "`{}` of `mantra plot {builder}` is given once",
                argument.name
            );
        } else {
            let each = values.into_iter().map(|v| format!("{flag}={v}"));
            flags.extend(each);
        }
    }
    places.sort();
    let mut words = vec!["plot".to_string(), builder.to_string()];
    words.extend(flags);
    if !places.is_empty() {
        words.push("--".into());
        words.extend(places.into_iter().flat_map(|(_, values)| values));
    }
    let line = std::iter::once("mantra".to_string()).chain(words.iter().cloned());
    Cli::try_parse_from(line).map_err(|e| anyhow!("{}", super::dsl_fit::sentence(&e)))?;
    Ok(words)
}

/// The text of the figure in the file at `path`, whose inputs are those a row gives.
fn figure_text(directory: &Path, path: &str, inputs: &[String]) -> Result<String> {
    let file = directory.join(path);
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
    if !is_plot(&text) {
        bail!("{path} is no figure: its first line is not `Plot \"TITLE\"`");
    }
    let none = Inputs::new();
    let analysis = analyze_plot(&text, 1, &PlotFiles::new(&file, &none));
    let mut errors = analysis.diagnostics.iter();
    if let Some(error) = errors.find(|d| d.severity == Severity::Error) {
        let line = Position::of(&text, error.range.start).line;
        bail!("{path}, line {line}: {}", error.message);
    }
    for input in inputs {
        if !analysis.inputs.contains(input) {
            bail!("{path} has no input `{input}`");
        }
    }
    let mut unbound = analysis.inputs.iter().filter(|i| !inputs.contains(i));
    if let Some(input) = unbound.next() {
        bail!("{path} reads a fit as `{input}`; add `{input} = this fit`");
    }
    Ok(text)
}

/// Whether the figure of a row can be made, as far as that is known with no run and no project.
pub(super) fn can_be_made(row: &AfterFit, directory: &Path) -> Result<()> {
    match &row.from {
        FigureFrom::Builder { builder, arguments } => {
            builder_words(builder, arguments, &RunPaths::unfinished(), directory).map(|_| ())
        }
        FigureFrom::File { path, inputs } => figure_text(directory, path, inputs).map(|_| ()),
        FigureFrom::Project { .. } => Ok(()),
    }
}

/// The plotset a row names, by its id, where the project has all that the row asks of it.
fn plotset_of(store: &Store, row: &AfterFit) -> Result<Option<String>> {
    let FigureFrom::Project {
        plotset,
        plot,
        bind,
    } = &row.from
    else {
        return Ok(None);
    };
    let id = store.resolve(plotset).map_err(anyhow::Error::msg)?;
    let recorded = store.plotset(&id).map_err(anyhow::Error::msg)?;
    let checked = figure_cli::check_plotset(&recorded);
    if !checked.valid {
        bail!(
            "the plotset {plotset} is invalid: {}",
            checked.problems.join("; ")
        );
    }
    if let Some(plot) = plot {
        if recorded.plot(plot).is_none() {
            let has: Vec<&str> = recorded.plots.iter().map(|p| p.name.as_str()).collect();
            bail!(
                "the plotset {plotset} has no plot `{plot}`; it has {}",
                has.join(", ")
            );
        }
    }
    for source in bind {
        if !recorded.sources.contains_key(source) {
            let has: Vec<&str> = recorded.sources.keys().map(String::as_str).collect();
            bail!(
                "the plotset {plotset} has no source `{source}`; it has {}",
                has.join(", ")
            );
        }
    }
    let drawn = recorded.plots.iter();
    let drawn = drawn.filter(|p| plot.as_ref().is_none_or(|name| *name == p.name));
    let read: std::collections::BTreeSet<String> = drawn.flat_map(figure_cli::sources_of).collect();
    for (source, rule) in &recorded.sources {
        if read.contains(source) && !bind.contains(source) {
            project::figures::resolve_source(store, source, rule)
                .map_err(|e| anyhow!("the plotset {plotset}: {e}"))?;
        }
    }
    Ok(Some(id))
}

// ---- the plan -----------------------------------------------------------------------------------

/// Whether `name` is one directory or file.
pub(super) fn is_file_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.contains(['/', '\\', ':'])
        && !name.chars().any(char::is_control)
}

/// `RUN-figures`, beside a run.
fn beside(bundle: &Path) -> Result<PathBuf> {
    let name = bundle.file_name();
    let name = name.ok_or_else(|| anyhow!("{} names no directory", bundle.display()))?;
    Ok(bundle.with_file_name(format!("{}-figures", name.to_string_lossy())))
}

/// Refuses a directory that holds anything but the figures of an earlier fit.
fn is_free(figures: &Path) -> Result<()> {
    let is_empty = match std::fs::read_dir(figures) {
        Ok(mut entries) => entries.next().is_none(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(error) => bail!("{}: {error}", figures.display()),
    };
    if !is_empty && !figures.join(REPORT).is_file() {
        bail!(
            "{} has files that no fit drew; say where the figures go with --figures-dir",
            figures.display()
        );
    }
    Ok(())
}

impl Plan {
    /// Settles what is drawn after a fit of `build`, or says which row cannot be and why.
    pub fn of(
        document: DocumentRecord,
        directory: &Path,
        build: &str,
        rows: &[AfterFit],
        places: Places<'_>,
    ) -> Result<Self> {
        let store = match places.project {
            Some(project) => Some(Store::open(project).map_err(anyhow::Error::msg)?),
            None => None,
        };
        let mut planned = Vec::new();
        for row in rows {
            let at = |error: anyhow::Error| error.context(format!("After fit {}", row.name));
            if !is_file_name(&row.name) || format!("{}.json", row.name) == REPORT {
                let why = format!("`{}` is no name for a file", row.name);
                return Err(at(anyhow!(why)));
            }
            can_be_made(row, directory).map_err(at)?;
            let text = match &row.from {
                FigureFrom::File { path, inputs } => {
                    Some(figure_text(directory, path, inputs).map_err(at)?)
                }
                _ => None,
            };
            let plotset_id = match &store {
                Some(store) => plotset_of(store, row).map_err(at)?,
                None if row.reads_a_project() => {
                    let why = "it is drawn from a project; give it with --project DIR";
                    return Err(at(anyhow!(why)));
                }
                None => None,
            };
            planned.push(Planned {
                row: row.clone(),
                text,
                plotset_id,
            });
        }
        let reads_the_fit = rows.iter().any(AfterFit::reads_the_fit);
        let (bundle, managed, figures) = match places.bundle {
            Some(bundle) => (Some(bundle.to_path_buf()), false, beside(bundle)?),
            None => {
                if !is_file_name(build) {
                    bail!("the build `{build}` has no name for a directory; give --bundle DIR");
                }
                let free = |n: &usize| {
                    let run = directory.join(RUNS).join(format!("{build}-{n}"));
                    let figures = beside(&run).ok()?;
                    (!run.exists() && !figures.exists()).then_some((run, figures))
                };
                let (run, figures) = (1..).find_map(|n| free(&n)).expect("a number is free");
                (reads_the_fit.then_some(run), reads_the_fit, figures)
            }
        };
        let figures = places.figures.map_or(figures, Path::to_path_buf);
        is_free(&figures)?;
        Ok(Self {
            document,
            directory: directory.into(),
            build: build.into(),
            bundle,
            managed,
            figures,
            project: places.project.map(Path::to_path_buf),
            rows: planned,
        })
    }

    /// The plan, a line for each figure.
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "after the fit, {} in {}",
            count(self.rows.len(), "figure"),
            self.figures.display()
        )];
        for planned in &self.rows {
            let (row, id) = (&planned.row, &planned.plotset_id);
            let id = id.as_ref().map(|id| format!(" ({id})")).unwrap_or_default();
            out.push(format!("  {}: {}{id}", row.name, row.shown()));
        }
        if let Some(bundle) = self.bundle.as_ref().filter(|_| self.managed) {
            out.push(format!(
                "  they read the run, which goes to {}",
                bundle.display()
            ));
        }
        out.push("  whether the run has what each reads is known once it is there".into());
        out
    }

    /// Takes the place of the figures, so that no other fit chooses it. Two fits of one build that
    /// start together thus have a run each.
    pub fn reserve(&mut self) -> Result<()> {
        let parent = self.figures.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(parent) = parent {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        loop {
            match std::fs::create_dir(&self.figures) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => bail!("create {}: {e}", self.figures.display()),
            }
            let chosen = self.bundle.as_deref().map(beside).transpose()?;
            if !self.managed || chosen.as_ref() != Some(&self.figures) {
                return is_free(&self.figures);
            }
            let run = self.bundle.take().unwrap_or_default();
            let name = run.file_name().unwrap_or_default().to_string_lossy();
            let n: usize = name
                .rsplit_once('-')
                .and_then(|(_, n)| n.parse().ok())
                .unwrap_or(0);
            let next = run.with_file_name(format!("{}-{}", self.build, n + 1));
            self.figures = beside(&next)?;
            self.bundle = Some(next);
        }
    }

    /// Where a fit that would print its result writes it instead, since a run given `--bundle`
    /// prints none.
    pub fn printed(&self) -> PathBuf {
        self.figures.join(".fit.json")
    }

    /// Takes back a place nothing was written to.
    pub fn release(&self) {
        // Only an empty directory goes.
        let _ = std::fs::remove_dir(&self.figures);
    }
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

// ---- the drawing --------------------------------------------------------------------------------

/// What came of the fit, for the figures.
pub(super) struct Ended {
    /// Whether the run at the plan's place is this fit's own.
    pub has_run: bool,
    pub failure: Option<String>,
    /// Whether the fit has just been made: what an earlier one drew in the same place then goes.
    pub fresh: bool,
}

/// A figure drawn: its specification and what its builder warned of.
struct Drawn {
    figure: Figure,
    warnings: Vec<String>,
}

/// A directory for work in progress, which goes when this does.
struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Drawing<'a> {
    frontend: &'a dyn Frontend,
    plan: &'a Plan,
    /// The finished run, verified.
    run: Option<(&'a Path, RunBundleManifest)>,
    /// What every figure of a fit that did not converge says.
    note: Option<String>,
    work: PathBuf,
    /// The attempt the project has of the run, once it is asked for.
    attempt: Option<String>,
}

impl Drawing<'_> {
    fn paths(&self) -> RunPaths {
        match &self.run {
            Some((bundle, manifest)) => RunPaths::of(bundle, manifest),
            None => RunPaths::unfinished(),
        }
    }

    fn spec(&self, planned: &Planned) -> Result<Drawn> {
        let mut drawn = match &planned.row.from {
            FigureFrom::Builder { builder, arguments } => {
                let mut words =
                    builder_words(builder, arguments, &self.paths(), &self.plan.directory)?;
                let spec = self.work.join("spec.json");
                words.insert(2, format!("--output={}", spec.display()));
                let warnings = figure_cli::run_nested(self.frontend, &words)?;
                let bytes = std::fs::read(&spec).context("read the builder's figure")?;
                let figure = mantra_api::plot::read_figure(&bytes, SUPPORTED_CAPABILITIES);
                Drawn {
                    figure: figure.map_err(|e| anyhow!("the builder's figure: {e}"))?,
                    warnings,
                }
            }
            FigureFrom::File { path, inputs } => {
                let run = self.paths().bundle;
                let given = inputs.iter().map(|input| (input.clone(), run.clone()));
                let file = self.plan.directory.join(path);
                let text = planned.text.as_deref().unwrap_or_default();
                match dsl_plot::figure(&file, text, &given.collect())? {
                    Ok((figure, _)) => Drawn {
                        figure,
                        warnings: Vec::new(),
                    },
                    Err(found) => {
                        let errors = found.iter().filter(|d| d.severity == Severity::Error);
                        let errors: Vec<&str> = errors.map(|d| d.message.as_str()).collect();
                        bail!("{path}: {}", errors.join("; "));
                    }
                }
            }
            FigureFrom::Project { .. } => unreachable!("a project draws its own"),
        };
        if let Some(note) = self.note.as_ref().filter(|_| planned.row.reads_the_fit()) {
            if !drawn.figure.notes.contains(note) {
                drawn.figure.notes.push(note.clone());
            }
        }
        Ok(drawn)
    }

    /// Draws a figure of its own into `NAME.json` and `NAME.svg`.
    fn alone(&self, planned: &Planned, record: &mut FigureRecord) -> Result<Outcome> {
        let drawn = self.spec(planned)?;
        record.warnings = drawn.warnings;
        record.figure_digest = Some(canonical_digest(&drawn.figure));
        let name = &planned.row.name;
        let spec = self.work.join(format!("{name}.json"));
        let svg = self.work.join(format!("{name}.svg"));
        write_file_atomically(&spec, json_text(&drawn.figure)?.as_bytes())?;
        let path = |path: &Path| path.display().to_string();
        let words = [
            "plot",
            "render",
            &path(&spec),
            "--format",
            "svg",
            "--output",
        ];
        let mut words: Vec<String> = words.map(String::from).into();
        words.push(path(&svg));
        let said = figure_cli::run_nested(self.frontend, &words)?;
        record.warnings.extend(said);
        let mut outcome = Outcome::Unchanged;
        for file in [spec, svg] {
            let bytes = std::fs::read(&file).with_context(|| format!("read {}", path(&file)))?;
            let name = file.file_name().unwrap_or_default();
            let there = self.plan.figures.join(name);
            if std::fs::read(&there).ok().as_ref() != Some(&bytes) {
                write_file_atomically(&there, &bytes)
                    .with_context(|| format!("write {}", path(&there)))?;
                outcome = Outcome::Written;
            }
            record.files.push(FileRecord {
                path: name.to_string_lossy().into(),
                sha256: compute_sha256(&bytes),
            });
        }
        Ok(outcome)
    }

    /// The attempt a project has of the run: the one on record, or one made now.
    fn attempt(&mut self, store: &Store) -> Result<String> {
        if let Some(attempt) = &self.attempt {
            return Ok(attempt.clone());
        }
        let (bundle, manifest) = self.run.as_ref().expect("a bound figure has a run");
        let run_id = format!("run-{}", manifest.bundle_id);
        let attempt = match store.run(&run_id) {
            Ok(run) => {
                if run != RunRecord::from_bundle_manifest(manifest, &run.attempt_id) {
                    bail!("the project has another run by the id {run_id}");
                }
                run.attempt_id
            }
            Err(_) => {
                let id = project_cli::unused_import_id(store);
                let recorder = project_cli::recorder(self.frontend);
                let made = project::ingest_bundle(store, bundle, &id, &recorder);
                made.map_err(anyhow::Error::msg)?.attempt.attempt_id
            }
        };
        self.attempt = Some(attempt.clone());
        Ok(attempt)
    }

    /// Draws the plots of a project's plotset into `NAME/`, bound to this run.
    fn plotset(&mut self, planned: &Planned, record: &mut FigureRecord) -> Result<Outcome> {
        let (Some(project), Some(id), FigureFrom::Project { plot, bind, .. }) =
            (&self.plan.project, &planned.plotset_id, &planned.row.from)
        else {
            bail!("there is no project to draw it from");
        };
        let store = Store::open(project).map_err(anyhow::Error::msg)?;
        let mut bindings = std::collections::BTreeMap::new();
        for source in bind {
            let attempt = self.attempt(&store)?;
            bindings.insert(source.clone(), SourceRule::Attempt { attempt });
        }
        let options = RenderOptions {
            plots: plot.iter().cloned().collect(),
            theme_patches: Vec::new(),
            export_dir: Some(self.plan.figures.join(&planned.row.name)),
            force: false,
            bindings,
        };
        let recorder = project_cli::recorder(self.frontend);
        let report = figure_cli::render_plotset(self.frontend, &store, id, &options, &recorder)?;
        for export in report.plots.iter().flat_map(|p| &p.exports) {
            let Some(path) = &export.path else { continue };
            let path = Path::new(path);
            let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            let inside = path.strip_prefix(&self.plan.figures).unwrap_or(path);
            record.files.push(FileRecord {
                path: inside.display().to_string(),
                sha256: compute_sha256(&bytes),
            });
        }
        let outcome = match (report.failed, report.written) {
            (0, 0) => Outcome::Unchanged,
            (0, _) => Outcome::Written,
            _ => Outcome::Failed,
        };
        if outcome == Outcome::Failed {
            let failed = report.plots.iter();
            let failed = failed.filter_map(|p| Some(format!("{}: {}", p.plot, p.reason.as_ref()?)));
            record.reason = Some(failed.collect::<Vec<_>>().join("; "));
        }
        record.plots = report.plots;
        Ok(outcome)
    }

    fn draw(&mut self, planned: &Planned, failure: Option<&str>) -> FigureRecord {
        let row = &planned.row;
        let mut record = FigureRecord {
            row: row.clone(),
            outcome: Outcome::Skipped,
            reason: None,
            source: planned.text.as_ref().map(|text| DocumentRecord {
                path: match &row.from {
                    FigureFrom::File { path, .. } => path.clone(),
                    _ => String::new(),
                },
                sha256: compute_sha256(text.as_bytes()),
            }),
            figure_digest: None,
            plotset_id: planned.plotset_id.clone(),
            files: Vec::new(),
            plots: Vec::new(),
            warnings: Vec::new(),
        };
        if row.reads_the_fit() && self.run.is_none() {
            let why = failure.unwrap_or("the fit wrote no run");
            record.reason = Some(format!("it reads the fit, and there is no run: {why}"));
            return record;
        }
        let drawn = if row.reads_a_project() {
            self.plotset(planned, &mut record)
        } else {
            self.alone(planned, &mut record)
        };
        match drawn {
            Ok(outcome) => record.outcome = outcome,
            Err(error) => {
                record.outcome = Outcome::Failed;
                record.figure_digest = None;
                record.files.clear();
                record.reason = Some(match &self.run {
                    Some((_, manifest)) if row.reads_the_fit() => {
                        format!("{error:#} (run {})", manifest.bundle_id)
                    }
                    _ => format!("{error:#}"),
                });
            }
        }
        record
    }
}

/// The files the report in `figures` lists, by their paths from it.
fn listed(figures: &Path) -> Vec<String> {
    let report = std::fs::read(figures.join(REPORT)).unwrap_or_default();
    let report: Value = serde_json::from_slice(&report).unwrap_or_default();
    let drawn = report["figures"].as_array().into_iter().flatten();
    let files = drawn.flat_map(|f| f["files"].as_array().into_iter().flatten());
    let inside = |path: &&str| {
        let mut parts = Path::new(path).components();
        parts.all(|part| matches!(part, std::path::Component::Normal(_)))
    };
    let paths = files.filter_map(|f| f["path"].as_str()).filter(inside);
    paths.map(String::from).collect()
}

/// Draws the figures of `plan`, writes their report, and gives whether every one was drawn.
pub(super) fn draw(frontend: &dyn Frontend, plan: &Plan, ended: &Ended) -> Result<bool> {
    let mut fit = FitRecord {
        failure: ended.failure.clone(),
        ..FitRecord::default()
    };
    let mut note = None;
    let run = match plan.bundle.as_deref().filter(|_| ended.has_run) {
        None => None,
        Some(bundle) => {
            fit.bundle = Some(bundle.display().to_string());
            match verified_manifest(bundle) {
                Ok(manifest) => {
                    fit.bundle_id = Some(manifest.bundle_id.clone());
                    if let Ok(read) = dsl_plot::read_fit(bundle) {
                        fit.objective = Some(read.estimates.objective_name());
                        fit.converged = Some(read.estimates.converged());
                        note = read.bound.notes.into_iter().next();
                    }
                    Some((bundle, manifest))
                }
                Err(error) => {
                    fit.failure.get_or_insert(format!("{error:#}"));
                    None
                }
            }
        }
    };
    std::fs::create_dir_all(&plan.figures)
        .with_context(|| format!("create {}", plan.figures.display()))?;
    let before = listed(&plan.figures);
    let work = plan.figures.join(format!(".work-{}", std::process::id()));
    std::fs::create_dir_all(&work).with_context(|| format!("create {}", work.display()))?;
    let work = Work(work);
    if let Some(note) = &note {
        frontend.warning(note);
    }
    let mut drawing = Drawing {
        frontend,
        plan,
        run,
        note,
        work: work.0.clone(),
        attempt: None,
    };
    let mut figures = Vec::new();
    for planned in &plan.rows {
        let record = drawing.draw(planned, fit.failure.as_deref());
        let name = &record.row.name;
        let paths = || {
            let paths = record.files.iter().map(|f| plan.figures.join(&f.path));
            let paths: Vec<String> = paths.map(|p| p.display().to_string()).collect();
            paths.join(", ")
        };
        let reason = record.reason.as_deref().unwrap_or_default();
        match record.outcome {
            Outcome::Written => frontend.note(&format!("drew {name}: {}", paths())),
            Outcome::Unchanged => frontend.note(&format!("{name} is unchanged: {}", paths())),
            Outcome::Failed => frontend.warning(&format!("{name} was not drawn: {reason}")),
            Outcome::Skipped => frontend.warning(&format!("{name} was skipped: {reason}")),
        }
        for warning in &record.warnings {
            frontend.warning(&format!("{name}: {warning}"));
        }
        figures.push(record);
    }
    let attempt_id = drawing.attempt.take();
    drop(drawing);
    let of = |outcome| figures.iter().filter(|f| f.outcome == outcome).count();
    let report = PostFitFigures {
        schema_version: POST_FIT_SCHEMA,
        mantra_version: env!("CARGO_PKG_VERSION"),
        document: plan.document.clone(),
        build: plan.build.clone(),
        fit,
        attempt_id,
        written: of(Outcome::Written),
        unchanged: of(Outcome::Unchanged),
        failed: of(Outcome::Failed),
        skipped: of(Outcome::Skipped),
        figures,
    };
    if ended.fresh {
        // What an earlier fit drew here would pass for this one's.
        let now: Vec<&String> = report
            .figures
            .iter()
            .flat_map(|f| f.files.iter().map(|f| &f.path))
            .collect();
        for path in before.iter().filter(|path| !now.contains(path)) {
            let _ = std::fs::remove_file(plan.figures.join(path));
        }
    }
    let file = plan.figures.join(REPORT);
    write_file_atomically(&file, json_text(&report)?.as_bytes())
        .with_context(|| format!("write {}", file.display()))?;
    frontend.note(&format!("wrote {}", file.display()));
    Ok(report.failed + report.skipped == 0)
}

// ---- mantra dsl figures -------------------------------------------------------------------------

/// Draws the figures of a build again from a finished run of it.
pub(super) fn again(
    ctx: &Ctx<'_>,
    file: &Path,
    build: Option<&str>,
    places: Places<'_>,
    trusted: bool,
) -> Result<Exit> {
    let (name, text) = super::dsl_cli::source(file)?;
    if is_plot(&text) {
        return Err(dsl_plot::refuse_command(file, "which has no builds"));
    }
    let bundle = places.bundle.expect("the parser asks for a run");
    let manifest = verified_manifest(bundle)?;
    let runner = Runner::new(ctx, file, None, trusted);
    let analysis = analyze_in(&text, 1, &runner);
    let (build, rows) = match analysis.after_fit(build) {
        Ok(found) => found,
        Err(BuildRefusal::Selection(message)) => bail!("{name}: {message}"),
        Err(BuildRefusal::Findings(found)) => {
            for diagnostic in &found {
                ctx.frontend.note(&diagnostic.render(&name, &text));
            }
            return Ok(Exit::Failure);
        }
    };
    if rows.is_empty() {
        bail!("{name}: the build `{build}` has no `After fit` row");
    }
    let document = DocumentRecord {
        path: name.clone(),
        sha256: compute_sha256(text.as_bytes()),
    };
    let kept = manifest.artifacts.iter();
    let kept = kept.filter(|a| a.name == build_record::ASSOCIATION).next();
    match kept {
        None => ctx.frontend.note(&format!(
            "{} does not say which build it is a fit of; its figures are drawn as `{build}`'s",
            bundle.display()
        )),
        Some(kept) => {
            let bytes = std::fs::read(bundle.join(&kept.path))?;
            let said: Value = serde_json::from_slice(&bytes)?;
            if said["build"] != build {
                let fitted = said["build"].as_str().unwrap_or_default();
                bail!(
                    "{} is a fit of the build `{fitted}` and not of `{build}`; name it with \
                     --build {fitted}",
                    bundle.display()
                );
            }
            if said["document"]["sha256"] != document.sha256.as_str() {
                ctx.frontend
                    .note(&format!("{name} has changed since the run was fitted"));
            }
        }
    }
    let plan = Plan::of(document, &runner.directory, build, rows, places)?;
    let ended = Ended {
        has_run: true,
        failure: None,
        fresh: false,
    };
    Ok(match draw(ctx.frontend, &plan, &ended)? {
        true => Exit::Success,
        false => Exit::Failure,
    })
}
