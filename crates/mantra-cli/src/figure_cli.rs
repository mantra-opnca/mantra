//! Plotsets and figures in a project (issue #87, slice 4; `docs/plotting.md` section 6,
//! `docs/project-contract.md` section 19).
//!
//! A plotset's plot is a `mantra plot` command line whose inputs are a project's runs; rendering
//! one materializes each run it reads, runs the plot's check (`mantra vpc`, `mantra nca-check`)
//! and its builder through this binary's own parser and command arms, so a plotset draws exactly
//! what the commands draw, and records a figure: the specification, the resolved theme and every
//! export as objects, and the manifest that names them. A lifecycle move draws the figure again
//! under its new state and records it as a figure superseding the one before. Verification draws
//! it again from what its manifest names and compares the bytes.

use super::{Cli, Command, Frontend};
use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use mantra_api::interop::bundle::BundleEnvironment;
use mantra_api::plot::theme::{resolve, ResolvedTheme, Theme};
use mantra_api::plot::{self, BuilderId, Figure, RenderFormat};
use mantra_api::plot_render::{self, RenderSettings};
use mantra_api::project::figures::{
    self, CheckStep, ComparisonStanding, FigureCheck, FigureExport, FigureManifest, FigurePlot,
    FigureRender, FigureTheme, InputArgument, Lifecycle, PlotArgument, PlotEntry, Plotset,
    ResolvedSource, SourcePart, FIGURE_SCHEMA,
};
use mantra_api::project::{Digest, Recorder, Store};
use serde::Serialize;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const PLOTSET_RENDER_SCHEMA: &str = "mantra.plotset-render/v1alpha1";
pub const PLOTSET_CHECK_SCHEMA: &str = "mantra.plotset-check/v1alpha1";
pub const FIGURE_VERIFICATION_SCHEMA: &str = "mantra.figure-verification/v1alpha1";
pub const FIGURE_RESOLUTION_SCHEMA: &str = "mantra.figure-resolution/v1alpha1";

/// The `mantra plot` subcommands that are not builders: a plotset never names them.
const NOT_BUILDERS: [&str; 5] = ["render", "frames", "validate", "migrate", "theme"];

/// A frontend for a command a rendering runs: its report goes to the file it is told to write,
/// so stdout is dropped, and its warnings are kept for the rendering's report.
struct Nested<'a> {
    parent: &'a dyn Frontend,
    warnings: RefCell<Vec<String>>,
}

impl Frontend for Nested<'_> {
    fn stdout(&self, _: &str) {}
    fn warning(&self, message: &str) {
        self.warnings.borrow_mut().push(message.to_string());
    }
    fn environment(&self) -> BundleEnvironment {
        self.parent.environment()
    }
}

/// Runs `argv` (without the program name) through this binary's parser and command arms.
fn run_nested(parent: &dyn Frontend, argv: &[String]) -> Result<Vec<String>> {
    let nested = Nested {
        parent,
        warnings: RefCell::new(Vec::new()),
    };
    let mut full = vec!["mantra".to_string()];
    full.extend(argv.iter().cloned());
    let exit = crate::run_args(full, &nested)?;
    if !matches!(exit, crate::Exit::Success) {
        bail!("`mantra {}` did not succeed", argv.join(" "));
    }
    Ok(nested.warnings.into_inner())
}

// ---- validation --------------------------------------------------------------------------------

/// The command line an argument list stands for, every input as the placeholder a figure
/// records.
fn placeholders(arguments: &[PlotArgument]) -> Vec<String> {
    arguments.iter().map(PlotArgument::placeholder).collect()
}

/// What `mantra project validate-plotset` reports.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct PlotsetCheck {
    pub schema_version: String,
    pub name: String,
    pub valid: bool,
    pub problems: Vec<String>,
    /// Each plot's command lines, inputs as placeholders.
    pub plots: Vec<PlotLines>,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct PlotLines {
    pub plot: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<Vec<String>>,
    pub builder: Vec<String>,
}

fn parse_problem(error: clap::Error) -> String {
    error
        .render()
        .to_string()
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("does not parse")
        .trim()
        .trim_start_matches("error: ")
        .to_string()
}

/// The document's own problems, and each plot's command lines held to this binary's parser: a
/// builder that is a `mantra plot` builder, arguments it accepts, no `--output` (the rendering
/// gives it).
pub fn check_plotset(plotset: &Plotset) -> PlotsetCheck {
    let mut problems = plotset.problems();
    let mut plots = Vec::new();
    for (index, plot) in plotset.plots.iter().enumerate() {
        let at = format!("plots[{index}] ({})", plot.name);
        // Each input stands as its placeholder, so a parser's complaint names it.
        let dummy = |arguments: &[PlotArgument]| -> Vec<String> { placeholders(arguments) };
        let mut lines = PlotLines {
            plot: plot.name.clone(),
            check: None,
            builder: Vec::new(),
        };
        let all = plot
            .check
            .iter()
            .flat_map(|c| c.arguments.iter())
            .chain(plot.arguments.iter());
        let gives_output = all
            .filter_map(|a| match a {
                PlotArgument::Text(t) => Some(t.as_str()),
                PlotArgument::Input(_) => None,
            })
            .any(|t| t == "--output" || t.starts_with("--output="));
        if gives_output {
            problems.push(format!(
                "{at}: `--output` is the rendering's to give, not an argument"
            ));
        }
        let output = |name: &str| -> Vec<String> {
            if gives_output {
                Vec::new()
            } else {
                vec!["--output".to_string(), name.to_string()]
            }
        };
        if let Some(check) = &plot.check {
            let mut argv = vec![check.command.word().to_string()];
            argv.extend(dummy(&check.arguments));
            argv.extend(output("summary.json"));
            let mut full = vec!["mantra".to_string()];
            full.extend(argv.iter().cloned());
            if let Err(error) = Cli::try_parse_from(&full) {
                problems.push(format!("{at}.check: {}", parse_problem(error)));
            }
            let mut shown = vec![check.command.word().to_string()];
            shown.extend(placeholders(&check.arguments));
            lines.check = Some(shown);
        }
        if NOT_BUILDERS.contains(&plot.builder.as_str()) {
            problems.push(format!(
                "{at}.builder: `{}` draws or checks a figure; a plot names a builder",
                plot.builder
            ));
        } else {
            let mut full = vec![
                "mantra".to_string(),
                "plot".to_string(),
                plot.builder.clone(),
            ];
            full.extend(dummy(&plot.arguments));
            full.extend(output("spec.json"));
            match Cli::try_parse_from(&full) {
                Err(error) => problems.push(format!("{at}: {}", parse_problem(error))),
                Ok(cli) => {
                    if !matches!(cli.command, Command::Plot { .. }) {
                        problems.push(format!("{at}: not a `mantra plot` builder"));
                    }
                }
            }
        }
        let mut shown = vec!["plot".to_string(), plot.builder.clone()];
        shown.extend(placeholders(&plot.arguments));
        lines.builder = shown;
        plots.push(lines);
    }
    PlotsetCheck {
        schema_version: PLOTSET_CHECK_SCHEMA.into(),
        name: plotset.name.clone(),
        valid: problems.is_empty(),
        problems,
        plots,
    }
}

// ---- themes ------------------------------------------------------------------------------------

/// The theme a plot is drawn under: the plotset's base, then its patches, the plot's and the
/// rendering's, in that order.
fn resolve_theme(
    store: &Store,
    plotset: &Plotset,
    plot: &PlotEntry,
    extra: &[serde_json::Value],
) -> Result<ResolvedTheme> {
    let base = match Theme::built_in(&plotset.theme.base) {
        Some(theme) => theme,
        None => {
            store
                .theme(&plotset.theme.base)
                .map_err(anyhow::Error::msg)?
                .theme
        }
    };
    let patches: Vec<serde_json::Value> = plotset
        .theme
        .patches
        .iter()
        .chain(plot.theme_patches.iter())
        .chain(extra.iter())
        .cloned()
        .collect();
    let mut resolved = resolve(&base, &patches).map_err(|problems| {
        anyhow!(
            "plot {}: the theme is invalid: {}",
            plot.name,
            problems.join("; ")
        )
    })?;
    // The base a figure names is the plotset's: a built-in's name or a theme record's id.
    resolved.base = plotset.theme.base.clone();
    Ok(resolved)
}

/// A figure's resolved theme, read back from its object and held to its recorded digest.
fn recorded_theme(store: &Store, figure: &FigureManifest) -> Result<ResolvedTheme> {
    let bytes = store
        .read_object(&figure.theme.object)
        .map_err(anyhow::Error::msg)?;
    let theme: Theme = serde_json::from_slice(&bytes).context("the theme object is not a theme")?;
    let digest = theme.digest();
    if digest != figure.theme.digest {
        bail!(
            "the theme object's digest is {digest}, not the recorded {}",
            figure.theme.digest
        );
    }
    Ok(ResolvedTheme {
        theme,
        base: figure.theme.base.clone(),
        patch_digests: figure.theme.patch_digests.clone(),
        digest,
    })
}

// ---- drawing -----------------------------------------------------------------------------------

fn settings_of(figure: &FigureManifest) -> RenderSettings {
    RenderSettings {
        width: figure.render.width,
        height: figure.render.height,
        dpi: figure.render.dpi,
        status: Some(figure.lifecycle.word().to_string()),
        figure_id: Some(figure.figure_id.clone()),
        watermark: None,
        software: figure.render.software.clone(),
        aliases: figure.aliases.clone(),
        // A project figure is drawn as its scene: a top-down view is a request of `plot render`.
        view: plot_render::View::Scene,
        // A figure with a frame axis is drawn at its poster frame, as its figure declares.
        frame: None,
        id_prefix: String::new(),
    }
}

/// Draws a figure in one format from what its manifest records.
fn draw(
    spec: &Figure,
    theme: &ResolvedTheme,
    figure: &FigureManifest,
    format: RenderFormat,
) -> Result<Vec<u8>> {
    let settings = settings_of(figure);
    Ok(match format {
        RenderFormat::Svg => plot_render::render_svg(spec, theme, &settings)?
            .svg
            .into_bytes(),
        RenderFormat::Png => plot_render::render_png(spec, theme, &settings)?.0,
        RenderFormat::Html => plot_render::render_html(spec, theme, &settings)?
            .html
            .into_bytes(),
    })
}

/// Draws every format of `figure` (whose id is set), publishes the bytes and records the exports.
fn export_all(
    store: &Store,
    spec: &Figure,
    theme: &ResolvedTheme,
    figure: &mut FigureManifest,
    formats: &[RenderFormat],
) -> Result<()> {
    figure.exports.clear();
    for format in formats {
        let bytes = draw(spec, theme, figure, *format)?;
        let digest = store.publish_object(&bytes).map_err(anyhow::Error::msg)?;
        figure.exports.push(FigureExport {
            format: *format,
            digest,
        });
    }
    Ok(())
}

fn extension(format: RenderFormat) -> &'static str {
    match format {
        RenderFormat::Svg => "svg",
        RenderFormat::Png => "png",
        RenderFormat::Html => "html",
    }
}

fn read_spec(store: &Store, figure: &FigureManifest) -> Result<Figure> {
    let bytes = store
        .read_object(&figure.spec)
        .map_err(anyhow::Error::msg)?;
    plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES)
        .map_err(|e| anyhow!("the specification object: {e}"))
}

// ---- rendering a plotset ----------------------------------------------------------------------

/// What `mantra project render-plotset` is asked.
pub struct RenderOptions {
    /// Plots to draw, by name; all when empty.
    pub plots: Vec<String>,
    /// Merge patches after the plot's own.
    pub theme_patches: Vec<serde_json::Value>,
    /// Where each export is also written as `<plot>.<ext>`; the plotset's destination otherwise.
    pub export_dir: Option<PathBuf>,
    /// Record a new figure even where the current one shows the same thing the same way.
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlotOutcome {
    /// A new figure was recorded.
    Written,
    /// The current figure already shows this, drawn this way; nothing was recorded.
    Unchanged,
    /// Nothing was recorded, for the reason given.
    Failed,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct ExportedFile {
    pub format: RenderFormat,
    pub digest: Digest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct PlotRendering {
    pub plot: String,
    pub outcome: PlotOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub figure_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<ResolvedSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exports: Vec<ExportedFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `mantra project render-plotset`: each plot drawn, unchanged, or failed with its reason.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct PlotsetRendering {
    pub schema_version: String,
    pub plotset_id: String,
    pub plotset_name: String,
    pub plots: Vec<PlotRendering>,
    pub written: u64,
    pub unchanged: u64,
    pub failed: u64,
}

/// A directory under the project's cache that is removed when dropped.
struct WorkDir(PathBuf);

impl WorkDir {
    fn new(store: &Store) -> Result<Self> {
        let path = store.root().join("cache").join("figures").join(format!(
            "work-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default()
        ));
        fs::create_dir_all(&path).with_context(|| format!("create {}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The runs a rendering has materialized, by run id.
struct Materialized<'a> {
    store: &'a Store,
    dir: PathBuf,
    runs: BTreeMap<String, (PathBuf, mantra_api::bundle::RunBundleManifest)>,
}

impl Materialized<'_> {
    fn path(&mut self, run_id: &str, part: SourcePart) -> Result<PathBuf> {
        if !self.runs.contains_key(run_id) {
            let dir = self.dir.join(run_id);
            let manifest = mantra_api::project::materialize_run(self.store, run_id, &dir)
                .map_err(anyhow::Error::msg)?;
            self.runs.insert(run_id.to_string(), (dir, manifest));
        }
        let (dir, manifest) = &self.runs[run_id];
        Ok(match part {
            SourcePart::Bundle => dir.clone(),
            SourcePart::Model => dir.join(&manifest.model.path),
            SourcePart::Events => dir.join(&manifest.events.path),
        })
    }
}

impl Materialized<'_> {
    /// `text` with each materialized run's paths written as the source placeholders' run ids,
    /// and the rest of the work directory as `<work>`.
    fn placeholders_in(&self, text: &str, work: &Path, plotset: &Plotset, plot: &str) -> String {
        let mut out = text.to_string();
        let dir = work.join("plots").join(plot);
        for name in plotset.documents.keys() {
            out = out.replace(
                &dir.join(format!("{name}.json")).display().to_string(),
                &format!("<document:{name}>"),
            );
        }
        out = out.replace(&dir.join("summary.json").display().to_string(), "<summary>");
        for (run, (dir, manifest)) in &self.runs {
            for (path, shown) in [
                (dir.join(&manifest.model.path), format!("<{run}/model>")),
                (dir.join(&manifest.events.path), format!("<{run}/events>")),
                (dir.clone(), format!("<{run}>")),
            ] {
                out = out.replace(&path.display().to_string(), &shown);
            }
        }
        out.replace(&work.display().to_string(), "<work>")
    }
}

struct PlotInputs<'a> {
    sources: &'a BTreeMap<String, ResolvedSource>,
    documents: &'a BTreeMap<String, PathBuf>,
    summary: Option<&'a Path>,
}

fn command_line(
    arguments: &[PlotArgument],
    inputs: &PlotInputs<'_>,
    runs: &mut Materialized<'_>,
) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for argument in arguments {
        out.push(match argument {
            PlotArgument::Text(text) => text.clone(),
            PlotArgument::Input(InputArgument {
                source: Some(source),
                part,
                ..
            }) => {
                let resolved = &inputs.sources[source];
                runs.path(&resolved.run_id, part.unwrap_or_default())?
                    .display()
                    .to_string()
            }
            PlotArgument::Input(InputArgument {
                document: Some(document),
                ..
            }) => inputs.documents[document].display().to_string(),
            PlotArgument::Input(_) => inputs
                .summary
                .ok_or_else(|| anyhow!("a summary is read before a check wrote one"))?
                .display()
                .to_string(),
        });
    }
    Ok(out)
}

fn source_names(arguments: &[PlotArgument]) -> Vec<String> {
    let mut out = Vec::new();
    for argument in arguments {
        if let PlotArgument::Input(InputArgument {
            source: Some(source),
            ..
        }) = argument
        {
            if !out.contains(source) {
                out.push(source.clone());
            }
        }
    }
    out
}

fn document_names(arguments: &[PlotArgument]) -> Vec<String> {
    let mut out = Vec::new();
    for argument in arguments {
        if let PlotArgument::Input(InputArgument {
            document: Some(document),
            ..
        }) = argument
        {
            if !out.contains(document) {
                out.push(document.clone());
            }
        }
    }
    out
}

/// Names on the specification the project's attempt and revision, where every run it read came
/// from one.
fn stamp_project(store: &Store, spec: &mut Figure, sources: &[ResolvedSource]) {
    let attempts: Vec<&String> = sources
        .iter()
        .filter_map(|s| s.attempt_id.as_ref())
        .collect();
    let Some(first) = attempts.first() else {
        return;
    };
    if attempts.iter().all(|a| a == first) && spec.provenance.attempt_id.is_none() {
        spec.provenance.attempt_id = Some((*first).clone());
    }
    let revisions: Vec<Option<String>> = attempts
        .iter()
        .map(|a| {
            store
                .attempt(a)
                .ok()
                .and_then(|attempt| store.analysis(&attempt.analysis_id).ok())
                .map(|analysis| analysis.model)
        })
        .collect();
    if let Some(Some(revision)) = revisions.first() {
        if revisions.iter().all(|r| r.as_ref() == Some(revision))
            && spec.provenance.project_revision.is_none()
        {
            spec.provenance.project_revision = Some(revision.clone());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_plot(
    frontend: &dyn Frontend,
    store: &Store,
    plotset: &Plotset,
    plot: &PlotEntry,
    options: &RenderOptions,
    recorder: &Recorder,
    runs: &mut Materialized<'_>,
    work: &Path,
) -> Result<(PlotRendering, Option<FigureManifest>)> {
    let mut rendering = PlotRendering {
        plot: plot.name.clone(),
        outcome: PlotOutcome::Failed,
        figure_id: None,
        short_id: None,
        supersedes: None,
        sources: Vec::new(),
        exports: Vec::new(),
        warnings: Vec::new(),
        reason: None,
    };
    let all_arguments: Vec<PlotArgument> = plot
        .check
        .iter()
        .flat_map(|c| c.arguments.iter())
        .chain(plot.arguments.iter())
        .cloned()
        .collect();
    let mut sources = BTreeMap::new();
    for name in source_names(&all_arguments) {
        let resolved = figures::resolve_source(store, &name, &plotset.sources[&name])
            .map_err(anyhow::Error::msg)?;
        sources.insert(name, resolved);
    }
    rendering.sources = sources.values().cloned().collect();
    let dir = work.join(&plot.name);
    fs::create_dir_all(&dir)?;
    let mut documents = BTreeMap::new();
    let mut document_digests = BTreeMap::new();
    for name in document_names(&all_arguments) {
        let value = &plotset.documents[&name];
        let bytes = serde_json::to_vec_pretty(value)?;
        let path = dir.join(format!("{name}.json"));
        fs::write(&path, &bytes)?;
        let digest = store.publish_object(&bytes).map_err(anyhow::Error::msg)?;
        documents.insert(name.clone(), path);
        document_digests.insert(name, digest);
    }
    let summary_path = dir.join("summary.json");
    let mut check_record = None;
    if let Some(CheckStep { command, arguments }) = &plot.check {
        let inputs = PlotInputs {
            sources: &sources,
            documents: &documents,
            summary: None,
        };
        let mut argv = vec![command.word().to_string()];
        argv.extend(command_line(arguments, &inputs, runs)?);
        argv.extend(["--output".to_string(), summary_path.display().to_string()]);
        let warnings = run_nested(frontend, &argv)
            .with_context(|| format!("the check `mantra {}`", command.word()))?;
        rendering.warnings.extend(warnings);
        let bytes = fs::read(&summary_path).context("read the check's summary")?;
        let summary = store.publish_object(&bytes).map_err(anyhow::Error::msg)?;
        let mut shown = vec![command.word().to_string()];
        shown.extend(placeholders(arguments));
        check_record = Some(FigureCheck {
            command: command.word().to_string(),
            arguments: shown,
            summary,
        });
    }
    let spec_path = dir.join("spec.json");
    let inputs = PlotInputs {
        sources: &sources,
        documents: &documents,
        summary: plot.check.as_ref().map(|_| summary_path.as_path()),
    };
    let mut argv = vec!["plot".to_string(), plot.builder.clone()];
    argv.extend(command_line(&plot.arguments, &inputs, runs)?);
    argv.extend(["--output".to_string(), spec_path.display().to_string()]);
    let warnings = run_nested(frontend, &argv)
        .with_context(|| format!("the builder `mantra plot {}`", plot.builder))?;
    rendering.warnings.extend(warnings);
    let bytes = fs::read(&spec_path).context("read the builder's figure")?;
    let mut spec = plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES)
        .map_err(|e| anyhow!("the builder's figure: {e}"))?;
    let resolved_sources: Vec<ResolvedSource> = sources.values().cloned().collect();
    stamp_project(store, &mut spec, &resolved_sources);
    let spec_bytes = plot::to_json(&spec);
    let spec_digest = store
        .publish_object(&spec_bytes)
        .map_err(anyhow::Error::msg)?;
    let theme = resolve_theme(store, plotset, plot, &options.theme_patches)?;
    let theme_bytes = serde_json::to_vec_pretty(&theme.theme)?;
    let theme_object = store
        .publish_object(&theme_bytes)
        .map_err(anyhow::Error::msg)?;
    let size = plot.size.unwrap_or(plotset.size);
    let formats = plot
        .formats
        .clone()
        .unwrap_or_else(|| plotset.formats.clone());
    let attempts: Vec<String> = resolved_sources
        .iter()
        .filter_map(|s| s.attempt_id.clone())
        .collect();
    let comparisons: Vec<ComparisonStanding> =
        figures::comparison_standings(store, &attempts).map_err(anyhow::Error::msg)?;
    let defaults = RenderSettings::default();
    let current =
        figures::current_figure(store, &plotset.name, &plot.name).map_err(anyhow::Error::msg)?;
    let mut figure = FigureManifest {
        schema_version: FIGURE_SCHEMA.into(),
        figure_id: String::new(),
        title: spec.title.clone(),
        builder: plot.builder.clone(),
        plotset: Some(FigurePlot {
            plotset_id: plotset.plotset_id.clone(),
            plotset_name: plotset.name.clone(),
            plot: plot.name.clone(),
        }),
        sources: resolved_sources,
        arguments: placeholders(&plot.arguments),
        check: check_record,
        documents: document_digests,
        spec: spec_digest,
        figure_digest: spec.digest(),
        theme: FigureTheme {
            name: theme.theme.name.clone(),
            base: theme.base.clone(),
            patch_digests: theme.patch_digests.clone(),
            digest: theme.digest.clone(),
            object: theme_object,
        },
        render: FigureRender {
            width: size.width,
            height: size.height,
            dpi: size.dpi,
            font: plot_render::text::FAMILY.into(),
            renderer: BuilderId {
                name: "mantra-plot-render".into(),
                version: plot_render::VERSION.into(),
            },
            software: defaults.software,
        },
        aliases: plotset.aliases.clone(),
        lifecycle: Lifecycle::Draft,
        note: None,
        supersedes: current.as_ref().map(|c| c.figure_id.clone()),
        comparisons,
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
        exports: Vec::new(),
    };
    if let (Some(current), false) = (&current, options.force) {
        let same = current.figure_digest == figure.figure_digest
            && current.theme.digest == figure.theme.digest
            && current.render == figure.render
            && current.aliases == figure.aliases
            && current.check.as_ref().map(|c| &c.summary)
                == figure.check.as_ref().map(|c| &c.summary)
            && current
                .exports
                .iter()
                .map(|e| e.format)
                .eq(formats.iter().copied())
            && current
                .sources
                .iter()
                .map(|s| (&s.name, &s.run_id))
                .eq(figure.sources.iter().map(|s| (&s.name, &s.run_id)));
        if same {
            rendering.outcome = PlotOutcome::Unchanged;
            rendering.figure_id = Some(current.figure_id.clone());
            rendering.short_id = Some(current.short_id());
            rendering.exports = current
                .exports
                .iter()
                .map(|e| ExportedFile {
                    format: e.format,
                    digest: e.digest.clone(),
                    path: None,
                })
                .collect();
            return Ok((rendering, Some(current.clone())));
        }
    }
    figure = figure.with_id().map_err(anyhow::Error::msg)?;
    export_all(store, &spec, &theme, &mut figure, &formats)?;
    store.record_figure(&figure).map_err(anyhow::Error::msg)?;
    rendering.outcome = PlotOutcome::Written;
    rendering.figure_id = Some(figure.figure_id.clone());
    rendering.short_id = Some(figure.short_id());
    rendering.supersedes = figure.supersedes.clone();
    rendering.exports = figure
        .exports
        .iter()
        .map(|e| ExportedFile {
            format: e.format,
            digest: e.digest.clone(),
            path: None,
        })
        .collect();
    Ok((rendering, Some(figure)))
}

/// Renders a recorded plotset's plots and records a figure for each that changed.
pub fn render_plotset(
    frontend: &dyn Frontend,
    store: &Store,
    plotset_id: &str,
    options: &RenderOptions,
    recorder: &Recorder,
) -> Result<PlotsetRendering> {
    let plotset = store.plotset(plotset_id).map_err(anyhow::Error::msg)?;
    for name in &options.plots {
        if plotset.plot(name).is_none() {
            bail!(
                "plotset {} has no plot `{name}` (it has {})",
                plotset.name,
                plotset
                    .plots
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    let checked = check_plotset(&plotset);
    if !checked.valid {
        bail!("the plotset is invalid: {}", checked.problems.join("; "));
    }
    let destination = match (&options.export_dir, &plotset.destination) {
        (Some(dir), _) => Some(dir.clone()),
        (None, Some(relative)) => Some(store.root().join(relative)),
        (None, None) => None,
    };
    let work = WorkDir::new(store)?;
    let mut runs = Materialized {
        store,
        dir: work.0.join("runs"),
        runs: BTreeMap::new(),
    };
    let mut report = PlotsetRendering {
        schema_version: PLOTSET_RENDER_SCHEMA.into(),
        plotset_id: plotset.plotset_id.clone(),
        plotset_name: plotset.name.clone(),
        plots: Vec::new(),
        written: 0,
        unchanged: 0,
        failed: 0,
    };
    for plot in &plotset.plots {
        if !options.plots.is_empty() && !options.plots.contains(&plot.name) {
            continue;
        }
        let outcome = render_plot(
            frontend,
            store,
            &plotset,
            plot,
            options,
            recorder,
            &mut runs,
            &work.0.join("plots"),
        );
        let mut rendering = match outcome {
            Ok((mut rendering, figure)) => {
                if let (Some(dir), Some(figure)) = (&destination, figure) {
                    for (export, file) in figure.exports.iter().zip(rendering.exports.iter_mut()) {
                        let path = dir.join(format!("{}.{}", plot.name, extension(export.format)));
                        store
                            .copy_object_to(&export.digest, &path)
                            .map_err(anyhow::Error::msg)?;
                        file.path = Some(path.display().to_string());
                    }
                }
                rendering
            }
            Err(error) => PlotRendering {
                // A reason names the inputs as the plotset does, never a path of the work
                // directory the run was materialized in.
                reason: Some(runs.placeholders_in(
                    &format!("{error:#}"),
                    &work.0,
                    &plotset,
                    &plot.name,
                )),
                plot: plot.name.clone(),
                outcome: PlotOutcome::Failed,
                figure_id: None,
                short_id: None,
                supersedes: None,
                sources: Vec::new(),
                exports: Vec::new(),
                warnings: Vec::new(),
            },
        };
        match rendering.outcome {
            PlotOutcome::Written => report.written += 1,
            PlotOutcome::Unchanged => report.unchanged += 1,
            PlotOutcome::Failed => report.failed += 1,
        }
        rendering.warnings.sort();
        rendering.warnings.dedup();
        report.plots.push(rendering);
    }
    Ok(report)
}

// ---- lifecycle ---------------------------------------------------------------------------------

/// Moves a figure forward to `to`: draws it again under that state and records the result as a
/// figure superseding it. A superseded figure does not move; its current successor does.
pub fn transition(
    store: &Store,
    figure_id: &str,
    to: Lifecycle,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<FigureManifest> {
    let figure = store.figure(figure_id).map_err(anyhow::Error::msg)?;
    let all = figures::all_figures(store).map_err(anyhow::Error::msg)?;
    if let Some(later) = figures::superseded_by(&all).get(&figure.figure_id) {
        bail!(
            "figure {} is superseded by {}; move the current figure",
            figure.short_id(),
            later.join(", ")
        );
    }
    figures::transition_allowed(figure.lifecycle, to).map_err(anyhow::Error::msg)?;
    if note.as_deref().is_some_and(|n| n.trim().is_empty()) {
        bail!("a note, where given, says something");
    }
    let spec = read_spec(store, &figure)?;
    let theme = recorded_theme(store, &figure)?;
    let formats: Vec<RenderFormat> = figure.exports.iter().map(|e| e.format).collect();
    let mut moved = FigureManifest {
        figure_id: String::new(),
        lifecycle: to,
        note,
        supersedes: Some(figure.figure_id.clone()),
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
        exports: Vec::new(),
        ..figure
    }
    .with_id()
    .map_err(anyhow::Error::msg)?;
    export_all(store, &spec, &theme, &mut moved, &formats)?;
    store.record_figure(&moved).map_err(anyhow::Error::msg)?;
    Ok(moved)
}

// ---- verification and resolution --------------------------------------------------------------

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct FigureCheckResult {
    pub check: String,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// `mantra project verify-figure`: each figure named (every figure where none is), and whether all
/// of them hold.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct FigureVerification {
    pub schema_version: String,
    pub valid: bool,
    pub figures: Vec<VerifiedFigure>,
}

/// One figure held to its manifest.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct VerifiedFigure {
    pub figure_id: String,
    pub short_id: String,
    pub lifecycle: Lifecycle,
    pub valid: bool,
    pub checks: Vec<FigureCheckResult>,
}

fn push(checks: &mut Vec<FigureCheckResult>, check: &str, outcome: Result<(), String>) {
    checks.push(FigureCheckResult {
        check: check.to_string(),
        passed: outcome.is_ok(),
        detail: outcome.err(),
    });
}

/// Holds a figure to its manifest: the id, every object present with its bytes, the specification
/// and theme to their recorded digests, each export carrying the figure's id, and each export
/// drawn again from the specification, theme and settings to the same bytes. With `file`, the
/// file is held to the figure's exports too.
pub fn verify_figure(
    store: &Store,
    figure_id: &str,
    file: Option<&Path>,
) -> Result<VerifiedFigure> {
    let figure = store.figure(figure_id).map_err(anyhow::Error::msg)?;
    let mut checks = Vec::new();
    push(&mut checks, "manifest", figure.validate());
    let missing: Vec<String> = figure
        .payloads()
        .into_iter()
        .filter_map(|d| {
            let state = store.payload_state(d);
            (state != mantra_api::project::PayloadState::Present)
                .then(|| format!("{d} is {}", state.word()))
        })
        .collect();
    push(
        &mut checks,
        "objects",
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing.join("; "))
        },
    );
    let spec = read_spec(store, &figure);
    push(
        &mut checks,
        "specification",
        match &spec {
            Ok(spec) if spec.digest() == figure.figure_digest => Ok(()),
            Ok(spec) => Err(format!(
                "the specification's digest is {}, not the recorded {}",
                spec.digest(),
                figure.figure_digest
            )),
            Err(error) => Err(format!("{error:#}")),
        },
    );
    let theme = recorded_theme(store, &figure);
    push(
        &mut checks,
        "theme",
        theme.as_ref().map(|_| ()).map_err(|e| format!("{e:#}")),
    );
    for export in &figure.exports {
        let word = extension(export.format);
        let bytes = store.read_object(&export.digest);
        push(
            &mut checks,
            &format!("{word}: carries the figure's id"),
            match &bytes {
                Ok(bytes) => match plot_render::embedded_figure_id(bytes) {
                    Some(id) if id == figure.figure_id => Ok(()),
                    Some(id) => Err(format!("it carries {id}")),
                    None => Err("it carries no figure id".into()),
                },
                Err(error) => Err(error.to_string()),
            },
        );
        push(
            &mut checks,
            &format!("{word}: drawn again to the same bytes"),
            match (&spec, &theme) {
                (Ok(spec), Ok(theme)) => match draw(spec, theme, &figure, export.format) {
                    Ok(again) => {
                        let digest = Digest::of_bytes(&again);
                        if digest == export.digest {
                            Ok(())
                        } else {
                            Err(format!(
                                "drawn again it is {digest}, not the recorded {}",
                                export.digest
                            ))
                        }
                    }
                    Err(error) => Err(format!("{error:#}")),
                },
                _ => Err("the specification or theme could not be read".into()),
            },
        );
    }
    if let Some(path) = file {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let digest = Digest::of_bytes(&bytes);
        push(
            &mut checks,
            &format!("file {}", path.display()),
            match figure.exports.iter().any(|e| e.digest == digest) {
                true => Ok(()),
                false => Err(match plot_render::embedded_figure_id(&bytes) {
                    Some(id) if id == figure.figure_id => format!(
                        "the file names this figure but its bytes ({digest}) are none of its exports: it was altered"
                    ),
                    Some(id) => format!("the file is of figure {id}"),
                    None => format!("the file ({digest}) is none of the figure's exports"),
                }),
            },
        );
    }
    Ok(VerifiedFigure {
        short_id: figure.short_id(),
        lifecycle: figure.lifecycle,
        valid: checks.iter().all(|c| c.passed),
        figure_id: figure.figure_id,
        checks,
    })
}

/// Verifies the figure `text` names, or every figure of the project where none is named.
pub fn verify_figures(
    store: &Store,
    text: Option<&str>,
    file: Option<&Path>,
) -> Result<FigureVerification> {
    let ids = match text {
        Some(text) => vec![figures::resolve_figure(store, text).map_err(anyhow::Error::msg)?],
        None => {
            if file.is_some() {
                bail!("--file is held to one figure: name it");
            }
            store
                .list_ids(mantra_api::project::layout::FIGURES_DIR)
                .map_err(anyhow::Error::msg)?
        }
    };
    let figures = ids
        .iter()
        .map(|id| verify_figure(store, id, file))
        .collect::<Result<Vec<_>>>()?;
    Ok(FigureVerification {
        schema_version: FIGURE_VERIFICATION_SCHEMA.into(),
        valid: figures.iter().all(|f| f.valid),
        figures,
    })
}

/// `mantra project resolve-figure`.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct FigureResolution {
    pub schema_version: String,
    pub figure_id: String,
    pub short_id: String,
    /// `ref`, `prefix`, `bytes` (an export's exact bytes) or `embedded id` (the id a file
    /// carries, its bytes matching no export).
    pub by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<RenderFormat>,
    /// Whether the file's bytes are the figure's export, where a file was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_matches: Option<bool>,
    pub title: String,
    pub lifecycle: Lifecycle,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plotset: Option<FigurePlot>,
    pub superseded_by: Vec<String>,
}

/// The figure a text (a ref, an id, a short id) or a detached file names.
pub fn resolve_named(
    store: &Store,
    text: Option<&str>,
    file: Option<&Path>,
) -> Result<FigureResolution> {
    let (figure_id, by, format, file_matches) = match (text, file) {
        (Some(text), None) => {
            let id = figures::resolve_figure(store, text).map_err(anyhow::Error::msg)?;
            let by = if store
                .refs()
                .map_err(anyhow::Error::msg)?
                .refs
                .contains_key(text)
            {
                "ref"
            } else {
                "prefix"
            };
            (id, by.to_string(), None, None)
        }
        (None, Some(path)) => {
            let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
            match figures::figure_of_bytes(store, &bytes).map_err(anyhow::Error::msg)? {
                Some((figure, format)) => (
                    figure.figure_id,
                    "bytes".to_string(),
                    Some(format),
                    Some(true),
                ),
                None => {
                    let id = plot_render::embedded_figure_id(&bytes).ok_or_else(|| {
                        anyhow!(
                            "{} is no export of this project's figures and carries no figure id",
                            path.display()
                        )
                    })?;
                    store.figure(&id).map_err(anyhow::Error::msg)?;
                    (id, "embedded id".to_string(), None, Some(false))
                }
            }
        }
        _ => bail!("name a figure (a ref, an id or a short id) or give --file, not both"),
    };
    let figure = store.figure(&figure_id).map_err(anyhow::Error::msg)?;
    let all = figures::all_figures(store).map_err(anyhow::Error::msg)?;
    let later = figures::superseded_by(&all)
        .remove(&figure_id)
        .unwrap_or_default();
    Ok(FigureResolution {
        schema_version: FIGURE_RESOLUTION_SCHEMA.into(),
        short_id: figure.short_id(),
        figure_id,
        by,
        format,
        file_matches,
        title: figure.title,
        lifecycle: figure.lifecycle,
        plotset: figure.plotset,
        superseded_by: later,
    })
}

/// Writes one export's verified bytes to `output`.
pub fn export(
    store: &Store,
    figure_id: &str,
    format: RenderFormat,
    output: &Path,
) -> Result<FigureExport> {
    let figure = store.figure(figure_id).map_err(anyhow::Error::msg)?;
    let export = figure.export(format).cloned().ok_or_else(|| {
        anyhow!(
            "figure {} has no {} export (it has {})",
            figure.short_id(),
            extension(format),
            figure
                .exports
                .iter()
                .map(|e| extension(e.format))
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    store
        .copy_object_to(&export.digest, output)
        .map_err(anyhow::Error::msg)?;
    Ok(export)
}

// ---- the starter plotset -----------------------------------------------------------------------

/// A plotset of the diagnostic figures a fit's run holds the artifacts for, and a VPC where a
/// simulation and a request are given: observations with predictions, residuals against time and
/// the population prediction, their QQ plot, shrinkage, the fit trace, and from an uncertainty
/// report the forest, correlations and metric spectrum.
pub fn starter_plotset(
    store: &Store,
    name: &str,
    fit: &str,
    simulation: Option<&str>,
    vpc_request: Option<serde_json::Value>,
) -> Result<Plotset> {
    use mantra_api::project::figures::{PlotSize, PlotsetTheme, SourceRule};
    let fit_id = store.resolve(fit).map_err(anyhow::Error::msg)?;
    let fit_rule = if fit_id.starts_with("run-") {
        SourceRule::Run {
            run: fit_id.clone(),
        }
    } else {
        SourceRule::Attempt {
            attempt: fit_id.clone(),
        }
    };
    let resolved = figures::resolve_source(store, "fit", &fit_rule).map_err(anyhow::Error::msg)?;
    let run = store.run(&resolved.run_id).map_err(anyhow::Error::msg)?;
    if run.command != "fit" {
        bail!(
            "{fit} is a `{}` run; a starter plotset is built on a fit",
            run.command
        );
    }
    let has = |kind: &str| run.artifacts.iter().any(|a| a.kind == kind);
    let source = || {
        PlotArgument::Input(InputArgument {
            source: Some("fit".into()),
            part: None,
            document: None,
            summary: None,
        })
    };
    let text = |t: &str| PlotArgument::Text(t.to_string());
    let entry = |name: &str, builder: &str, arguments: Vec<PlotArgument>| PlotEntry {
        name: name.into(),
        builder: builder.into(),
        check: None,
        arguments,
        theme_patches: Vec::new(),
        size: None,
        formats: None,
    };
    let mut plots = Vec::new();
    if has("population_diagnostics") {
        plots.push(entry(
            "observations",
            "observations",
            vec![source(), text("--diagnostics"), source()],
        ));
        plots.push(entry(
            "cwres-time",
            "residuals",
            vec![source(), text("--kind"), text("cwres")],
        ));
        plots.push(entry(
            "cwres-pred",
            "residuals",
            vec![
                source(),
                text("--kind"),
                text("cwres"),
                text("--against"),
                text("prediction"),
            ],
        ));
        plots.push(entry(
            "cwres-qq",
            "residual-qq",
            vec![source(), text("--kind"), text("cwres")],
        ));
        plots.push(entry("shrinkage", "shrinkage", vec![source()]));
    }
    plots.push(entry("trace", "trace", vec![source()]));
    if has("parameter_uncertainty_report") {
        plots.push(entry("forest", "forest", vec![source()]));
        plots.push(entry("correlation", "correlation", vec![source()]));
        plots.push(entry("spectrum", "spectrum", vec![source()]));
    }
    let mut sources = BTreeMap::new();
    sources.insert("fit".to_string(), fit_rule);
    let mut documents = BTreeMap::new();
    match (simulation, vpc_request) {
        (Some(simulation), Some(request)) => {
            let id = store.resolve(simulation).map_err(anyhow::Error::msg)?;
            let rule = if id.starts_with("run-") {
                SourceRule::Run { run: id }
            } else {
                SourceRule::Attempt { attempt: id }
            };
            let simulated =
                figures::resolve_source(store, "simulation", &rule).map_err(anyhow::Error::msg)?;
            if simulated.command != "simulate" {
                bail!(
                    "{simulation} is a `{}` run, not a simulation",
                    simulated.command
                );
            }
            sources.insert("simulation".into(), rule);
            documents.insert("vpc_request".into(), request);
            let input = |source: &str, part: Option<SourcePart>| {
                PlotArgument::Input(InputArgument {
                    source: Some(source.into()),
                    part,
                    document: None,
                    summary: None,
                })
            };
            plots.push(PlotEntry {
                check: Some(CheckStep {
                    command: figures::CheckCommand::Vpc,
                    arguments: vec![
                        input("fit", Some(SourcePart::Model)),
                        input("fit", Some(SourcePart::Events)),
                        text("--fit"),
                        input("fit", None),
                        text("--simulation"),
                        input("simulation", None),
                        text("--request"),
                        PlotArgument::Input(InputArgument {
                            source: None,
                            part: None,
                            document: Some("vpc_request".into()),
                            summary: None,
                        }),
                    ],
                }),
                ..entry(
                    "vpc",
                    "vpc",
                    vec![PlotArgument::Input(InputArgument {
                        source: None,
                        part: None,
                        document: None,
                        summary: Some(true),
                    })],
                )
            });
        }
        (None, None) => {}
        _ => bail!("a VPC needs both --simulation and --vpc-request"),
    }
    let plotset = Plotset {
        schema_version: mantra_api::project::PLOTSET_SCHEMA.into(),
        plotset_id: String::new(),
        name: name.to_string(),
        description: Some(format!(
            "Diagnostic figures of {fit}{}",
            if documents.is_empty() {
                String::new()
            } else {
                " and its VPC".to_string()
            }
        )),
        theme: PlotsetTheme::default(),
        size: PlotSize::default(),
        formats: vec![RenderFormat::Svg, RenderFormat::Png],
        sources,
        documents,
        plots,
        aliases: BTreeMap::new(),
        destination: None,
        supersedes: None,
        recorded_at: String::new(),
        agent: None,
    };
    let checked = check_plotset(&plotset);
    if !checked.valid {
        bail!(
            "the starter plotset is invalid: {}",
            checked.problems.join("; ")
        );
    }
    Ok(plotset)
}
