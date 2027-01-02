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
pub const STARTER_KINDS_SCHEMA: &str = "mantra.starter-kinds/v1alpha1";
pub const PLOTSET_CHECK_SCHEMA: &str = "mantra.plotset-check/v1alpha1";
pub const FIGURE_VERIFICATION_SCHEMA: &str = "mantra.figure-verification/v1alpha1";
pub const FIGURE_RESOLUTION_SCHEMA: &str = "mantra.figure-resolution/v1alpha1";

/// The `mantra plot` subcommands that are not builders: a plotset never names them.
pub(super) const NOT_BUILDERS: [&str; 5] = ["render", "frames", "validate", "migrate", "theme"];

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
pub(super) fn run_nested(parent: &dyn Frontend, argv: &[String]) -> Result<Vec<String>> {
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
    /// What a valid plotset may not mean: a colour patch drawn over a base theme it was not set
    /// against (issue #471). A warning changes neither `valid` nor the exit status.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Each plot's command lines, inputs as placeholders.
    pub plots: Vec<PlotLines>,
    /// The plots the plotset names and does not draw, each with its reason (issue #380).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<figures::OmittedPlot>,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct PlotLines {
    pub plot: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<Vec<String>>,
    /// The plot's named checks' command lines, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<Vec<String>>,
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
            checks: Vec::new(),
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
        for check in plot.all_checks() {
            let at = match &check.name {
                Some(name) => format!("{at}.checks.{name}"),
                None => format!("{at}.check"),
            };
            let mut argv = vec![check.command.word().to_string()];
            argv.extend(dummy(&check.arguments));
            argv.extend(output("summary.json"));
            let mut full = vec!["mantra".to_string()];
            full.extend(argv.iter().cloned());
            if let Err(error) = Cli::try_parse_from(&full) {
                problems.push(format!("{at}: {}", parse_problem(error)));
            }
            let mut shown = vec![check.command.word().to_string()];
            shown.extend(placeholders(&check.arguments));
            match &check.name {
                Some(_) => lines.checks.push(shown),
                None => lines.check = Some(shown),
            }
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
        warnings: Vec::new(),
        plots,
        omitted: plotset.omitted.clone(),
    }
}

/// The colours a chain of merge patches sets, by member (`colors.text`, `palette.qualitative`):
/// the last patch to name a member decides it. `null` removes the member, never restores the base's.
fn patched_colours(patches: &[serde_json::Value]) -> BTreeMap<String, serde_json::Value> {
    let mut out = BTreeMap::new();
    for patch in patches {
        for group in ["colors", "palette"] {
            for (member, value) in patch
                .get(group)
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
            {
                let at = format!("{group}.{member}");
                if value.is_null() {
                    out.remove(&at);
                } else {
                    out.insert(at, value.clone());
                }
            }
        }
    }
    out
}

/// Where a prepared plotset draws colour patches over a base theme they were not set against: a
/// plot with a base of its own under the plotset's patches, and a plotset that supersedes one,
/// keeps its colour patches and changes the base. Every base is pinned, so a ref and the id it
/// names are one base.
pub fn plotset_warnings(store: &Store, plotset: &Plotset) -> Vec<String> {
    let mut out = Vec::new();
    let names = |colours: &[&String]| {
        colours
            .iter()
            .map(|c| format!("`{c}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let shared = patched_colours(&plotset.theme.patches);
    for (index, plot) in plotset.plots.iter().enumerate() {
        let base = plotset.theme_base_of(plot);
        if base == plotset.theme.base {
            continue;
        }
        // A colour the plot's own patches set is the plot's.
        let own: Vec<serde_json::Value> = plotset
            .theme
            .patches
            .iter()
            .chain(&plot.theme_patches)
            .cloned()
            .collect();
        let drawn = patched_colours(&own);
        let kept: Vec<&String> = shared
            .iter()
            .filter(|(at, value)| drawn.get(*at) == Some(value))
            .map(|(at, _)| at)
            .collect();
        if !kept.is_empty() {
            out.push(format!(
                "plots[{index}] ({}): its own base theme `{base}` is drawn with the plotset's colour patches ({}), set for `{}`",
                plot.name,
                names(&kept),
                plotset.theme.base
            ));
        }
    }
    let Some(earlier) = plotset
        .supersedes
        .as_ref()
        .and_then(|id| store.plotset(id).ok())
    else {
        return out;
    };
    let carried = |at: &str,
                   (old_base, old): (&str, &[serde_json::Value]),
                   (base, new): (&str, &[serde_json::Value])| {
        if old_base == base {
            return None;
        }
        let old = patched_colours(old);
        let new = patched_colours(new);
        let kept: Vec<&String> = new
            .iter()
            .filter(|(at, value)| old.get(*at) == Some(value))
            .map(|(at, _)| at)
            .collect();
        (!kept.is_empty()).then(|| {
            format!(
                "{at}: the colour patches kept from the plotset it supersedes ({}) were set for the base theme `{old_base}`, and the base is now `{base}`",
                names(&kept)
            )
        })
    };
    out.extend(carried(
        "theme.patches",
        (&earlier.theme.base, &earlier.theme.patches),
        (&plotset.theme.base, &plotset.theme.patches),
    ));
    for (index, plot) in plotset.plots.iter().enumerate() {
        if let Some(before) = earlier.plot(&plot.name) {
            out.extend(carried(
                &format!("plots[{index}] ({}).theme_patches", plot.name),
                (earlier.theme_base_of(before), &before.theme_patches),
                (plotset.theme_base_of(plot), &plot.theme_patches),
            ));
        }
    }
    out
}

// ---- themes ------------------------------------------------------------------------------------

/// The theme a plot is drawn under: the plot's own base or else the plotset's, then the plotset's
/// patches, the plot's and the rendering's, in that order.
fn resolve_theme(
    store: &Store,
    plotset: &Plotset,
    plot: &PlotEntry,
    extra: &[serde_json::Value],
) -> Result<ResolvedTheme> {
    let named = plotset.theme_base_of(plot);
    let base = match Theme::built_in(named) {
        Some(theme) => theme,
        None => store.theme(named).map_err(anyhow::Error::msg)?.theme,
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
    // The base a figure names is the one it was drawn under: a built-in's name or a theme
    // record's id.
    resolved.base = named.to_string();
    Ok(resolved)
}

/// Why the theme of each plot of a prepared plotset would be refused when it is drawn: a patch
/// that names no theme member, or a value the theme does not take.
pub fn theme_problems(store: &Store, plotset: &Plotset) -> Vec<String> {
    plotset
        .plots
        .iter()
        .filter_map(|plot| resolve_theme(store, plotset, plot, &[]).err())
        .map(|e| e.to_string())
        .collect()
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
    /// Sources read from another run in this rendering, by name; the plotset's rule otherwise.
    pub bindings: BTreeMap<String, figures::SourceRule>,
}

/// The `--bind SOURCE=RUN|ATTEMPT|REF` entries as rules. A source bound twice or an entry with no
/// `=` is refused; whether the plotset declares the source is `render_plotset`'s to say.
pub fn parse_bindings(
    store: &Store,
    entries: &[String],
) -> Result<BTreeMap<String, figures::SourceRule>> {
    let mut out = BTreeMap::new();
    for entry in entries {
        let (source, target) = entry
            .split_once('=')
            .filter(|(source, target)| !source.is_empty() && !target.is_empty())
            .ok_or_else(|| anyhow!("--bind `{entry}` is not SOURCE=RUN|ATTEMPT|REF"))?;
        let rule =
            figures::binding_rule(store, source, target).map_err(|e| anyhow!("--bind: {e}"))?;
        if out.insert(source.to_string(), rule).is_some() {
            bail!("--bind names the source `{source}` twice");
        }
    }
    Ok(out)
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
    /// The plots the plotset names and does not draw, each with its reason (issue #380).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<figures::OmittedPlot>,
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
        if let Some(entry) = plotset.plots.iter().find(|p| p.name == plot) {
            for name in entry.checks.iter().filter_map(|c| c.name.as_ref()) {
                out = out.replace(
                    &dir.join(format!("summary.{name}.json"))
                        .display()
                        .to_string(),
                    &format!("<summary:{name}>"),
                );
            }
        }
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
    /// The named checks' summaries.
    summaries: &'a BTreeMap<String, PathBuf>,
}

fn command_line(
    arguments: &[PlotArgument],
    inputs: &PlotInputs<'_>,
    runs: &mut Materialized<'_>,
) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for argument in arguments {
        let text = match argument {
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
            PlotArgument::Input(InputArgument {
                summary_of: Some(name),
                ..
            }) => inputs
                .summaries
                .get(name)
                .ok_or_else(|| anyhow!("the check `{name}` wrote no summary before it was read"))?
                .display()
                .to_string(),
            PlotArgument::Input(_) => inputs
                .summary
                .ok_or_else(|| anyhow!("a summary is read before a check wrote one"))?
                .display()
                .to_string(),
        };
        out.push(match argument {
            PlotArgument::Input(input) => input.labelled(text),
            PlotArgument::Text(_) => text,
        });
    }
    Ok(out)
}

/// Every source a plot and its checks read.
pub(super) fn sources_of(plot: &PlotEntry) -> Vec<String> {
    let checks = plot.all_checks().into_iter();
    let checks = checks.flat_map(|check| check.arguments.iter());
    let all: Vec<PlotArgument> = checks.chain(&plot.arguments).cloned().collect();
    source_names(&all)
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
        .all_checks()
        .into_iter()
        .flat_map(|c| c.arguments.iter())
        .chain(plot.arguments.iter())
        .cloned()
        .collect();
    let mut sources = BTreeMap::new();
    let mut bindings = BTreeMap::new();
    for name in source_names(&all_arguments) {
        let bound = options.bindings.get(&name);
        if let Some(rule) = bound {
            bindings.insert(name.clone(), rule.clone());
        }
        let rule = bound.unwrap_or(&plotset.sources[&name]);
        let resolved = figures::resolve_source(store, &name, rule).map_err(anyhow::Error::msg)?;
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
    let mut check_records = Vec::new();
    let mut summaries = BTreeMap::new();
    let no_summaries = BTreeMap::new();
    for CheckStep {
        name,
        command,
        arguments,
    } in plot.all_checks()
    {
        let path = match name {
            Some(name) => dir.join(format!("summary.{name}.json")),
            None => summary_path.clone(),
        };
        let inputs = PlotInputs {
            sources: &sources,
            documents: &documents,
            summary: None,
            summaries: &no_summaries,
        };
        let mut argv = vec![command.word().to_string()];
        argv.extend(command_line(arguments, &inputs, runs)?);
        argv.extend(["--output".to_string(), path.display().to_string()]);
        let warnings = run_nested(frontend, &argv).with_context(|| match name {
            Some(name) => format!("the check `{name}` (`mantra {}`)", command.word()),
            None => format!("the check `mantra {}`", command.word()),
        })?;
        rendering.warnings.extend(warnings);
        let bytes = fs::read(&path).context("read the check's summary")?;
        let summary = store.publish_object(&bytes).map_err(anyhow::Error::msg)?;
        let mut shown = vec![command.word().to_string()];
        shown.extend(placeholders(arguments));
        let record = FigureCheck {
            name: name.clone(),
            command: command.word().to_string(),
            arguments: shown,
            summary,
        };
        match name {
            Some(name) => {
                summaries.insert(name.clone(), path);
                check_records.push(record);
            }
            None => check_record = Some(record),
        }
    }
    let spec_path = dir.join("spec.json");
    let inputs = PlotInputs {
        sources: &sources,
        documents: &documents,
        summary: plot.check.as_ref().map(|_| summary_path.as_path()),
        summaries: &summaries,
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
    let current = figures::current_figure(store, &plotset.name, &plot.name, &bindings)
        .map_err(anyhow::Error::msg)?;
    let mut figure = FigureManifest {
        schema_version: FIGURE_SCHEMA.into(),
        figure_id: String::new(),
        title: spec.title.clone(),
        builder: plot.builder.clone(),
        plotset: Some(FigurePlot {
            plotset_id: plotset.plotset_id.clone(),
            plotset_name: plotset.name.clone(),
            plot: plot.name.clone(),
            bindings,
        }),
        sources: resolved_sources,
        arguments: placeholders(&plot.arguments),
        check: check_record,
        checks: check_records,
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
                .checks
                .iter()
                .map(|c| &c.summary)
                .collect::<Vec<_>>()
                == figure.checks.iter().map(|c| &c.summary).collect::<Vec<_>>()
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
    for source in options.bindings.keys() {
        if !plotset.sources.contains_key(source) {
            bail!(
                "plotset {} declares no source `{source}` to bind (it has {})",
                plotset.name,
                plotset
                    .sources
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    // A binding that says what the plotset says is no binding: the figures are the plotset's own.
    let options = &RenderOptions {
        plots: options.plots.clone(),
        theme_patches: options.theme_patches.clone(),
        export_dir: options.export_dir.clone(),
        force: options.force,
        bindings: options
            .bindings
            .iter()
            .filter(|(source, rule)| plotset.sources[*source] != **rule)
            .map(|(source, rule)| (source.clone(), rule.clone()))
            .collect(),
    };
    if let (None, Some(destination), false) = (
        &options.export_dir,
        &plotset.destination,
        options.bindings.is_empty(),
    ) {
        bail!(
            "plotset {} writes its own figures to `{destination}`; give --export-dir so that a rendering with --bind does not replace them",
            plotset.name
        );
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
        omitted: plotset.omitted.clone(),
    };
    for omitted in &plotset.omitted {
        frontend.warning(&format!(
            "plot `{}` ({}) is not drawn: {}",
            omitted.name, omitted.builder, omitted.reason
        ));
    }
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

/// What a figure was drawn from, which its manifest names beside the exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FigurePart {
    /// The `mantra.plot-spec` document.
    Spec,
    /// The resolved theme.
    Theme,
}

/// Writes the stored bytes of a figure's specification or theme to `output` (issue #517), after the
/// document is read and held to the digest the manifest records for it.
pub fn export_source(
    store: &Store,
    figure_id: &str,
    part: FigurePart,
    output: &Path,
) -> Result<Digest> {
    let figure = store.figure(figure_id).map_err(anyhow::Error::msg)?;
    let object = match part {
        FigurePart::Spec => {
            let digest = read_spec(store, &figure)?.digest();
            if digest != figure.figure_digest {
                bail!(
                    "the specification object is a figure of digest {digest}, not the recorded {}",
                    figure.figure_digest
                );
            }
            &figure.spec
        }
        FigurePart::Theme => {
            recorded_theme(store, &figure)?;
            &figure.theme.object
        }
    };
    store
        .copy_object_to(object, output)
        .map_err(anyhow::Error::msg)?;
    Ok(object.clone())
}

// ---- the starter plotsets ----------------------------------------------------------------------

/// What a starter plotset is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum StarterKind {
    /// The diagnostic figures of a fit.
    FitDiagnostics,
    /// The figures of a FREM analysis: effects as a forest, a ridgeline and the two combined,
    /// effect profiles, remaining variability, the joint and the observed correlations, and a
    /// stratified VPC.
    CovariateFrem,
    /// The figures of a covariate search or screen: its path and candidate evidence, the
    /// selected model's effects, the observed correlations, the base and selected models'
    /// estimates and their matched, stratified VPC.
    CovariateSearch,
}

/// The runs and documents a starter plotset is written from, each a project attempt, run or ref
/// name.
#[derive(Debug, Clone, Default)]
pub struct StarterInputs {
    /// The fit: the one diagnosed, the response model checked beside a FREM analysis, or a
    /// search's base model.
    pub fit: Option<String>,
    /// A simulation of `fit` on its events.
    pub simulation: Option<String>,
    pub vpc_request: Option<serde_json::Value>,
    /// `covariate-frem`: the `mantra frem report --bundle` run.
    pub frem_report: Option<String>,
    /// `covariate-search`: the search, stepwise or screen run.
    pub search: Option<String>,
    /// `covariate-search`: the fit of the selected model, and its simulation.
    pub refit: Option<String>,
    pub refit_simulation: Option<String>,
    /// `covariate-search`: a `mantra postre full-model --bundle` run.
    pub full_model: Option<String>,
}

/// A starter under construction: its sources, documents, plots and what it could not write.
struct Starter<'a> {
    store: &'a Store,
    sources: BTreeMap<String, figures::SourceRule>,
    runs: BTreeMap<String, mantra_api::project::RunRecord>,
    documents: BTreeMap<String, serde_json::Value>,
    plots: Vec<PlotEntry>,
    omitted: Vec<figures::OmittedPlot>,
}

fn text(t: &str) -> PlotArgument {
    PlotArgument::Text(t.to_string())
}

fn input(source: &str, part: Option<SourcePart>) -> PlotArgument {
    PlotArgument::Input(InputArgument {
        source: Some(source.into()),
        part,
        ..Default::default()
    })
}

fn entry(name: &str, builder: &str, arguments: Vec<PlotArgument>) -> PlotEntry {
    PlotEntry {
        name: name.into(),
        builder: builder.into(),
        check: None,
        checks: Vec::new(),
        arguments,
        theme_base: None,
        theme_patches: Vec::new(),
        size: None,
        formats: None,
    }
}

/// The size a starter gives a plot whose panels or rows need more than the plotset's default.
fn starter_size(name: &str) -> Option<figures::PlotSize> {
    let (width, height) = match name {
        "effects-forest" | "effects-ridgeline" => (900.0, 640.0),
        "effects-combined" | "estimates" => (1200.0, 900.0),
        "search-path" | "search-candidates" => (900.0, 560.0),
        "vpc-stratified" | "vpc-matched" => (1000.0, 760.0),
        name if name.starts_with("effect-profile-") => (900.0, 480.0),
        _ => return None,
    };
    Some(figures::PlotSize {
        width,
        height,
        ..figures::PlotSize::default()
    })
}

impl<'a> Starter<'a> {
    fn new(store: &'a Store) -> Self {
        Self {
            store,
            sources: BTreeMap::new(),
            runs: BTreeMap::new(),
            documents: BTreeMap::new(),
            plots: Vec::new(),
            omitted: Vec::new(),
        }
    }

    /// Declares `name` as the run `reference` resolves to; a source no plot comes to read is
    /// dropped at the end.
    fn source(&mut self, name: &str, reference: &str) -> Result<&mantra_api::project::RunRecord> {
        let id = self.store.resolve(reference).map_err(anyhow::Error::msg)?;
        let rule = if id.starts_with("run-") {
            figures::SourceRule::Run { run: id }
        } else {
            figures::SourceRule::Attempt { attempt: id }
        };
        let resolved =
            figures::resolve_source(self.store, name, &rule).map_err(anyhow::Error::msg)?;
        let run = self
            .store
            .run(&resolved.run_id)
            .map_err(anyhow::Error::msg)?;
        self.sources.insert(name.to_string(), rule);
        self.runs.insert(name.to_string(), run);
        Ok(&self.runs[name])
    }

    fn has(&self, source: &str, kind: &str) -> bool {
        self.runs
            .get(source)
            .is_some_and(|run| run.artifacts.iter().any(|a| a.kind == kind))
    }

    /// The first artifact of one of `kinds` in `source`, parsed.
    fn artifact(&self, source: &str, kinds: &[&str]) -> Option<serde_json::Value> {
        let run = self.runs.get(source)?;
        let artifact = run
            .artifacts
            .iter()
            .find(|a| kinds.contains(&a.kind.as_str()))?;
        let bytes = self.store.read_object(&artifact.digest).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn plot(&mut self, name: &str, builder: &str, arguments: Vec<PlotArgument>) {
        let mut plot = entry(name, builder, arguments);
        plot.size = starter_size(name);
        self.plots.push(plot);
    }

    /// Writes the plot where `reason` is none; records it as omitted, with the reason, otherwise.
    fn plot_unless(
        &mut self,
        reason: Option<String>,
        name: &str,
        builder: &str,
        arguments: Vec<PlotArgument>,
    ) {
        match reason {
            None => self.plot(name, builder, arguments),
            Some(reason) => self.omitted.push(figures::OmittedPlot {
                name: name.into(),
                builder: builder.into(),
                reason,
            }),
        }
    }

    /// The `mantra vpc` check of `fit` against `simulation` under the plotset's request.
    fn vpc_check(name: Option<&str>, fit: &str, simulation: &str) -> CheckStep {
        CheckStep {
            name: name.map(str::to_string),
            command: figures::CheckCommand::Vpc,
            arguments: vec![
                input(fit, Some(SourcePart::Model)),
                input(fit, Some(SourcePart::Events)),
                text("--fit"),
                input(fit, None),
                text("--simulation"),
                input(simulation, None),
                text("--request"),
                PlotArgument::Input(InputArgument {
                    document: Some("vpc_request".into()),
                    ..Default::default()
                }),
            ],
        }
    }

    /// A simulation source, held to be a `simulate` run.
    fn simulation(&mut self, name: &str, reference: &str) -> Result<()> {
        let command = self.source(name, reference)?.command.clone();
        if command != "simulate" {
            bail!("{reference} is a `{command}` run, not a simulation");
        }
        Ok(())
    }

    fn finish(mut self, name: &str, description: String) -> Result<Plotset> {
        use mantra_api::project::figures::{PlotSize, PlotsetTheme};
        if self.plots.is_empty() {
            bail!(
                "the starter has no plot it can write: {}",
                self.omitted
                    .iter()
                    .map(|o| format!("{} ({})", o.name, o.reason))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
        }
        // A plotset declares only what a plot reads.
        let read = |arguments: &[PlotArgument], what: fn(&InputArgument) -> Option<&String>| {
            arguments
                .iter()
                .filter_map(|a| match a {
                    PlotArgument::Input(i) => what(i).cloned(),
                    PlotArgument::Text(_) => None,
                })
                .collect::<Vec<_>>()
        };
        let mut sources_read = Vec::new();
        let mut documents_read = Vec::new();
        for plot in &self.plots {
            for arguments in plot
                .all_checks()
                .into_iter()
                .map(|c| &c.arguments)
                .chain([&plot.arguments])
            {
                sources_read.extend(read(arguments, |i| i.source.as_ref()));
                documents_read.extend(read(arguments, |i| i.document.as_ref()));
            }
        }
        self.sources.retain(|name, _| sources_read.contains(name));
        self.documents
            .retain(|name, _| documents_read.contains(name));
        let plotset = Plotset {
            schema_version: mantra_api::project::PLOTSET_SCHEMA.into(),
            plotset_id: String::new(),
            name: name.to_string(),
            description: Some(description),
            theme: PlotsetTheme::default(),
            size: PlotSize::default(),
            formats: vec![RenderFormat::Svg, RenderFormat::Png],
            sources: self.sources,
            documents: self.documents,
            plots: self.plots,
            omitted: self.omitted,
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
}

/// One input of a starter plotset, as `mantra project starter-plotset` takes it.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct StarterInput {
    /// The flag that gives it (`--fit`).
    pub flag: String,
    /// Whether the starter is refused without it. An optional input's figures are otherwise
    /// listed in the plotset's `omitted`.
    pub required: bool,
    /// The plotset source the run is bound to, which `render-plotset --bind` names; absent for an
    /// input that is a document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// What it is.
    pub description: String,
    /// Flags given with it or not at all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub together_with: Vec<String>,
}

/// One kind of starter plotset and what it is written from.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct StarterKindEntry {
    /// The value `--kind` takes.
    pub kind: String,
    /// Whether it is the kind without `--kind`.
    pub default: bool,
    pub description: String,
    /// The plotset's name without `--plotset-name`.
    pub plotset_name: String,
    pub inputs: Vec<StarterInput>,
}

/// `mantra project starter-kinds`: every starter plotset with the inputs it reads.
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct StarterKinds {
    /// Always `mantra.starter-kinds/v1alpha1`.
    pub schema_version: String,
    pub kinds: Vec<StarterKindEntry>,
}

/// A row of the starters' input table: the flag, the plotset source it binds, whether it is
/// required, what it is and the flags it goes with.
type InputRow = (
    &'static str,
    Option<&'static str>,
    bool,
    &'static str,
    &'static [&'static str],
);

impl StarterKind {
    /// The value `--kind` takes.
    fn word(self) -> &'static str {
        match self {
            Self::FitDiagnostics => "fit-diagnostics",
            Self::CovariateFrem => "covariate-frem",
            Self::CovariateSearch => "covariate-search",
        }
    }

    /// The plotset's name where none is given.
    pub fn plotset_name(self) -> &'static str {
        match self {
            Self::FitDiagnostics => "diagnostics",
            Self::CovariateFrem => "covariates-frem",
            Self::CovariateSearch => "covariates-search",
        }
    }

    /// The inputs the starter reads: the one table its refusals and `starter-kinds` both read.
    fn inputs(self) -> &'static [InputRow] {
        match self {
            Self::FitDiagnostics => &[
                ("--fit", Some("fit"), true, "the fit the figures diagnose", &[]),
                (
                    "--simulation",
                    Some("simulation"),
                    false,
                    "a simulation of the fit (`simulate --fit`), for its VPC",
                    &["--vpc-request"],
                ),
                (
                    "--vpc-request",
                    None,
                    false,
                    "the VPC request, kept in the plotset as a document",
                    &["--simulation"],
                ),
            ],
            Self::CovariateFrem => &[
                (
                    "--frem-report",
                    Some("frem"),
                    true,
                    "the run `mantra frem report --bundle` wrote",
                    &[],
                ),
                (
                    "--fit",
                    Some("fit"),
                    false,
                    "the response model's fit whose stratified VPC stands beside the FREM analysis",
                    &["--simulation", "--vpc-request"],
                ),
                (
                    "--simulation",
                    Some("simulation"),
                    false,
                    "a simulation of `--fit`, for its VPC",
                    &["--fit", "--vpc-request"],
                ),
                (
                    "--vpc-request",
                    None,
                    false,
                    "the stratified VPC request, kept in the plotset as a document",
                    &["--fit", "--simulation"],
                ),
            ],
            Self::CovariateSearch => &[
                (
                    "--search",
                    Some("search"),
                    true,
                    "the run of a search, a stepwise search, a score screen, a LASSO or a projection",
                    &[],
                ),
                ("--fit", Some("base"), false, "the search's base model's fit", &[]),
                ("--refit", Some("refit"), false, "the selected model's fit", &[]),
                (
                    "--full-model",
                    Some("full_model"),
                    false,
                    "the run `mantra postre full-model --bundle` wrote",
                    &[],
                ),
                (
                    "--simulation",
                    Some("base_simulation"),
                    false,
                    "a simulation of the base model's fit, for the matched VPC",
                    &["--fit", "--refit", "--refit-simulation", "--vpc-request"],
                ),
                (
                    "--refit-simulation",
                    Some("refit_simulation"),
                    false,
                    "a simulation of the selected model's fit on the same events, for the matched VPC",
                    &["--fit", "--refit", "--simulation", "--vpc-request"],
                ),
                (
                    "--vpc-request",
                    None,
                    false,
                    "the matched VPC's request, kept in the plotset as a document",
                    &["--fit", "--refit", "--simulation", "--refit-simulation"],
                ),
            ],
        }
    }
}

pub fn starter_kinds() -> StarterKinds {
    use clap::ValueEnum;
    StarterKinds {
        schema_version: STARTER_KINDS_SCHEMA.into(),
        kinds: StarterKind::value_variants()
            .iter()
            .map(|kind| StarterKindEntry {
                kind: kind.word().into(),
                default: *kind == StarterKind::FitDiagnostics,
                description: kind
                    .to_possible_value()
                    .and_then(|v| v.get_help().map(ToString::to_string))
                    .unwrap_or_default(),
                plotset_name: kind.plotset_name().into(),
                inputs: kind
                    .inputs()
                    .iter()
                    .map(|(flag, source, required, description, with)| StarterInput {
                        flag: (*flag).into(),
                        required: *required,
                        source: source.map(str::to_string),
                        description: (*description).into(),
                        together_with: with.iter().map(|f| (*f).to_string()).collect(),
                    })
                    .collect(),
            })
            .collect(),
    }
}

impl StarterInputs {
    /// Refuses a run a `kind` starter does not read, and one it cannot be written without.
    fn check(&self, kind: StarterKind) -> Result<()> {
        let given = [
            ("--fit", self.fit.is_some()),
            ("--simulation", self.simulation.is_some()),
            ("--vpc-request", self.vpc_request.is_some()),
            ("--frem-report", self.frem_report.is_some()),
            ("--search", self.search.is_some()),
            ("--refit", self.refit.is_some()),
            ("--refit-simulation", self.refit_simulation.is_some()),
            ("--full-model", self.full_model.is_some()),
        ];
        let read = kind.inputs();
        for (flag, supplied) in given {
            if supplied && !read.iter().any(|row| row.0 == flag) {
                bail!("{flag} is not read by a `{}` starter", kind.word());
            }
        }
        for (flag, supplied) in given {
            if !supplied && read.iter().any(|row| row.0 == flag && row.2) {
                bail!("a `{}` starter needs {flag}", kind.word());
            }
        }
        Ok(())
    }
}

/// The stratifying covariate of a VPC request, where it declares one.
fn stratified_by(request: &serde_json::Value) -> Option<&str> {
    request.get("stratify")?.get("covariate")?.as_str()
}

/// A starter plotset (`mantra project starter-plotset --kind`). Each figure the inputs cannot
/// supply is recorded in the plotset's `omitted` with the reason, never silently left out.
pub fn starter_plotset(
    store: &Store,
    name: &str,
    kind: StarterKind,
    inputs: StarterInputs,
) -> Result<Plotset> {
    inputs.check(kind)?;
    match kind {
        StarterKind::FitDiagnostics => fit_diagnostics_starter(store, name, inputs),
        StarterKind::CovariateFrem => covariate_frem_starter(store, name, inputs),
        StarterKind::CovariateSearch => covariate_search_starter(store, name, inputs),
    }
}

/// A plotset of the diagnostic figures a fit's run holds the artifacts for, and a VPC where a
/// simulation and a request are given: observations with predictions, residuals against time and
/// the population prediction, their QQ plot, shrinkage, the fit trace, and from an uncertainty
/// report the forest, correlations and metric spectrum.
fn fit_diagnostics_starter(store: &Store, name: &str, inputs: StarterInputs) -> Result<Plotset> {
    let fit = inputs.fit.as_deref().unwrap_or_default();
    let mut starter = Starter::new(store);
    let command = starter.source("fit", fit)?.command.clone();
    if command != "fit" {
        bail!("{fit} is a `{command}` run; a starter plotset is built on a fit");
    }
    let source = || input("fit", None);
    let diagnostics = (!starter.has("fit", "population_diagnostics"))
        .then(|| "the fit's run holds no population diagnostics".to_string());
    starter.plot_unless(
        diagnostics.clone(),
        "observations",
        "observations",
        vec![source(), text("--diagnostics"), source()],
    );
    starter.plot_unless(
        diagnostics.clone(),
        "cwres-time",
        "residuals",
        vec![source(), text("--kind"), text("cwres")],
    );
    starter.plot_unless(
        diagnostics.clone(),
        "cwres-pred",
        "residuals",
        vec![
            source(),
            text("--kind"),
            text("cwres"),
            text("--against"),
            text("prediction"),
        ],
    );
    starter.plot_unless(
        diagnostics.clone(),
        "cwres-qq",
        "residual-qq",
        vec![source(), text("--kind"), text("cwres")],
    );
    starter.plot_unless(diagnostics, "shrinkage", "shrinkage", vec![source()]);
    starter.plot("trace", "trace", vec![source()]);
    let uncertainty = (!starter.has("fit", "parameter_uncertainty_report"))
        .then(|| "the fit's run holds no parameter uncertainty report".to_string());
    starter.plot_unless(uncertainty.clone(), "forest", "forest", vec![source()]);
    starter.plot_unless(
        uncertainty.clone(),
        "correlation",
        "correlation",
        vec![source()],
    );
    starter.plot_unless(uncertainty, "spectrum", "spectrum", vec![source()]);
    let with_vpc = match (&inputs.simulation, inputs.vpc_request) {
        (Some(simulation), Some(request)) => {
            starter.simulation("simulation", simulation)?;
            starter.documents.insert("vpc_request".into(), request);
            starter.plots.push(PlotEntry {
                check: Some(Starter::vpc_check(None, "fit", "simulation")),
                ..entry(
                    "vpc",
                    "vpc",
                    vec![PlotArgument::Input(InputArgument {
                        summary: Some(true),
                        ..Default::default()
                    })],
                )
            });
            true
        }
        (None, None) => {
            starter.omitted.push(figures::OmittedPlot {
                name: "vpc".into(),
                builder: "vpc".into(),
                reason: "no simulation and VPC request were given (--simulation, --vpc-request)"
                    .into(),
            });
            false
        }
        _ => bail!("a VPC needs both --simulation and --vpc-request"),
    };
    starter.finish(
        name,
        format!(
            "Diagnostic figures of {fit}{}",
            if with_vpc { " and its VPC" } else { "" }
        ),
    )
}

/// The observed covariates' correlations, read from the events of `source`'s run.
fn observed_correlation(starter: &mut Starter<'_>, source: &str) {
    starter.plot(
        "covariate-correlation",
        "covariate-correlation",
        vec![
            input(source, Some(SourcePart::Events)),
            text("--view"),
            text("covariates"),
        ],
    );
}

fn covariate_frem_starter(store: &Store, name: &str, inputs: StarterInputs) -> Result<Plotset> {
    let frem = inputs.frem_report.as_deref().unwrap_or_default();
    let mut starter = Starter::new(store);
    starter.source("frem", frem)?;
    let Some(report) = starter.artifact("frem", &[crate::frem_cli::FREM_REPORT_KIND]) else {
        bail!("{frem} holds no FREM report: record the bundle `mantra frem report --bundle` wrote");
    };
    let effects = |view: &str| vec![input("frem", None), text("--view"), text(view)];
    starter.plot("effects-forest", "covariate-effects", effects("forest"));
    let draws = (!starter.has("frem", crate::frem_cli::FREM_CONTRAST_DRAWS_KIND)).then(|| {
        "insufficient inputs: the FREM report retained no contrast draws (set `retain_draws: true` in its request, with an uncertainty report that has draws)".to_string()
    });
    starter.plot_unless(
        draws.clone(),
        "effects-ridgeline",
        "covariate-effects",
        effects("ridgeline"),
    );
    starter.plot_unless(
        draws,
        "effects-combined",
        "covariate-effects",
        effects("combined"),
    );
    // A profile per continuous covariate the report took at three values or more.
    let covariates: Vec<String> = report["covariates"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|c| c["covariate"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    for covariate in &covariates {
        let values = report["subsets"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|s| s["kind"] == "marginal" && s["subset"][0] == covariate.as_str())
            .filter_map(|s| s["effects"][0]["contrasts"].as_array())
            .map(|contrasts| {
                contrasts
                    .iter()
                    .filter(|c| c["covariate"] == covariate.as_str())
                    .count()
            })
            .max()
            .unwrap_or(0);
        starter.plot_unless(
            (values < 3).then(|| {
                format!(
                    "insufficient inputs: the report takes {covariate} at {values} values, and a profile needs three (the request's `contrasts`)"
                )
            }),
            &format!("effect-profile-{covariate}"),
            "covariate-effects",
            vec![
                input("frem", None),
                text("--view"),
                text("profile"),
                text("--covariate"),
                text(covariate),
            ],
        );
    }
    starter.plot("variability", "frem-variability", vec![input("frem", None)]);
    starter.plot_unless(
        report.get("joint").is_none().then(|| {
            "insufficient inputs: the FREM report holds no joint covariance (set `joint_covariance: true` in its request)".to_string()
        }),
        "joint-correlation",
        "covariate-correlation",
        vec![input("frem", None), text("--view"), text("joint")],
    );
    observed_correlation(&mut starter, "frem");
    let vpc = match (&inputs.fit, &inputs.simulation, inputs.vpc_request) {
        (Some(fit), Some(simulation), Some(request)) => {
            let command = starter.source("fit", fit)?.command.clone();
            if command != "fit" {
                bail!("{fit} is a `{command}` run, not a fit");
            }
            starter.simulation("simulation", simulation)?;
            // `mantra vpc` reads a simulation of a response model; a FREM model is not one.
            let frem_model = starter.runs.get("fit").is_some_and(|run| {
                store
                    .read_object(&run.model.digest)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                    .is_some_and(|model| {
                        model["scientific_model"]
                            .get("frem")
                            .is_some_and(|frem| !frem.is_null())
                    })
            });
            let reason = if frem_model {
                Some(format!(
                    "insufficient inputs: {fit} is a fit of a FREM model, which `mantra simulate --fit` and `mantra vpc` do not read; give the fit of a response model (--fit)"
                ))
            } else {
                stratified_by(&request).is_none().then(|| {
                    "insufficient inputs: the VPC request declares no `stratify`, and this panel is the check across covariate groups".to_string()
                })
            };
            starter.documents.insert("vpc_request".into(), request);
            match reason {
                None => {
                    starter.plots.push(PlotEntry {
                        check: Some(Starter::vpc_check(None, "fit", "simulation")),
                        size: starter_size("vpc-stratified"),
                        ..entry(
                            "vpc-stratified",
                            "vpc",
                            vec![PlotArgument::Input(InputArgument {
                                summary: Some(true),
                                ..Default::default()
                            })],
                        )
                    });
                    None
                }
                some => some,
            }
        }
        (None, None, None) => Some(
            "insufficient inputs: no fit, simulation and VPC request were given (--fit, --simulation, --vpc-request)".to_string(),
        ),
        _ => bail!("a stratified VPC needs --fit, --simulation and --vpc-request together"),
    };
    if let Some(reason) = vpc {
        starter.omitted.push(figures::OmittedPlot {
            name: "vpc-stratified".into(),
            builder: "vpc".into(),
            reason,
        });
    }
    starter.finish(
        name,
        format!("Covariate figures of the FREM analysis {frem}"),
    )
}

fn covariate_search_starter(store: &Store, name: &str, inputs: StarterInputs) -> Result<Plotset> {
    let search = inputs.search.as_deref().unwrap_or_default();
    let mut starter = Starter::new(store);
    starter.source("search", search)?;
    const PATHS: &[&str] = &[
        "covariate_search_report",
        "postre_stepwise_report",
        "covariate_screening_report",
    ];
    const CURVES: &[&str] = &["postre_lasso_report", "postre_projpred_report"];
    let tests = PATHS.iter().any(|k| starter.has("search", k));
    if !tests && !CURVES.iter().any(|k| starter.has("search", k)) {
        bail!(
            "{search} holds no covariate search report: record the bundle `mantra search-covariates`, `mantra screen-covariates` or `mantra postre stepwise|search|lasso|projpred` wrote with --bundle"
        );
    }
    let view = |view: &str| vec![input("search", None), text("--view"), text(view)];
    starter.plot("search-path", "covariate-search", view("path"));
    starter.plot_unless(
        (!tests).then(|| {
            "insufficient inputs: a penalty or projection path has no candidate tests".to_string()
        }),
        "search-candidates",
        "covariate-search",
        view("candidates"),
    );
    match &inputs.full_model {
        Some(full) => {
            starter.source("full_model", full)?;
            let reason = (!starter.has("full_model", "postre_full_model_report")).then(|| {
                format!("insufficient inputs: {full} holds no PostRe full-model report")
            });
            starter.plot_unless(
                reason,
                "effects-forest",
                "covariate-effects",
                vec![input("full_model", None), text("--view"), text("forest")],
            );
        }
        None => starter.omitted.push(figures::OmittedPlot {
            name: "effects-forest".into(),
            builder: "covariate-effects".into(),
            reason: "insufficient inputs: no full-model run was given (--full-model): a search report holds the selected structure, not its effects' intervals".into(),
        }),
    }
    starter.omitted.push(figures::OmittedPlot {
        name: "effects-ridgeline".into(),
        builder: "covariate-effects".into(),
        reason: "insufficient inputs: a search and a full model report intervals, not draws; no distribution is implied from an interval".into(),
    });
    observed_correlation(&mut starter, "search");
    // The base and the selected model: their estimates, and one check of both.
    let mut fits = Vec::new();
    for (source, reference, flag) in [
        ("base", &inputs.fit, "--fit"),
        ("refit", &inputs.refit, "--refit"),
    ] {
        if let Some(reference) = reference {
            let command = starter.source(source, reference)?.command.clone();
            if command != "fit" {
                bail!("{flag} {reference} is a `{command}` run, not a fit");
            }
            fits.push(source);
        }
    }
    let both = fits.len() == 2;
    let estimates = if !both {
        Some("insufficient inputs: the base and the selected model's fits were not both given (--fit, --refit)".to_string())
    } else {
        fits.iter()
            .find(|s| !starter.has(s, "parameter_uncertainty_report"))
            .map(|s| {
                format!(
                    "insufficient inputs: the {s} fit's run holds no parameter uncertainty report"
                )
            })
    };
    starter.plot_unless(
        estimates,
        "estimates",
        "forest",
        vec![input("base", None), input("refit", None)],
    );
    let missing: Vec<&str> = [
        (inputs.fit.is_none(), "--fit"),
        (inputs.refit.is_none(), "--refit"),
        (inputs.simulation.is_none(), "--simulation"),
        (inputs.refit_simulation.is_none(), "--refit-simulation"),
        (inputs.vpc_request.is_none(), "--vpc-request"),
    ]
    .iter()
    .filter(|(absent, _)| *absent)
    .map(|(_, flag)| *flag)
    .collect();
    let vpc = if let (true, Some(simulation), Some(refit_simulation), Some(request)) = (
        both,
        &inputs.simulation,
        &inputs.refit_simulation,
        inputs.vpc_request,
    ) {
        starter.simulation("base_simulation", simulation)?;
        starter.simulation("refit_simulation", refit_simulation)?;
        let stratified = stratified_by(&request).is_some();
        starter.documents.insert("vpc_request".into(), request);
        let summary_of = |name: &str| {
            PlotArgument::Input(InputArgument {
                summary_of: Some(name.into()),
                ..Default::default()
            })
        };
        starter.plots.push(PlotEntry {
            checks: vec![
                Starter::vpc_check(Some("base"), "base", "base_simulation"),
                Starter::vpc_check(Some("refit"), "refit", "refit_simulation"),
            ],
            size: starter_size("vpc-matched"),
            ..entry(
                "vpc-matched",
                "vpc",
                vec![
                    summary_of("base"),
                    text("--against"),
                    summary_of("refit"),
                    text("--labels"),
                    text("base,refit"),
                ],
            )
        });
        (!stratified)
            .then(|| {
                "the VPC request declares no `stratify`: the matched check is drawn unstratified"
                    .to_string()
            })
            .map(|reason| ("vpc-stratified", reason))
    } else {
        Some((
            "vpc-matched",
            format!(
                "insufficient inputs: a matched check needs both fits, both simulations and one request; not given: {}",
                missing.join(", ")
            ),
        ))
    };
    if let Some((name, reason)) = vpc {
        starter.omitted.push(figures::OmittedPlot {
            name: name.into(),
            builder: "vpc".into(),
            reason,
        });
    }
    starter.finish(name, format!("Covariate figures of the search {search}"))
}
