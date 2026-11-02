//! `mantra plot` (issue #87, `docs/plotting.md`): build a `mantra.plot-spec/v1alpha2` figure from
//! a run artifact, check or migrate one, and draw one as SVG or PNG. A builder reads a verified
//! run bundle (or the standalone report a command wrote with `--output`) and writes a figure;
//! `render` reads a figure and a theme and writes the image and a rendering record.

use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Subcommand, ValueEnum};
use mantra_api::data::CanonicalEventDocument;
use mantra_api::engine::diagnostics::PopulationDiagnostics;
use mantra_api::engine::SimulationReport;
use mantra_api::interop::bundle::{self, RunBundleManifest};
use mantra_api::plot::diagnostics::{ResidualAxis, ResidualKind};
use mantra_api::plot::theme::{resolve, Theme};
use mantra_api::plot::{self, BuilderId, Figure, RenderFormat, RenderRecord, SourceRef};
use mantra_api::plot_render::{self, RenderSettings};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Against {
    Time,
    Prediction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Svg,
    Png,
}

#[derive(Debug, Subcommand)]
pub enum PlotCommand {
    /// Every record of an event document (or of a run bundle's events) as a marker on the time
    /// axis, one lane per record state.
    Timeline {
        /// An event document or a run bundle directory.
        events: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Observation-class records against time by record state; with `--diagnostics`, the
    /// selected subject's individual and population predictions drawn over them.
    Observations {
        /// An event document or a run bundle directory.
        events: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        /// A diagnostics report, or a run bundle holding one.
        #[arg(long)]
        diagnostics: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A residual against time or the population prediction, by record state, with a zero line;
    /// records without the residual are counted.
    Residuals {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        /// cwres, npde, iwres, wres, res, ires, devres or geodesic.
        #[arg(long, default_value = "cwres")]
        kind: String,
        #[arg(long, value_enum, default_value_t = Against::Time)]
        against: Against,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// SD shrinkage per random effect.
    Shrinkage {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Simulated observations against time by record state, failures counted.
    Simulation {
        /// A simulation report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        replicate: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A fit's objective and gradient norm per outer iteration, rejected steps marked.
    Trace {
        /// A fit result (`estimates.json`), or a fit's run bundle.
        source: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Draw a figure as SVG or PNG under a theme, and print the rendering record.
    Render {
        /// A `mantra.plot-spec` figure (v1alpha2, or v1alpha1 migrated on reading).
        spec: PathBuf,
        #[arg(long, value_enum)]
        format: Format,
        #[arg(long)]
        output: PathBuf,
        /// CSS pixels (96 per inch).
        #[arg(long, default_value_t = 720.0)]
        width: f64,
        #[arg(long, default_value_t = 480.0)]
        height: f64,
        /// Pixels per inch of a PNG.
        #[arg(long, default_value_t = 192.0)]
        dpi: f64,
        /// A built-in theme (light, dark, print) or a theme file.
        #[arg(long, default_value = "light")]
        theme: String,
        /// JSON merge patches applied to the theme in order (RFC 7396).
        #[arg(long)]
        theme_patch: Vec<PathBuf>,
        /// The lifecycle status the footer prints (draft, reviewed, final).
        #[arg(long)]
        status: Option<String>,
        /// A watermark's text.
        #[arg(long)]
        watermark: Option<String>,
    },
    /// Check a figure against the specification and print what was found.
    Validate { spec: PathBuf },
    /// Read a figure of any known version and write it as v1alpha2.
    Migrate {
        spec: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Print a built-in theme (light, dark, print), to start a theme of one's own from.
    Theme {
        name: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl PlotCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Timeline { .. } => "plot-timeline",
            Self::Observations { .. } => "plot-observations",
            Self::Residuals { .. } => "plot-residuals",
            Self::Shrinkage { .. } => "plot-shrinkage",
            Self::Simulation { .. } => "plot-simulation",
            Self::Trace { .. } => "plot-trace",
            Self::Render { .. } => "plot-render",
            Self::Validate { .. } => "plot-validate",
            Self::Migrate { .. } => "plot-migrate",
            Self::Theme { .. } => "plot-theme",
        }
    }
}

/// An artifact read for a figure: its bytes, where they came from, and the verified bundle
/// manifest when it came from one.
struct Source {
    bytes: Vec<u8>,
    reference: SourceRef,
    manifest: Option<RunBundleManifest>,
}

fn verified_manifest(dir: &Path) -> Result<RunBundleManifest> {
    let report = bundle::verify_run_bundle(dir).map_err(anyhow::Error::msg)?;
    if !report.valid {
        bail!(
            "{} is not a valid run bundle: {}",
            dir.display(),
            report.errors.join("; ")
        );
    }
    let bytes = fs::read(dir.join("manifest.json")).context("read the bundle's manifest")?;
    serde_json::from_slice(&bytes).context("parse the bundle's manifest")
}

/// Reads `path`: a file as it is, or from a verified bundle the artifact of the first of
/// `kinds` it holds (`events` names the bundle's events file).
fn read_source(path: &Path, kinds: &[&str], what: &str) -> Result<Source> {
    if path.is_dir() {
        let manifest = verified_manifest(path)?;
        let file = kinds
            .iter()
            .find_map(|kind| {
                if *kind == "events" {
                    return Some(manifest.events.path.clone());
                }
                manifest
                    .artifacts
                    .iter()
                    .find(|a| a.kind == *kind)
                    .map(|a| a.path.clone())
            })
            .ok_or_else(|| {
                anyhow!(
                    "the bundle {} holds no {what} (an artifact of kind {})",
                    path.display(),
                    kinds.join(" or ")
                )
            })?;
        let bytes = fs::read(path.join(&file)).with_context(|| format!("read {file}"))?;
        return Ok(Source {
            reference: SourceRef {
                kind: format!("run_bundle:{}", kinds[0]),
                id: Some(manifest.bundle_id.clone()),
                digest: Some(plot::bytes_digest(&bytes)),
            },
            bytes,
            manifest: Some(manifest),
        });
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(Source {
        reference: SourceRef {
            kind: kinds[0].to_string(),
            id: None,
            digest: Some(plot::bytes_digest(&bytes)),
        },
        bytes,
        manifest: None,
    })
}

/// Names on `figure` the source it was built from.
fn stamp_source(figure: &mut Figure, source: &Source) {
    if let Some(manifest) = &source.manifest {
        figure.provenance.bundle_id = Some(manifest.bundle_id.clone());
        figure.provenance.run_id = Some(manifest.bundle_id.clone());
        // The bundle's model is the one the command read; a report built at another point (a
        // fit's diagnostics, at the fitted model) has named its own, and keeps it.
        if figure.provenance.model_semantic_hash.is_none() {
            figure.provenance.model_id = Some(manifest.model.model_id.clone());
            figure.provenance.model_semantic_hash = Some(manifest.model.semantic_hash.clone());
        }
    }
    figure.provenance.sources.push(source.reference.clone());
}

fn events_of(source: &Source) -> Result<CanonicalEventDocument> {
    Ok(mantra_api::data::load_event_document(&source.bytes)
        .map_err(anyhow::Error::msg)?
        .document)
}

/// The layout-insensitive fingerprint of an event document's records.
fn events_fingerprint(document: &CanonicalEventDocument) -> Result<String> {
    mantra_api::data::semantic_fingerprint(document).map_err(anyhow::Error::msg)
}

fn diagnostics_of(path: &Path) -> Result<(PopulationDiagnostics, Source)> {
    let source = read_source(path, &["population_diagnostics"], "diagnostics report")?;
    let report: PopulationDiagnostics = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a diagnostics report", path.display()))?;
    Ok((report, source))
}

fn write_figure(ctx: &Ctx, figure: &Figure, output: Option<&Path>) -> Result<()> {
    let problems = figure.problems(plot_render::SUPPORTED_CAPABILITIES);
    if !problems.is_empty() {
        let text: Vec<String> = problems.iter().map(ToString::to_string).collect();
        bail!("the builder wrote an invalid figure: {}", text.join("; "));
    }
    ctx.write_json(figure, output)
}

fn read_spec(path: &Path) -> Result<Figure> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES)
        .map_err(|e| anyhow!("{}: {e}", path.display()))
}

fn read_theme(name: &str) -> Result<Theme> {
    if let Some(theme) = Theme::built_in(name) {
        return Ok(theme);
    }
    let path = Path::new(name);
    if !path.exists() {
        bail!(
            "`{name}` is neither a built-in theme ({}) nor a theme file",
            Theme::BUILT_IN.join(", ")
        );
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not a plot theme", path.display()))
}

pub(crate) fn run(ctx: &Ctx, action: PlotCommand) -> Result<Exit> {
    match action {
        PlotCommand::Timeline {
            events,
            subject,
            output,
        } => {
            let source = read_source(&events, &["events"], "event document")?;
            let document = events_of(&source)?;
            let mut figure = plot::timeline::event_timeline(&document, subject.as_deref());
            figure.provenance.events_fingerprint = Some(events_fingerprint(&document)?);
            stamp_source(&mut figure, &source);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Observations {
            events,
            subject,
            diagnostics,
            output,
        } => {
            let source = read_source(&events, &["events"], "event document")?;
            let document = events_of(&source)?;
            let mut figure = plot::timeline::observations_vs_time(&document, subject.as_deref());
            figure.provenance.events_fingerprint = Some(events_fingerprint(&document)?);
            stamp_source(&mut figure, &source);
            if let Some(path) = diagnostics {
                let (report, diagnostics_source) = diagnostics_of(&path)?;
                let title = match subject.as_deref() {
                    Some(id) => format!("Observations (subject {id})"),
                    None => "Observations".to_string(),
                };
                let mut fitted =
                    plot::diagnostics::observations_with_predictions(&report, subject.as_deref());
                fitted.title = title;
                figure = plot::fit::overlay_predictions(figure, &fitted);
                figure.provenance.model_id = Some(report.model_id.clone());
                figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
                stamp_source(&mut figure, &diagnostics_source);
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Residuals {
            source,
            kind,
            against,
            subject,
            output,
        } => {
            let kind = ResidualKind::parse(&kind).ok_or_else(|| {
                anyhow!(
                    "unknown residual `{kind}`: one of {}",
                    ResidualKind::ALL
                        .iter()
                        .map(|k| k.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            let (report, read) = diagnostics_of(&source)?;
            let against = match against {
                Against::Time => ResidualAxis::Time,
                Against::Prediction => ResidualAxis::Prediction,
            };
            let mut figure =
                plot::diagnostics::residuals(&report, kind, against, subject.as_deref());
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Shrinkage { source, output } => {
            let (report, read) = diagnostics_of(&source)?;
            let mut figure = plot::diagnostics::eta_shrinkage(&report);
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Simulation {
            source,
            subject,
            replicate,
            output,
        } => {
            let read = read_source(&source, &["simulation_report"], "simulation report")?;
            let report: SimulationReport = serde_json::from_slice(&read.bytes)
                .with_context(|| format!("{} is not a simulation report", source.display()))?;
            let mut figure =
                plot::simulation::simulated_observations(&report, subject.as_deref(), replicate);
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Trace { source, output } => {
            let read = read_source(&source, &["fit_estimates"], "fit result")?;
            let value: serde_json::Value = serde_json::from_slice(&read.bytes)
                .with_context(|| format!("{} is not JSON", source.display()))?;
            let iterations = plot::fit::trace_of_result(&value).ok_or_else(|| {
                anyhow!(
                    "{} holds no `iterations`: it is not a fit result with a trace",
                    source.display()
                )
            })?;
            let objective = value
                .get("marginal_approximation")
                .and_then(|m| m.get("kind").or(Some(m)))
                .and_then(|k| k.as_str())
                .map(str::to_string);
            let title = match &objective {
                Some(o) => format!("Fit trace · {o}"),
                None => "Fit trace".to_string(),
            };
            let mut figure = plot::fit::fit_trace(&title, &iterations);
            figure.provenance.objective = objective;
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Render {
            spec,
            format,
            output,
            width,
            height,
            dpi,
            theme,
            theme_patch,
            status,
            watermark,
        } => {
            let figure = read_spec(&spec)?;
            let base = read_theme(&theme)?;
            let patches = theme_patch
                .iter()
                .map(|p| {
                    let bytes = fs::read(p).with_context(|| format!("read {}", p.display()))?;
                    serde_json::from_slice(&bytes)
                        .with_context(|| format!("{} is not JSON", p.display()))
                })
                .collect::<Result<Vec<serde_json::Value>>>()?;
            let resolved = resolve(&base, &patches)
                .map_err(|problems| anyhow!("the theme is invalid: {}", problems.join("; ")))?;
            let settings = RenderSettings {
                width,
                height,
                dpi,
                status,
                watermark,
                ..RenderSettings::default()
            };
            let (bytes, rendered) = match format {
                Format::Svg => {
                    let rendered = plot_render::render_svg(&figure, &resolved, &settings)?;
                    (rendered.svg.clone().into_bytes(), rendered)
                }
                Format::Png => plot_render::render_png(&figure, &resolved, &settings)?,
            };
            mantra_api::jobs::write_file_atomically(&output, &bytes)
                .with_context(|| format!("write {}", output.display()))?;
            let record = RenderRecord {
                schema_version: plot::PLOT_RENDER_SCHEMA.into(),
                format: match format {
                    Format::Svg => RenderFormat::Svg,
                    Format::Png => RenderFormat::Png,
                },
                output: output.display().to_string(),
                width,
                height,
                dpi,
                byte_size: bytes.len() as u64,
                byte_digest: plot::bytes_digest(&bytes),
                figure_digest: rendered.figure_digest,
                theme_name: resolved.theme.name.clone(),
                theme_digest: resolved.digest.clone(),
                renderer: BuilderId {
                    name: "mantra-plot-render".into(),
                    version: plot_render::VERSION.into(),
                },
                font: plot_render::text::FAMILY.into(),
                rendered_notes: rendered.rendered_notes,
            };
            ctx.write_json(&record, None)?;
        }
        PlotCommand::Validate { spec } => {
            let bytes = fs::read(&spec).with_context(|| format!("read {}", spec.display()))?;
            let version = serde_json::from_slice::<serde_json::Value>(&bytes)
                .ok()
                .and_then(|v| {
                    v.get("schema_version")
                        .and_then(|s| s.as_str())
                        .map(str::to_string)
                });
            let report = match plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES) {
                Ok(figure) => serde_json::json!({
                    "valid": true,
                    "schema_version": version,
                    "migrated": version.as_deref() != Some(plot::PLOT_SPEC_SCHEMA),
                    "digest": figure.digest(),
                    "panels": figure.panels().len(),
                    "layers": figure.layers.len(),
                    "problems": [],
                }),
                Err(plot::ReadError::Invalid(problems)) => serde_json::json!({
                    "valid": false,
                    "schema_version": version,
                    "problems": problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
                }),
                Err(other) => serde_json::json!({
                    "valid": false,
                    "schema_version": version,
                    "problems": [other.to_string()],
                }),
            };
            let valid = report["valid"].as_bool().unwrap_or(false);
            ctx.write_json(&report, None)?;
            if !valid {
                return Ok(Exit::Failure);
            }
        }
        PlotCommand::Migrate { spec, output } => {
            let figure = read_spec(&spec)?;
            ctx.write_json(&figure, output.as_deref())?;
        }
        PlotCommand::Theme { name, output } => {
            let theme = Theme::built_in(&name).ok_or_else(|| {
                anyhow!(
                    "no built-in theme `{name}`: one of {}",
                    Theme::BUILT_IN.join(", ")
                )
            })?;
            ctx.write_json(&theme, output.as_deref())?;
        }
    }
    Ok(Exit::Success)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_theme_name_that_is_neither_built_in_nor_a_file_is_refused_by_name() {
        let error = read_theme("sepia").unwrap_err().to_string();
        assert!(error.contains("light, dark, print"), "{error}");
    }
}
