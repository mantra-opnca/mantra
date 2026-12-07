//! The covariate-analysis plot builders (issue #380, `docs/plotting.md`): `plot
//! covariate-effects`, `plot frem-variability`, `plot covariate-correlation` and `plot
//! covariate-search`. Each reads the typed report a covariate command wrote, as a file or from
//! the run bundle that command wrote with `--bundle`, and names what a source cannot supply.

use super::{events_fingerprint, events_of, read_source, stamp_source, write_figure, Source};
use crate::Ctx;
use anyhow::{anyhow, bail, Context, Result};
use clap::ValueEnum;
use mantra_api::frem::{FremContrastDraws, FremReport};
use mantra_api::plot::covariate_effects::{
    self as effects, EffectRow, EffectScale, EffectsRequest, FremEffectsRequest, FremInterval,
    Variability,
};
use mantra_api::plot::forest::ForestView;
use mantra_api::plot::Figure;
use mantra_api::postre;
use std::path::{Path, PathBuf};

/// The bundle artifact kinds a covariate figure reads its effects from, in the order tried.
const EFFECT_KINDS: &[&str] = &[
    crate::frem_cli::FREM_REPORT_KIND,
    "postre_full_model_report",
    "postre_selection_report",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EffectViewArg {
    /// Each contrast's estimate with its interval.
    Forest,
    /// Each contrast's distribution over the source's draws.
    Ridgeline,
    /// The forest and the ridgeline side by side, on the same rows and effect axis.
    Combined,
    /// One continuous covariate's effect over a grid of its values.
    Profile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EffectScaleArg {
    /// The ratio of the parameter to its value at the reference (null 1).
    Ratio,
    /// The shift on the parameter's chart (null 0).
    Shift,
}

impl From<EffectScaleArg> for EffectScale {
    fn from(scale: EffectScaleArg) -> Self {
        match scale {
            EffectScaleArg::Ratio => Self::Ratio,
            EffectScaleArg::Shift => Self::Shift,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FremIntervalArg {
    /// The report's draw quantiles where it has them, the delta method otherwise.
    Auto,
    /// The delta-method standard error as a Wald interval at `--level`.
    Delta,
    /// The report's draw quantiles, at its lowest and highest probability.
    Draws,
}

impl From<FremIntervalArg> for FremInterval {
    fn from(interval: FremIntervalArg) -> Self {
        match interval {
            FremIntervalArg::Auto => Self::Auto,
            FremIntervalArg::Delta => Self::Delta,
            FremIntervalArg::Draws => Self::Draws,
        }
    }
}

/// The arguments of `plot covariate-effects`.
#[derive(Debug, Clone, clap::Args)]
pub struct EffectsArgs {
    /// Reports with covariate effects, or run bundles holding one: a FREM report (`mantra frem
    /// report`), a PostRe full model (`mantra postre full-model`) or a PostRe selection
    /// (`mantra postre select`, its reference's coefficient draws).
    #[arg(required = true)]
    sources: Vec<PathBuf>,
    #[arg(long, value_enum, default_value_t = EffectViewArg::Forest)]
    view: EffectViewArg,
    /// The scale every row is drawn on; a row its source cannot give on it is named and left
    /// out, never converted.
    #[arg(long, value_enum, default_value_t = EffectScaleArg::Ratio)]
    scale: EffectScaleArg,
    /// Which of a FREM report's uncertainties its intervals are.
    #[arg(long, value_enum, default_value_t = FremIntervalArg::Auto)]
    interval: FremIntervalArg,
    /// The level of a delta-method or reference-draw interval.
    #[arg(long, default_value_t = 0.95)]
    level: f64,
    /// The FREM report's retained contrast draws (`mantra.frem-contrast-draws/v1alpha1`), where
    /// the report is a file; a bundle's own are read from it.
    #[arg(long)]
    draws: Option<PathBuf>,
    /// `--view profile`: the continuous covariate.
    #[arg(long)]
    covariate: Option<String>,
    /// `--view profile`: the events the observed range of the covariate is read from, where the
    /// source is a file; a bundle's own are read from it.
    #[arg(long)]
    events: Option<PathBuf>,
    /// Only these parameters (default: every parameter the sources report).
    #[arg(long = "parameter")]
    parameters: Vec<String>,
    #[arg(long)]
    pub(super) output: Option<PathBuf>,
}

/// The arguments of `plot frem-variability`.
#[derive(Debug, Clone, clap::Args)]
pub struct VariabilityArgs {
    /// A FREM report, or the run bundle `mantra frem report --bundle` wrote.
    source: PathBuf,
    #[arg(long, value_enum, default_value_t = VariabilityArg::FractionExplained)]
    show: VariabilityArg,
    #[arg(long, value_enum, default_value_t = FremIntervalArg::Auto)]
    interval: FremIntervalArg,
    #[arg(long, default_value_t = 0.95)]
    level: f64,
    #[arg(long)]
    pub(super) output: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VariabilityArg {
    /// The share of each random effect's variance a covariate subset explains.
    FractionExplained,
    /// The variance of each random effect remaining given a covariate subset.
    RemainingVariance,
}

fn schema_of(bytes: &[u8]) -> String {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|v| {
            v.get("schema_version")
                .and_then(|s| s.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default()
}

fn level_checked(level: f64) -> Result<f64> {
    if !(level > 0.0 && level < 1.0) {
        bail!("--level {level} is not in (0, 1)");
    }
    Ok(level)
}

/// A bundle's artifact of `kind`, as bytes, where it holds one.
fn bundle_artifact(path: &Path, source: &Source, kind: &str) -> Result<Option<Vec<u8>>> {
    let Some(manifest) = &source.manifest else {
        return Ok(None);
    };
    match manifest.artifacts.iter().find(|a| a.kind == kind) {
        Some(artifact) => Ok(Some(
            std::fs::read(path.join(&artifact.path))
                .with_context(|| format!("read {}", artifact.path))?,
        )),
        None => Ok(None),
    }
}

/// A FREM report read from `path`, with its retained draws where the bundle (or `draws`) has
/// them.
fn frem_of(
    path: &Path,
    source: &Source,
    draws: Option<&Path>,
) -> Result<(FremReport, Option<FremContrastDraws>)> {
    let report: FremReport = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a FREM report", path.display()))?;
    let text = match draws {
        Some(file) => {
            Some(std::fs::read(file).with_context(|| format!("read {}", file.display()))?)
        }
        None => bundle_artifact(path, source, crate::frem_cli::FREM_CONTRAST_DRAWS_KIND)?,
    };
    let draws = text
        .map(|bytes| {
            FremContrastDraws::from_ndjson(&String::from_utf8_lossy(&bytes))
                .map_err(anyhow::Error::msg)
        })
        .transpose()?;
    Ok((report, draws))
}

pub(super) fn effects_figure(args: &EffectsArgs) -> Result<Figure> {
    let level = level_checked(args.level)?;
    let scale: EffectScale = args.scale.into();
    let mut rows: Vec<EffectRow> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut read: Vec<Source> = Vec::new();
    let mut frem_seen = false;
    for path in &args.sources {
        let source = read_source(path, EFFECT_KINDS, "report with covariate effects")?;
        match schema_of(&source.bytes).as_str() {
            mantra_api::frem::FREM_REPORT_SCHEMA => {
                let (report, draws) = frem_of(path, &source, args.draws.as_deref())?;
                let (mine, more) = effects::frem_rows(
                    &report,
                    draws.as_ref(),
                    &FremEffectsRequest {
                        scale,
                        interval: args.interval.into(),
                        level,
                    },
                )
                .map_err(|e| anyhow!("{}: {e}", path.display()))?;
                rows.extend(mine);
                notes.extend(more);
                frem_seen = true;
            }
            "mantra.postre-full-model/v1alpha1" => {
                let report: postre::full_model::FullModelReport =
                    serde_json::from_slice(&source.bytes).with_context(|| {
                        format!("{} is not a PostRe full-model report", path.display())
                    })?;
                let (mine, more) = effects::full_model_rows(&report, scale);
                rows.extend(mine);
                notes.extend(more);
            }
            "mantra.postre-selection/v1alpha1" => {
                let report: postre::select::SelectionReport = serde_json::from_slice(&source.bytes)
                    .with_context(|| {
                        format!("{} is not a PostRe selection report", path.display())
                    })?;
                rows.extend(effects::reference_rows(&report.reference, level));
            }
            other => bail!(
                "{} is {}: covariate effects are read from a FREM report, a PostRe full model \
                 or a PostRe selection (a search path is drawn by `plot covariate-search`)",
                path.display(),
                if other.is_empty() {
                    "not a report"
                } else {
                    other
                }
            ),
        }
        read.push(source);
    }
    if args.draws.is_some() && !frem_seen {
        bail!("--draws names a FREM report's contrast draws, and no source is a FREM report");
    }
    if !args.parameters.is_empty() {
        let known: Vec<String> = rows.iter().map(|r| r.parameter.clone()).collect();
        for name in &args.parameters {
            if !known.contains(name) {
                let mut listed = known.clone();
                listed.sort();
                listed.dedup();
                bail!(
                    "no source reports an effect on `{name}` (reported: {})",
                    listed.join(", ")
                );
            }
        }
        rows.retain(|r| args.parameters.contains(&r.parameter));
    }
    let mut events_source = None;
    let mut figure = match args.view {
        EffectViewArg::Profile => {
            let covariate = args
                .covariate
                .as_deref()
                .ok_or_else(|| anyhow!("--view profile needs --covariate"))?;
            // The observed values: the events named, else the first bundle's own.
            let events = match &args.events {
                Some(path) => Some(read_source(path, &["events"], "event document")?),
                None => args
                    .sources
                    .iter()
                    .find(|p| p.is_dir())
                    .map(|p| read_source(p, &["events"], "event document"))
                    .transpose()?,
            };
            let mut support = Vec::new();
            if let Some(events) = events {
                let document = events_of(&events)?;
                let declared =
                    mantra_api::plot::random_effects::baseline_covariate(&document, covariate)
                        .map_err(anyhow::Error::msg)?;
                support = declared
                    .values
                    .values()
                    .filter_map(|v| match v {
                        mantra_api::plot::random_effects::CovariateValue::Number(v) => Some(*v),
                        mantra_api::plot::random_effects::CovariateValue::Level(_) => None,
                    })
                    .collect();
                events_source = Some((events_fingerprint(&document)?, events));
            }
            effects::profile_figure(
                &format!("Effect of {covariate}"),
                &rows,
                covariate,
                scale,
                &support,
                &notes,
            )
        }
        view => {
            if args.covariate.is_some() || args.events.is_some() {
                bail!("--covariate and --events belong to --view profile");
            }
            effects::effects_figure(
                "Covariate effects",
                &rows,
                &EffectsRequest {
                    scale,
                    view: match view {
                        EffectViewArg::Ridgeline => ForestView::Ridges,
                        EffectViewArg::Combined => ForestView::Combined,
                        _ => ForestView::Estimates,
                    },
                },
                &notes,
            )
        }
    }
    .map_err(anyhow::Error::msg)?;
    for source in &read {
        stamp_source(&mut figure, source);
    }
    if let Some((fingerprint, events)) = events_source {
        figure.provenance.events_fingerprint = Some(fingerprint);
        if !read.iter().any(|s| s.reference == events.reference) {
            stamp_source(&mut figure, &events);
        }
    }
    figure.provenance.sources.dedup();
    Ok(figure)
}

pub(super) fn variability_figure(args: &VariabilityArgs) -> Result<Figure> {
    let level = level_checked(args.level)?;
    let source = read_source(
        &args.source,
        &[crate::frem_cli::FREM_REPORT_KIND],
        "FREM report",
    )?;
    let report: FremReport = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a FREM report", args.source.display()))?;
    let (what, title) = match args.show {
        VariabilityArg::FractionExplained => (
            Variability::FractionExplained,
            "Variability explained by covariates",
        ),
        VariabilityArg::RemainingVariance => (
            Variability::RemainingVariance,
            "Variability remaining given covariates",
        ),
    };
    let mut figure = effects::frem_variability_figure(
        title,
        &report,
        what,
        &FremEffectsRequest {
            scale: EffectScale::Shift,
            interval: args.interval.into(),
            level,
        },
    )
    .map_err(anyhow::Error::msg)?;
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    stamp_source(&mut figure, &source);
    Ok(figure)
}

pub(super) fn run_effects(ctx: &Ctx, args: EffectsArgs) -> Result<()> {
    let figure = effects_figure(&args)?;
    write_figure(ctx, &figure, args.output.as_deref())
}

pub(super) fn run_variability(ctx: &Ctx, args: VariabilityArgs) -> Result<()> {
    let figure = variability_figure(&args)?;
    write_figure(ctx, &figure, args.output.as_deref())
}

/// The bundle artifact kinds a search figure reads, in the order tried.
const SEARCH_KINDS: &[&str] = &[
    "covariate_search_report",
    "postre_stepwise_report",
    "covariate_screening_report",
    "postre_lasso_report",
    "postre_projpred_report",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SearchViewArg {
    /// The steps in order along x, every candidate's statistic above its step; a LASSO's
    /// coefficients along its penalties; a projection path's held-out score along its sizes.
    Path,
    /// A row per candidate and a panel per step, each row's threshold marked on it.
    Candidates,
}

/// The arguments of `plot covariate-search`.
#[derive(Debug, Clone, clap::Args)]
pub struct SearchArgs {
    /// A structure search (`mantra search-covariates`, `mantra postre search|stepwise`), a score
    /// screen (`mantra screen-covariates`), a LASSO (`mantra postre lasso`) or a projection
    /// path (`mantra postre projpred`): the report, or the run bundle holding it.
    source: PathBuf,
    #[arg(long, value_enum, default_value_t = SearchViewArg::Path)]
    view: SearchViewArg,
    #[arg(long)]
    pub(super) output: Option<PathBuf>,
}

pub(super) fn search_figure(args: &SearchArgs) -> Result<Figure> {
    use mantra_api::plot::covariate_search as search;
    let source = read_source(&args.source, SEARCH_KINDS, "covariate search report")?;
    let path = args.source.display();
    let view = match args.view {
        SearchViewArg::Path => search::SearchView::Path,
        SearchViewArg::Candidates => search::SearchView::Candidates,
    };
    let no_candidates = |what: &str| -> Result<()> {
        if args.view == SearchViewArg::Candidates {
            bail!("insufficient inputs: {what} has no candidate tests; `--view path` draws it");
        }
        Ok(())
    };
    macro_rules! parse {
        ($ty:ty, $what:literal) => {
            serde_json::from_slice::<$ty>(&source.bytes)
                .with_context(|| format!("{path} is not {}", $what))?
        };
    }
    let mut model_hash = None;
    let mut figure = match schema_of(&source.bytes).as_str() {
        "mantra.covariate-search/v1alpha1" => {
            let report = parse!(
                mantra_api::screening::covariate_search::search::CovariateSearchReport,
                "a covariate search report"
            );
            let evidence = search::search_evidence(&report);
            search::search_figure("Covariate search", &evidence, view)
        }
        "mantra.postre-stepwise/v1alpha1" => {
            let report = parse!(postre::methods::StepwiseReport, "a PostRe stepwise report");
            let evidence = search::stepwise_evidence(&report);
            search::search_figure("Covariate search", &evidence, view)
        }
        "mantra.covariate-screening-report/v1alpha1" => {
            let report = parse!(
                mantra_api::screening::covariate_score::report::CovariateScreeningReport,
                "a covariate screening report"
            );
            model_hash = Some(report.source_model_hash.clone());
            let evidence = search::screening_evidence(&report);
            search::search_figure("Covariate score screen", &evidence, view)
        }
        "mantra.postre-lasso/v1alpha1" => {
            no_candidates("a penalty path")?;
            let report = parse!(postre::methods::LassoReport, "a PostRe LASSO report");
            search::lasso_figure("Penalty path", &report)
        }
        "mantra.postre-projpred/v1alpha1" => {
            no_candidates("a projection path")?;
            let report = parse!(postre::projpred::ProjpredReport, "a PostRe projpred report");
            search::projpred_figure("Projection path", &report)
        }
        other @ ("mantra.postre-refit/v1alpha1" | "mantra.postre-library-search/v1alpha1") => {
            bail!(
                "{path} is {other}: a refit or a library search is not a covariate search path                  (`plot covariate-search` reads a structure search, a score screen, a LASSO or                  a projection path)"
            )
        }
        other => bail!(
            "{path} is {}: `plot covariate-search` reads a structure search, a score screen, a              LASSO or a projection path",
            if other.is_empty() { "not a report" } else { other }
        ),
    }
    .map_err(anyhow::Error::msg)?;
    figure.provenance.model_semantic_hash = model_hash;
    stamp_source(&mut figure, &source);
    Ok(figure)
}

pub(super) fn run_search(ctx: &Ctx, args: SearchArgs) -> Result<()> {
    let figure = search_figure(&args)?;
    write_figure(ctx, &figure, args.output.as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CorrelationViewArg {
    /// The observed baseline covariates of an event document, pairwise complete.
    Covariates,
    /// A fitted FREM model's joint correlation of its response effects and covariate
    /// coordinates.
    Joint,
}

/// The arguments of `plot covariate-correlation`.
#[derive(Debug, Clone, clap::Args)]
pub struct CorrelationArgs {
    /// `--view covariates`: an event document, or a run bundle holding one. `--view joint`: a
    /// FREM report whose request set `joint_covariance`, or a `mantra postre frem` report (or
    /// the run bundle holding either).
    source: PathBuf,
    #[arg(long, value_enum)]
    view: CorrelationViewArg,
    /// `--view covariates`: only these covariates (default: every declared covariate with a
    /// baseline value).
    #[arg(long = "covariate")]
    covariates: Vec<String>,
    #[arg(long)]
    pub(super) output: Option<PathBuf>,
}

pub(super) fn correlation_figure(args: &CorrelationArgs) -> Result<Figure> {
    use mantra_api::plot::covariate_correlation as correlation;
    use mantra_api::plot::random_effects::baseline_covariate;
    match args.view {
        CorrelationViewArg::Covariates => {
            let source = read_source(&args.source, &["events"], "event document")?;
            let document = events_of(&source)?;
            let named: Vec<String> = if args.covariates.is_empty() {
                document.covariates.iter().map(|c| c.id.clone()).collect()
            } else {
                args.covariates.clone()
            };
            let mut read = Vec::new();
            let mut skipped = Vec::new();
            for id in &named {
                match baseline_covariate(&document, id) {
                    Ok(covariate) => read.push(covariate),
                    // A covariate asked for by name must be there; of all declared ones, a
                    // marker or a measured covariate is named and left out.
                    Err(error) if args.covariates.is_empty() => skipped.push(error),
                    Err(error) => bail!("{error}"),
                }
            }
            let mut figure = correlation::observed_figure("Observed covariates", &read)
                .map_err(anyhow::Error::msg)?;
            figure.notes.extend(skipped);
            figure.provenance.events_fingerprint = Some(events_fingerprint(&document)?);
            stamp_source(&mut figure, &source);
            Ok(figure)
        }
        CorrelationViewArg::Joint => {
            if !args.covariates.is_empty() {
                bail!("--covariate belongs to --view covariates");
            }
            let source = read_source(
                &args.source,
                &[crate::frem_cli::FREM_REPORT_KIND, "postre_frem_bank_report"],
                "FREM report",
            )?;
            let path = args.source.display();
            let mut figure =
                match schema_of(&source.bytes).as_str() {
                    mantra_api::frem::FREM_REPORT_SCHEMA => {
                        let report: FremReport = serde_json::from_slice(&source.bytes)
                            .with_context(|| format!("{path} is not a FREM report"))?;
                        let joint = report.joint.as_ref().ok_or_else(|| {
                            anyhow!(
                                "insufficient inputs: {path} holds no joint covariance; set \
                             `joint_covariance: true` in the FREM report request"
                            )
                        })?;
                        let mut figure = correlation::joint_figure(
                            "FREM joint correlation",
                            &joint.labels,
                            joint.response_effects,
                            &joint.covariance,
                            "FREM fit",
                        )
                        .map_err(anyhow::Error::msg)?;
                        figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
                        figure
                    }
                    "mantra.postre-frem-bank/v1alpha1" => {
                        let report: postre::frem_bank::FremBankReport =
                            serde_json::from_slice(&source.bytes)
                                .with_context(|| format!("{path} is not a PostRe FREM report"))?;
                        correlation::joint_figure(
                            "FREM joint correlation",
                            &report.joint_labels,
                            report
                                .joint_labels
                                .len()
                                .saturating_sub(report.covariates.len()),
                            &report.joint_covariance,
                            &format!("FREM on a draw bank ({})", report.objective),
                        )
                        .map_err(anyhow::Error::msg)?
                    }
                    other => bail!(
                    "{path} is {}: a joint correlation is read from a FREM report or a `mantra \
                     postre frem` report",
                    if other.is_empty() { "not a report" } else { other }
                ),
                };
            stamp_source(&mut figure, &source);
            Ok(figure)
        }
    }
}

pub(super) fn run_correlation(ctx: &Ctx, args: CorrelationArgs) -> Result<()> {
    let figure = correlation_figure(&args)?;
    write_figure(ctx, &figure, args.output.as_deref())
}
