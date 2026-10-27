//! `mantra frem` (issue #212, `docs/frem.md`): the FREM workflow. `construct` turns a base
//! model and declared baseline covariates into a FREM package (fitted by `mantra fit` like any
//! other), `report` reads a fit of one and reports covariate subsets, `simulate` runs one of
//! the two named simulation experiments, and `predict` conditions each subject's predictions on
//! its records up to a cutoff, or on all of them.

use super::{read_json, Ctx, Exit};
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use mantra_api::engine;
use mantra_api::fit::FitResult;
use mantra_api::frem::{self, FremConstructionRequest, FremPredictionRequest, FremReportRequest};
use mantra_api::jobs::write_file_atomically;
use mantra_api::model;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Subcommand)]
pub enum FremCommand {
    /// Construct a FREM package from a base model and declared baseline covariates
    /// (`mantra.frem-construction-request/v1alpha1`): the base model's subject block becomes the
    /// joint block over its response effects and one Gaussian coordinate per covariate, and each
    /// covariate gets a `covariate_mean` parameter. Writes the package at `--package`, a held
    /// request at `--held-output` where the request holds anything, and the construction report
    /// at `--output` (stdout without): the record of what the data held (counts, missing states,
    /// patterns, pairwise co-observation, initial values, diagnostics) with the package's diff.
    /// Fit the package with `mantra fit`.
    Construct {
        /// The base model package (no `frem` section).
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// Where the FREM package is written.
        #[arg(long)]
        package: PathBuf,
        /// Where the held-parameter request is written, when the request holds anything.
        #[arg(long)]
        held_output: Option<PathBuf>,
        /// Where the construction report is written; stdout without one.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Replace an existing package or held request.
        #[arg(long)]
        overwrite: bool,
    },
    /// Report a fitted FREM model: for no covariate, each covariate alone, all of them and any
    /// requested subset, the conditional coefficients `B_S`, the remaining variability `V_S` and
    /// reference-to-value contrasts, back-transformed only through a recognized log or identity
    /// link (median and mean apart), with the delta-method standard error from the fit's
    /// uncertainty report and draw quantiles where it has draws.
    Report {
        /// The FREM package the fit was made on.
        model: PathBuf,
        events: PathBuf,
        /// The `mantra fit` result.
        #[arg(long)]
        fit_result: PathBuf,
        /// A `mantra uncertainty` report of the fit, in place of the fit's own.
        #[arg(long)]
        uncertainty: Option<PathBuf>,
        /// A `mantra.frem-report-request/v1alpha1` document: more subsets, contrast values.
        #[arg(long)]
        request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Simulate a FREM model under a named experiment: `joint` draws the response effects and
    /// covariates together (the covariates drawn are reported), `conditional` draws the response
    /// effects given each subject's recorded covariates. With `--fit-result` the fitted
    /// parameters are used.
    Simulate {
        model: PathBuf,
        events: PathBuf,
        #[arg(long, value_parser = ["joint", "conditional"])]
        experiment: String,
        #[arg(long)]
        fit_result: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        replicates: usize,
        #[arg(long)]
        seed: Option<u64>,
        /// Simulate the predictions without residual noise.
        #[arg(long)]
        no_residual_noise: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Predict each subject's trajectories and responses from its history
    /// (`mantra.frem-prediction-request/v1alpha1`): `prospective` reads only the records at or
    /// before the request's cutoff (every later measurement and response is kept, excluded and
    /// predicted, never read), `retrospective` reads every record. The method is
    /// `laplace_posterior`: each replicate draws the random effects from their Laplace posterior
    /// at the conditional mode and propagates them through the model, at the fitted point or, with
    /// an uncertainty report that has draws, at each draw in turn.
    Predict {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// The `mantra fit` result; the package's own values without one.
        #[arg(long)]
        fit_result: Option<PathBuf>,
        /// A `mantra uncertainty` report of the fit, in place of the fit's own; its draws carry
        /// the parameters' uncertainty into the prediction.
        #[arg(long)]
        uncertainty: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl FremCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Construct { .. } => "frem-construct",
            Self::Report { .. } => "frem-report",
            Self::Simulate { .. } => "frem-simulate",
            Self::Predict { .. } => "frem-predict",
        }
    }
}

fn write_new(path: &std::path::Path, bytes: &[u8], overwrite: bool) -> Result<()> {
    if path.exists() && !overwrite {
        bail!("{} exists; pass --overwrite to replace it", path.display());
    }
    write_file_atomically(path, bytes).with_context(|| format!("write {}", path.display()))
}

/// The package a fit result describes: the source package with the fitted scientific model.
fn fitted_package(source: &model::ModelPackage, fit: &FitResult) -> Result<Vec<u8>> {
    let mut package = source.clone();
    package.scientific_model = fit.model.clone();
    Ok(serde_json::to_vec_pretty(&package)?)
}

pub(crate) fn run(ctx: &Ctx<'_>, action: FremCommand) -> Result<Exit> {
    match action {
        FremCommand::Construct {
            model: source,
            events,
            request,
            package,
            held_output,
            output,
            overwrite,
        } => {
            let (_, population) = ctx.load(&source, &events)?;
            let request: FremConstructionRequest = read_json(&request)?;
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let built = {
                let _phase = ctx.progress.phase("construct");
                frem::construct(&bytes, &population, &request).map_err(anyhow::Error::msg)?
            };
            write_new(&package, &built.package, overwrite)?;
            ctx.progress.artifact(&package);
            match (&built.held_request, &held_output) {
                (Some(held), Some(path)) => {
                    write_new(path, &serde_json::to_vec_pretty(held)?, overwrite)?;
                    ctx.progress.artifact(path);
                }
                (Some(_), None) => bail!(
                    "the request holds parameters; name the held request's path with \
                     --held-output (fit the package with --held-request PATH)"
                ),
                _ => {}
            }
            let report = frem::FremConstructionReport {
                schema_version: frem::FREM_CONSTRUCTION_REPORT_SCHEMA.into(),
                package: package.display().to_string(),
                held_request: held_output
                    .filter(|_| built.held_request.is_some())
                    .map(|path| path.display().to_string()),
                diff: built.diff,
                record: built.record,
            };
            ctx.write_json(&report, output.as_deref())?;
        }
        FremCommand::Report {
            model: source,
            events,
            fit_result,
            uncertainty,
            request,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let fit: FitResult = crate::read_fit_result(&fit_result)?;
            let uncertainty = match uncertainty {
                Some(path) => Some(read_json(&path)?),
                None => fit.uncertainty.clone(),
            };
            let request: FremReportRequest = match request {
                Some(path) => read_json(&path)?,
                None => FremReportRequest::default(),
            };
            let report = {
                let _phase = ctx.progress.phase("report");
                frem::report(
                    &fitted_package(&package, &fit)?,
                    &population,
                    uncertainty.as_ref(),
                    &request,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
        }
        FremCommand::Simulate {
            model: source,
            events,
            experiment,
            fit_result,
            replicates,
            seed,
            no_residual_noise,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let package = match fit_result {
                Some(path) => {
                    let fit: FitResult = read_json(&path)?;
                    model::load_model_package(&fitted_package(&package, &fit)?)
                        .map_err(anyhow::Error::msg)?
                        .package
                }
                None => package,
            };
            let plan = ctx.compile_checked(&package, &population)?;
            let experiment = match experiment.as_str() {
                "joint" => engine::frem::FremSimulationExperiment::Joint,
                _ => engine::frem::FremSimulationExperiment::ConditionalOnRecordedCovariates,
            };
            let config = engine::SimulationConfig {
                seed: seed.unwrap_or(20260901),
                replicates,
                with_residual_noise: !no_residual_noise,
                ..engine::SimulationConfig::default()
            };
            let hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let report = {
                let _phase = ctx.progress.phase("simulate");
                engine::frem::simulate_frem(
                    &plan,
                    &population,
                    &config,
                    &model::RuntimePolicy::default(),
                    &hash,
                    experiment,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
        }
        FremCommand::Predict {
            model: source,
            events,
            request,
            fit_result,
            uncertainty,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let request: FremPredictionRequest = read_json(&request)?;
            let (package, fit_uncertainty) = match fit_result {
                Some(path) => {
                    let fit: FitResult = read_json(&path)?;
                    let package = model::load_model_package(&fitted_package(&package, &fit)?)
                        .map_err(anyhow::Error::msg)?
                        .package;
                    (package, fit.uncertainty)
                }
                None => (package, None),
            };
            let uncertainty = match uncertainty {
                Some(path) => Some(read_json(&path)?),
                None => fit_uncertainty,
            };
            let plan = ctx.compile_checked(&package, &population)?;
            let hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let report = {
                let _phase = ctx.progress.phase("predict");
                frem::predict(
                    &plan,
                    &hash,
                    &population,
                    uncertainty.as_ref(),
                    &request,
                    &model::RuntimePolicy::default(),
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
        }
    }
    Ok(Exit::Success)
}
