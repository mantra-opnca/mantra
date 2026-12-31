//! `mantra qsp` (issue #329, `docs/qsp.md`): deterministic mechanistic calibration across a
//! protocol's experiments. `compile` writes the event document and compilation report the other
//! leaves read through.

use super::{read_json, Ctx, RuntimePolicyArgs};
use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use mantra_api::engine;
use mantra_api::model;
use mantra_api::qsp::{self, QspCalibrationRequest, QspMeasurements, QspProtocol};
use std::fs;
use std::path::{Path, PathBuf};

/// The files every leaf reads.
#[derive(Debug, Args)]
pub struct Inputs {
    /// The model package: `mantra.model-package/v1alpha5` with no random effect.
    model: PathBuf,
    /// The `mantra.qsp-protocol/v1alpha1`: conditions, experiments, interventions.
    protocol: PathBuf,
    /// The `mantra.qsp-measurements/v1alpha1` taken under the protocol.
    #[arg(long)]
    measurements: Option<PathBuf>,
    /// The `mantra.qsp-calibration-request/v1alpha1`.
    #[arg(long)]
    request: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum QspCommand {
    /// Compile the model, protocol, measurements and request into one event document, one
    /// subject per experiment and replicate (`events.json`), and the compilation report
    /// (`compilation.json`, `mantra.qsp-compilation/v1alpha1`): every subject, every record's
    /// origin, the conditions and the digests. Every refusal is by name.
    Compile {
        #[command(flatten)]
        inputs: Inputs,
        /// The directory to write `events.json` and `compilation.json` to.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Each experiment's requested endpoints at its declared output times under the package's
    /// values (`mantra.qsp-trajectories/v1alpha1`), residual-free: nothing is drawn. Both splits
    /// are simulated and labelled; an experiment that fails keeps its place with its failure.
    /// With `--fit` (and the `--measurements` and `--request` it was fitted from) the values are
    /// the fit's estimates, and every measured record is written with its prediction and
    /// residual, a validation experiment's labelled a held-out protocol prediction; `--band-level`
    /// adds each record's interval under the declared measurement law.
    Simulate {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// Add this many evenly spaced times, from each experiment's state start to its last
        /// declared output time, to every requested output.
        #[arg(long)]
        grid: Option<usize>,
        /// Add every dynamic state's amount at each experiment's output times.
        #[arg(long)]
        states: bool,
        /// Add every declared reaction's flux at each experiment's output times; refused for a
        /// model that declares no reactions (fluxes are never inferred from the derivatives).
        #[arg(long)]
        fluxes: bool,
        /// A `mantra.qsp-fit-result/v1alpha1` of this model, protocol, measurements and request.
        #[arg(long, requires_all = ["measurements", "request"])]
        fit: Option<PathBuf>,
        /// The `mantra.qsp-measurements/v1alpha1` the fit read.
        #[arg(long, requires = "fit")]
        measurements: Option<PathBuf>,
        /// The `mantra.qsp-calibration-request/v1alpha1` the fit ran under.
        #[arg(long, requires = "fit")]
        request: Option<PathBuf>,
        /// The central probability of each record's prediction band. Under
        /// `DeterministicMechanisticLikelihood` it is read from keyed draws of the endpoint's
        /// residual law; under `WeightedResidualCost` only with `known_inverse_variance` weights,
        /// in closed form, and refused otherwise.
        #[arg(long, requires = "fit")]
        band_level: Option<f64>,
        /// Draws per record for a band under the likelihood objective.
        #[arg(long, default_value_t = 2000, requires = "band_level")]
        band_draws: usize,
        /// The seed of those draws.
        #[arg(long, default_value_t = 329, requires = "band_level")]
        seed: u64,
        /// A `mantra.qsp-vpop/v1alpha1` (`qsp vpop`): simulate its weighted virtual patients
        /// under this protocol instead (`mantra.qsp-vpop-simulation/v1alpha1`), each kept by its
        /// candidate index, with weighted summaries of the prevalence-weighted virtual population
        /// at every declared output: never a posterior predictive or parameter uncertainty. A VP
        /// that fails keeps its weight, named in every summary.
        #[arg(long, requires = "ledger", conflicts_with_all = ["fit", "grid", "states", "fluxes"])]
        vpop: Option<PathBuf>,
        /// The cohort ledger (`qsp cohort --ledger`) the VPop was weighted over, checked by its
        /// digest.
        #[arg(long, requires = "vpop")]
        ledger: Option<PathBuf>,
        /// The probabilities of the weighted quantiles (the inverse of the weighted empirical
        /// distribution function), comma separated.
        #[arg(long, value_delimiter = ',', requires = "vpop")]
        quantiles: Vec<f64>,
        /// A paired contrast `EXPERIMENT:REFERENCE`, summarised over the same VPs; repeatable.
        #[arg(long, requires = "vpop")]
        contrast: Vec<String>,
        /// A `mantra.derived-metric-request` read on every VP's scenario under each experiment,
        /// summarised by weight over the VPs whose metric is `ok`, the rest named by reason.
        #[arg(long, requires = "vpop")]
        metrics: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Draw candidate virtual patients from the request's declared measure over mechanistic axes,
    /// simulate each under the protocol and hold it to the declared plausibility rules
    /// (`mantra.qsp-cohort-request/v1alpha1`). Every candidate is a ledger row
    /// (`mantra.qsp-cohort-ledger/v1alpha1` NDJSON, `--ledger`) with its point, outputs, rule
    /// margins and status (`accepted`, `impossible_bounds`, `solver_failed`, `output_failed`,
    /// `equilibrium_failed`, `implausible`); the report (`mantra.qsp-cohort-report/v1alpha1`)
    /// counts them and names the ledger by its SHA-256. Candidate `k` is drawn on its own keyed
    /// stream, so the ledger does not depend on the threads.
    Cohort {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-cohort-request/v1alpha1`.
        request: PathBuf,
        /// Where to write the ledger.
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A cohort whose candidates are screened by Gaussian-process surrogates of the rules'
    /// margins before any is simulated (`mantra.qsp-surrogate-cohort-request/v1alpha1`;
    /// research, `docs/qsp-sbi.md`). The candidates are the embedded cohort request's own, on the
    /// same keyed streams as `qsp cohort`; the pilot trains the surrogates, the hold-out is
    /// simulated and screened to measure their errors, and a later candidate the screen refuses
    /// is `surrogate_screened`, never simulated and never accepted. The ledger is `qsp cohort`'s
    /// format; the report (`mantra.qsp-surrogate-cohort-report/v1alpha1`) adds the surrogates and
    /// the hold-out's false reject and false accept rates.
    SurrogateCohort {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-surrogate-cohort-request/v1alpha1`.
        request: PathBuf,
        /// Where to write the ledger.
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// One patient's measurements calibrated by approximate Bayesian computation with sequential
    /// Monte Carlo, Beaumont et al.'s population Monte Carlo sampler
    /// (`mantra.qsp-abc-request/v1alpha1`; research, `docs/qsp-sbi.md`). The particles are a
    /// sample of `ApproximateBayesianComputationPosterior`, the posterior given that the simulated
    /// records lie within the final tolerance of the observed ones under the declared distance,
    /// never the posterior given the data and never prevalence weights
    /// (`mantra.qsp-abc-report/v1alpha1`). Every particle is drawn on its own keyed streams, so
    /// the report does not depend on the threads.
    Abc {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1`: one patient, one replicate per experiment.
        measurements: PathBuf,
        /// The `mantra.qsp-abc-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The posterior of a calibration's parameters under `DeterministicMechanisticLikelihood` and a
    /// declared prior (`mantra.qsp-posterior-request/v1alpha1`, `docs/qsp.md`), sampled by `nuts`
    /// as `DeterministicMechanisticPosterior` (`mantra.qsp-posterior-result/v1alpha1`). The model
    /// has no random effect, so this is never a population's posterior, and a sample is never
    /// converged: it is qualified or not, with its reasons. A transition that met an experiment
    /// with no value is counted. The draws do not depend on the threads.
    Posterior {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1`.
        measurements: PathBuf,
        /// The `mantra.qsp-posterior-request/v1alpha1`.
        request: PathBuf,
        /// Where the draws are written as NDJSON, under the digest the result records. Beside
        /// `--output`, `mantra plot posterior-trace` finds them; without this they stay in the
        /// result.
        #[arg(long)]
        draws: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A calibration whose experiments' or endpoints' residual costs are held apart instead of
    /// summed (`mantra.qsp-pareto-request/v1alpha1`, `docs/qsp.md`): a nondominated archive of
    /// `WeightedResidualCost` objectives over a declared box
    /// (`mantra.qsp-pareto-result/v1alpha1`), with every subproblem and how it ended. The archive
    /// approximates the front; it is not a posterior and not a confidence region. The summed
    /// cost's own optimum is reported beside it under the same dominance rule.
    Pareto {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1`.
        measurements: PathBuf,
        /// The `mantra.qsp-pareto-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Global sensitivity of one protocol output over the model's chart coordinates
    /// (`mantra.qsp-sensitivity-result/v1alpha1`): a `mantra.surface-exploration-request/v1alpha2`
    /// with a `morris` or `saltelli_sobol` design over a box of chart coordinates and one
    /// `supplied_quantity` evaluand named by the target (`protocol_output:EXPERIMENT/ENDPOINT@TIME`
    /// or `derived_metric:EXPERIMENT/METRIC`, `@time` for a metric's time). The measure is
    /// independent and uniform on the box: a VPop's weights or a correlated measure are never
    /// assumed. Each point, failed ones with their reasons, in `--points`.
    Sensitivity {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.surface-exploration-request/v1alpha2`.
        exploration: PathBuf,
        /// The experiment the target is read under.
        #[arg(long)]
        experiment: String,
        /// The endpoint the target reads, at `--time`, one of the experiment's output times.
        #[arg(long, requires = "time", conflicts_with = "metric")]
        endpoint: Option<String>,
        #[arg(long, requires = "endpoint")]
        time: Option<f64>,
        /// A derived metric of the experiment's scenario, by its id in `--metrics`.
        #[arg(long, requires = "metrics")]
        metric: Option<String>,
        /// The `mantra.derived-metric-request` holding `--metric`.
        #[arg(long, requires = "metric")]
        metrics: Option<PathBuf>,
        /// Read the metric's time (a `time_of_maximum`, a `first_crossing`) instead of its value.
        #[arg(long, requires = "metric")]
        metric_time: bool,
        /// Where to write the points (NDJSON, one `mantra.surface-exploration-point/v1alpha1` per
        /// line after its header).
        #[arg(long)]
        points: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Weight a cohort's accepted virtual patients to declared population targets
    /// (`mantra.qsp-vpop-request/v1alpha1`): the weights minimize the targets' discrepancy plus
    /// `lambda KL(w || uniform)`, solved exactly through its dual with its duality gap reported
    /// (`mantra.qsp-vpop/v1alpha1`). A calibration target no weighting reaches is refused; a
    /// weighting below the declared ESS floor is reported `degenerate`; held-out targets are
    /// reported, never fitted.
    Vpop {
        /// The cohort ledger, checked against the request's `ledger_sha256`.
        ledger: PathBuf,
        /// The `mantra.qsp-vpop-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Fit the protocol's calibration experiments under the request's objective
    /// (`mantra.qsp-fit-result/v1alpha1`) with a ledger of every experiment and endpoint:
    /// `DeterministicMechanisticLikelihood` by the existing fit of the compiled pair, unchanged,
    /// with its parameter uncertainty; `WeightedResidualCost` by its own trust region, with the
    /// uncertainty its weights' declared meaning supports. A trial at which an experiment fails is
    /// refused; where one fails at the start no fit runs, the result names every failed
    /// experiment with no total, and the command exits with a failure.
    Fit {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1` taken under the protocol.
        measurements: PathBuf,
        /// The `mantra.qsp-calibration-request/v1alpha1`.
        request: PathBuf,
        /// Leave the parameter uncertainty out of the result: the fit's `uncertainty` is null. It is
        /// a second derivative in every pair of estimated parameters, which on a large network costs
        /// far more than the fit. Refused for `WeightedResidualCost`, whose covariance is read from
        /// the metric its own steps form.
        #[arg(long)]
        no_uncertainty: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Profile the request's declared objective over a `mantra.surface-exploration-request/
    /// v1alpha1` whose one evaluand is `supplied_objective`, and classify the local rank of a named
    /// operator at the anchor (`mantra.qsp-profile-result/v1alpha1`; each point, failed ones with
    /// their reasons, in `--points`). The surface is scored under the objective's own name; a Wilks interval
    /// is read only on a likelihood scale (`DeterministicMechanisticLikelihood`, or
    /// `WeightedResidualCost` with known inverse-variance weights). The local rank is the observed
    /// Hessian's, or `J'WJ`'s, at the anchor: never a structural-identifiability proof.
    Profile {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// The `mantra.qsp-measurements/v1alpha1` taken under the protocol.
        measurements: PathBuf,
        /// The `mantra.qsp-calibration-request/v1alpha1`.
        request: PathBuf,
        /// The `mantra.surface-exploration-request/v1alpha2`: axes, nuisance treatment, design
        /// and summaries; anchored at `model` (the package's values) or `fit_report` (`--fit`).
        exploration: PathBuf,
        /// A `mantra.qsp-fit-result/v1alpha1` of the same inputs and objective to anchor at.
        #[arg(long)]
        fit: Option<PathBuf>,
        /// Where to write the points (NDJSON, one `mantra.surface-exploration-point/v1alpha1` per line after its header).
        #[arg(long)]
        points: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl QspCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Compile { .. } => "qsp-compile",
            Self::Simulate { .. } => "qsp-simulate",
            Self::Fit { .. } => "qsp-fit",
            Self::Profile { .. } => "qsp-profile",
            Self::Cohort { .. } => "qsp-cohort",
            Self::SurrogateCohort { .. } => "qsp-surrogate-cohort",
            Self::Abc { .. } => "qsp-abc",
            Self::Posterior { .. } => "qsp-posterior",
            Self::Pareto { .. } => "qsp-pareto",
            Self::Vpop { .. } => "qsp-vpop",
            Self::Sensitivity { .. } => "qsp-sensitivity",
        }
    }
}

/// The parsed inputs.
pub(crate) struct Loaded {
    pub package: model::ModelPackage,
    pub protocol: QspProtocol,
    pub measurements: Option<QspMeasurements>,
    pub request: Option<QspCalibrationRequest>,
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {}", path.display()))
}

fn load(ctx: &Ctx<'_>, inputs: &Inputs) -> Result<Loaded> {
    let _phase = ctx.progress.phase("load");
    let model_bytes = read_bytes(&inputs.model)?;
    let package = model::load_model_package(&model_bytes)
        .map_err(anyhow::Error::msg)?
        .package;
    ctx.refuse_unsupported_frem(&package.scientific_model)?;
    ctx.refuse_unsupported_model_events(&package.scientific_model)?;
    let protocol: QspProtocol = read_json(&inputs.protocol)?;
    let measurements: Option<QspMeasurements> =
        inputs.measurements.as_deref().map(read_json).transpose()?;
    let request: Option<QspCalibrationRequest> =
        inputs.request.as_deref().map(read_json).transpose()?;
    if let Some(request) = &request {
        check_digests(
            request,
            &inputs.model,
            &inputs.protocol,
            inputs.measurements.as_deref(),
        )?;
    }
    Ok(Loaded {
        package,
        protocol,
        measurements,
        request,
    })
}

/// The request's declared digests against the files given.
pub(crate) fn check_digests(
    request: &QspCalibrationRequest,
    model: &Path,
    protocol: &Path,
    measurements: Option<&Path>,
) -> Result<()> {
    check_input_digests(request.digests.as_ref(), model, protocol, measurements)
}

/// Declared input digests against the files given.
pub(crate) fn check_input_digests(
    digests: Option<&qsp::request::InputDigests>,
    model: &Path,
    protocol: &Path,
    measurements: Option<&Path>,
) -> Result<()> {
    let Some(digests) = digests else {
        return Ok(());
    };
    let check = |declared: &Option<String>, path: Option<&Path>, what: &str| -> Result<()> {
        if let (Some(declared), Some(path)) = (declared, path) {
            let actual = qsp::compile::sha256_hex(&read_bytes(path)?);
            if *declared != actual {
                anyhow::bail!(
                    "the request was written for a {what} with SHA-256 {declared}, but {} has \
                     {actual}",
                    path.display()
                );
            }
        }
        Ok(())
    };
    check(&digests.model, Some(model), "model")?;
    check(&digests.protocol, Some(protocol), "protocol")?;
    check(&digests.measurements, measurements, "measurement set")
}

pub(crate) fn load_package(ctx: &Ctx<'_>, path: &Path) -> Result<model::ModelPackage> {
    let package = model::load_model_package(&read_bytes(path)?)
        .map_err(anyhow::Error::msg)?
        .package;
    ctx.refuse_unsupported_frem(&package.scientific_model)?;
    ctx.refuse_unsupported_model_events(&package.scientific_model)?;
    Ok(package)
}

pub(crate) fn compile(ctx: &Ctx<'_>, inputs: &Inputs) -> Result<(Loaded, qsp::Compiled)> {
    let loaded = load(ctx, inputs)?;
    let compiled = {
        let _phase = ctx.progress.phase("compile");
        qsp::compile(
            &loaded.package,
            &loaded.protocol,
            loaded.measurements.as_ref(),
            loaded.request.as_ref(),
        )
        .map_err(anyhow::Error::msg)?
    };
    ctx.warn_compilation_notices(&compiled.plan);
    Ok((loaded, compiled))
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: QspCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    match action {
        QspCommand::Simulate {
            runtime,
            model: model_path,
            protocol: protocol_path,
            grid,
            states,
            fluxes,
            fit: fit_path,
            measurements: measurements_path,
            request: request_path,
            band_level,
            band_draws,
            seed,
            vpop,
            ledger,
            quantiles,
            contrast,
            metrics,
            output,
        } => {
            if let (Some(vpop_path), Some(ledger_path)) = (vpop, ledger) {
                let policy = runtime.policy(
                    generic_ode_solver,
                    model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
                )?;
                let package = {
                    let _phase = ctx.progress.phase("load");
                    load_package(ctx, &model_path)?
                };
                let protocol: QspProtocol = read_json(&protocol_path)?;
                let vpop: qsp::vpop::VpopReport = read_json(&vpop_path)?;
                let ledger = read_bytes(&ledger_path)?;
                let contrasts = contrast
                    .iter()
                    .map(|text| {
                        let (experiment, reference) = text.split_once(':').with_context(|| {
                            format!("--contrast `{text}` is not EXPERIMENT:REFERENCE")
                        })?;
                        Ok(qsp::vpop_simulation::Contrast {
                            experiment: experiment.into(),
                            reference: reference.into(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let metric_request: Option<engine::derived_metrics::DerivedMetricRequest> =
                    metrics.as_deref().map(read_json).transpose()?;
                let simulation = {
                    let _phase = ctx.progress.phase("simulate");
                    qsp::vpop_simulation::run(
                        &package,
                        &protocol,
                        &ledger,
                        &vpop,
                        &quantiles,
                        &contrasts,
                        metric_request.as_ref(),
                        &policy,
                    )
                    .map_err(anyhow::Error::msg)?
                };
                let failed = simulation
                    .vps
                    .iter()
                    .filter(|vp| vp.failure.is_some())
                    .count();
                if failed > 0 {
                    ctx.progress.failures("failed_vps", failed);
                    ctx.frontend.warning(&format!(
                        "{failed} virtual patient(s) failed under this protocol; each keeps its \
                         weight, named in every summary as `failed_weight`"
                    ));
                }
                ctx.write_json(&simulation, output.as_deref())?;
                return Ok(super::Exit::Success);
            }
            let traces = qsp::trajectories::TraceSelection { states, fluxes };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let trajectories = match (fit_path, measurements_path, request_path) {
                (Some(fit_path), Some(measurements_path), Some(request_path)) => {
                    let measurements: QspMeasurements = read_json(&measurements_path)?;
                    let request: QspCalibrationRequest = read_json(&request_path)?;
                    check_digests(
                        &request,
                        &model_path,
                        &protocol_path,
                        Some(&measurements_path),
                    )?;
                    let fit: qsp::QspFitResult = read_json(&fit_path)?;
                    let band = band_level.map(|level| qsp::view::BandRequest {
                        level,
                        draws: band_draws,
                        seed,
                    });
                    let _phase = ctx.progress.phase("simulate");
                    qsp::view::fitted_view(
                        &package,
                        &protocol,
                        &measurements,
                        &request,
                        &fit,
                        grid,
                        band,
                        traces,
                        &policy,
                    )
                    .map_err(anyhow::Error::msg)?
                }
                _ => {
                    let _phase = ctx.progress.phase("simulate");
                    qsp::trajectories::simulate_with(&package, &protocol, grid, traces, &policy)
                        .map_err(anyhow::Error::msg)?
                }
            };
            warn_equilibria(ctx, &trajectories.equilibria);
            ctx.write_json(&trajectories, output.as_deref())?;
        }
        QspCommand::Fit {
            runtime,
            model: model_path,
            protocol: protocol_path,
            measurements: measurements_path,
            request: request_path,
            no_uncertainty,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let (package, protocol, measurements, request) = {
                let _phase = ctx.progress.phase("load");
                let package = load_package(ctx, &model_path)?;
                let protocol: QspProtocol = read_json(&protocol_path)?;
                let measurements: QspMeasurements = read_json(&measurements_path)?;
                let request: QspCalibrationRequest = read_json(&request_path)?;
                check_digests(
                    &request,
                    &model_path,
                    &protocol_path,
                    Some(&measurements_path),
                )?;
                (package, protocol, measurements, request)
            };
            let result = {
                let _phase = ctx.progress.phase("fit");
                qsp::fit::fit_reporting(
                    &package,
                    &protocol,
                    &measurements,
                    &request,
                    &policy,
                    !no_uncertainty,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let Some(fit) = result.fit.as_deref() {
                ctx.warn_conditional_hessian_audit(fit.conditional_hessian_audit.as_ref());
                ctx.warn_uncertainty_unavailable(fit.uncertainty_unavailable.as_deref());
            }
            warn_equilibria(ctx, &result.equilibria);
            ctx.write_json(&result, output.as_deref())?;
            if !result.failures.is_empty() {
                ctx.progress
                    .failures("failed_experiments", result.failures.len());
                let named: Vec<String> = result
                    .failures
                    .iter()
                    .map(|f| format!("{} ({}): {}", f.experiment, f.subject, f.reason))
                    .collect();
                ctx.frontend.warning(&format!(
                    "{} calibration experiment replicate(s) failed at the {} point, so the \
                     objective is undefined and the result has no total: {}",
                    named.len(),
                    match result.ledger.point {
                        qsp::fit::LedgerPoint::Start => "start",
                        qsp::fit::LedgerPoint::Reported => "reported",
                    },
                    named.join("; ")
                ));
                return Ok(super::Exit::Failure);
            }
        }
        QspCommand::Profile {
            runtime,
            model: model_path,
            protocol: protocol_path,
            measurements: measurements_path,
            request: request_path,
            exploration: exploration_path,
            fit: fit_path,
            points: points_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let _phase = ctx.progress.phase("load");
            let package = load_package(ctx, &model_path)?;
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let measurements: QspMeasurements = read_json(&measurements_path)?;
            let request: QspCalibrationRequest = read_json(&request_path)?;
            check_digests(
                &request,
                &model_path,
                &protocol_path,
                Some(&measurements_path),
            )?;
            let exploration_bytes = read_bytes(&exploration_path)?;
            let exploration: mantra_api::explore::ExplorationRequest =
                serde_json::from_slice(&exploration_bytes)
                    .with_context(|| format!("parse {}", exploration_path.display()))?;
            let fit: Option<qsp::QspFitResult> = fit_path.as_deref().map(read_json).transpose()?;
            drop(_phase);
            let lineage = mantra_api::explore::Lineage {
                model_sha256: qsp::compile::sha256_hex(&serde_json::to_vec(
                    &package.scientific_model,
                )?),
                events_sha256: qsp::compile::sha256_hex(&read_bytes(&measurements_path)?),
                request_sha256: qsp::compile::sha256_hex(&exploration_bytes),
                runtime_policy_sha256: qsp::compile::sha256_hex(&serde_json::to_vec_pretty(
                    &policy,
                )?),
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let profiled = {
                let _phase = ctx.progress.phase("profile");
                qsp::profile::profile(
                    &package,
                    &protocol,
                    &measurements,
                    &request,
                    fit.as_ref(),
                    &exploration,
                    &policy,
                    lineage,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let Some(points_path) = &points_path {
                let points = mantra_api::explore::point_table_ndjson(
                    &profiled.exploration.header,
                    &profiled.exploration.points,
                )
                .map_err(anyhow::Error::msg)?;
                fs::write(points_path, points)
                    .with_context(|| format!("write {}", points_path.display()))?;
            }
            ctx.write_json(&profiled.result, output.as_deref())?;
            let failed = profiled.result.exploration.denominators.failed;
            if failed > 0 {
                ctx.progress.failures("failed_points", failed);
                ctx.frontend.warning(&format!(
                    "{failed} profile point(s) could not be scored; each is among the points \
                     (--points) with its reason"
                ));
            }
        }
        QspCommand::Cohort {
            runtime,
            model: model_path,
            protocol: protocol_path,
            request: request_path,
            ledger: ledger_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let request: qsp::cohort::CohortRequest = read_json(&request_path)?;
            check_input_digests(request.digests.as_ref(), &model_path, &protocol_path, None)?;
            let cohort = {
                let _phase = ctx.progress.phase("cohort");
                qsp::cohort::run(&package, &protocol, &request, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            let mut split = mantra_api::exec::split::Lap::start();
            fs::write(&ledger_path, &cohort.ledger)
                .with_context(|| format!("write {}", ledger_path.display()))?;
            split.end("command: write the ledger");
            let counts = &cohort.report.counts;
            let failed =
                counts["solver_failed"] + counts["output_failed"] + counts["equilibrium_failed"];
            if failed > 0 {
                ctx.progress.failures("failed_candidates", failed);
                ctx.frontend.warning(&format!(
                    "{failed} candidate(s) could not be simulated; each is in the ledger with its \
                     reason"
                ));
            }
            if counts["accepted"] == 0 {
                ctx.frontend
                    .warning("no candidate was accepted: the cohort has nothing to weight");
            }
            ctx.write_json(&cohort.report, output.as_deref())?;
        }
        QspCommand::SurrogateCohort {
            runtime,
            model: model_path,
            protocol: protocol_path,
            request: request_path,
            ledger: ledger_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let request: qsp::surrogate::SurrogateCohortRequest = read_json(&request_path)?;
            check_input_digests(
                request.cohort.digests.as_ref(),
                &model_path,
                &protocol_path,
                None,
            )?;
            let cohort = {
                let _phase = ctx.progress.phase("surrogate cohort");
                qsp::surrogate::run(&package, &protocol, &request, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            fs::write(&ledger_path, &cohort.ledger)
                .with_context(|| format!("write {}", ledger_path.display()))?;
            let counts = &cohort.report.counts;
            let failed =
                counts["solver_failed"] + counts["output_failed"] + counts["equilibrium_failed"];
            if failed > 0 {
                ctx.progress.failures("failed_candidates", failed);
                ctx.frontend.warning(&format!(
                    "{failed} candidate(s) could not be simulated; each is in the ledger with its \
                     reason"
                ));
            }
            if cohort
                .report
                .holdout
                .false_reject_rate
                .is_some_and(|r| r > 0.0)
            {
                ctx.frontend.warning(
                    "the screen rejected plausible hold-out candidates: the accepted VPs \
                     under-cover the plausible region where it ran (see `holdout`)",
                );
            }
            ctx.write_json(&cohort.report, output.as_deref())?;
        }
        QspCommand::Abc {
            runtime,
            model: model_path,
            protocol: protocol_path,
            measurements: measurements_path,
            request: request_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let measurements: QspMeasurements = read_json(&measurements_path)?;
            let request: qsp::abc::AbcRequest = read_json(&request_path)?;
            check_input_digests(
                request.digests.as_ref(),
                &model_path,
                &protocol_path,
                Some(&measurements_path),
            )?;
            let report = {
                let _phase = ctx.progress.phase("abc");
                qsp::abc::run(&package, &protocol, &measurements, &request, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            if let qsp::abc::AbcStatus::AttemptsExhausted { generation, .. } = report.status {
                ctx.frontend.warning(&format!(
                    "a particle of generation {generation} ran out of attempts; the result is \
                     the last completed generation's"
                ));
            }
            let failed: usize = report
                .generations
                .iter()
                .flat_map(|g| g.failed.values())
                .sum();
            if failed > 0 {
                ctx.progress.failures("failed_simulations", failed);
            }
            ctx.write_json(&report, output.as_deref())?;
        }
        QspCommand::Posterior {
            runtime,
            model: model_path,
            protocol: protocol_path,
            measurements: measurements_path,
            request: request_path,
            draws,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let measurements: QspMeasurements = read_json(&measurements_path)?;
            let request: qsp::posterior::QspPosteriorRequest = read_json(&request_path)?;
            check_input_digests(
                request.digests.as_ref(),
                &model_path,
                &protocol_path,
                Some(&measurements_path),
            )?;
            let mut result = {
                let _phase = ctx.progress.phase("sample");
                qsp::posterior::run(&package, &protocol, &measurements, &request, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            for reason in &result.sample.qualification.reasons {
                ctx.frontend
                    .warning(&format!("the sample is not qualified: {reason}"));
            }
            if let Some(path) = &draws {
                if let Some(text) = result
                    .sample
                    .take_draws_ndjson()
                    .map_err(anyhow::Error::msg)?
                {
                    fs::write(path, text).with_context(|| format!("write {}", path.display()))?;
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        result.sample.draws_artifact.filename = name.into();
                    }
                }
            }
            ctx.write_json(&result, output.as_deref())?;
        }
        QspCommand::Pareto {
            runtime,
            model: model_path,
            protocol: protocol_path,
            measurements: measurements_path,
            request: request_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let measurements: QspMeasurements = read_json(&measurements_path)?;
            let request: qsp::pareto::QspParetoRequest = read_json(&request_path)?;
            check_input_digests(
                request.digests.as_ref(),
                &model_path,
                &protocol_path,
                Some(&measurements_path),
            )?;
            let result = {
                let _phase = ctx.progress.phase("traverse");
                qsp::pareto::run(&package, &protocol, &measurements, &request, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            if let Some(reason) = &result.traversal.incomplete {
                ctx.frontend
                    .warning(&format!("the archive is incomplete: {reason}"));
            }
            let unsolved = result.counts.subproblems_unsolved;
            if unsolved > 0 {
                ctx.progress.failures("unsolved_subproblems", unsolved);
            }
            ctx.write_json(&result, output.as_deref())?;
        }
        QspCommand::Sensitivity {
            runtime,
            model: model_path,
            protocol: protocol_path,
            exploration: exploration_path,
            experiment,
            endpoint,
            time,
            metric,
            metrics: metrics_path,
            metric_time,
            points: points_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let target = match (endpoint, time, metric) {
                (Some(endpoint), Some(time), None) => qsp::sensitivity::ProtocolTarget::Output {
                    experiment,
                    endpoint,
                    time,
                },
                (None, None, Some(metric)) => qsp::sensitivity::ProtocolTarget::Metric {
                    experiment,
                    metric,
                    time: metric_time,
                },
                _ => anyhow::bail!(
                    "name the target: --endpoint with --time, or --metric with --metrics"
                ),
            };
            let _phase = ctx.progress.phase("load");
            let package = load_package(ctx, &model_path)?;
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let exploration_bytes = read_bytes(&exploration_path)?;
            let exploration: mantra_api::explore::ExplorationRequest =
                serde_json::from_slice(&exploration_bytes)
                    .with_context(|| format!("parse {}", exploration_path.display()))?;
            let metric_request: Option<engine::derived_metrics::DerivedMetricRequest> =
                metrics_path.as_deref().map(read_json).transpose()?;
            drop(_phase);
            let lineage = mantra_api::explore::Lineage {
                model_sha256: qsp::compile::sha256_hex(&serde_json::to_vec(
                    &package.scientific_model,
                )?),
                events_sha256: qsp::compile::sha256_hex(&read_bytes(&protocol_path)?),
                request_sha256: qsp::compile::sha256_hex(&exploration_bytes),
                runtime_policy_sha256: qsp::compile::sha256_hex(&serde_json::to_vec_pretty(
                    &policy,
                )?),
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let explored = {
                let _phase = ctx.progress.phase("explore");
                qsp::sensitivity::sensitivity(
                    &package,
                    &protocol,
                    &exploration,
                    &target,
                    metric_request.as_ref(),
                    &policy,
                    lineage,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let Some(points_path) = &points_path {
                let points = mantra_api::explore::point_table_ndjson(
                    &explored.exploration.header,
                    &explored.exploration.points,
                )
                .map_err(anyhow::Error::msg)?;
                fs::write(points_path, points)
                    .with_context(|| format!("write {}", points_path.display()))?;
            }
            ctx.write_json(&explored.result, output.as_deref())?;
            let failed = explored.result.exploration.denominators.failed;
            if failed > 0 {
                ctx.progress.failures("failed_points", failed);
                ctx.frontend.warning(&format!(
                    "{failed} point(s) could not be evaluated; each is among the points \
                     (--points) with its reason, and every summary counts them"
                ));
            }
        }
        QspCommand::Vpop {
            ledger: ledger_path,
            request: request_path,
            output,
        } => {
            let ledger = read_bytes(&ledger_path)?;
            let request: qsp::vpop::VpopRequest = read_json(&request_path)?;
            let report = {
                let _phase = ctx.progress.phase("weight");
                qsp::vpop::run(&ledger, &request).map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
            match report.status {
                qsp::vpop::VpopStatus::Weighted => {}
                qsp::vpop::VpopStatus::Degenerate => ctx.frontend.warning(&format!(
                    "the weighting is degenerate: its effective sample size {:.3} is below the \
                     declared floor {}",
                    report.effective_sample_size, report.ess_floor
                )),
                qsp::vpop::VpopStatus::NotConverged => {
                    ctx.frontend.warning(&format!(
                        "the weighting did not converge (KKT residual {:e}); its weights are not \
                         a virtual population",
                        report.solver.kkt_residual
                    ));
                    return Ok(super::Exit::Failure);
                }
            }
        }
        QspCommand::Compile { inputs, out_dir } => {
            let (_, compiled) = compile(ctx, &inputs)?;
            fs::create_dir_all(&out_dir)
                .with_context(|| format!("create {}", out_dir.display()))?;
            ctx.write_json(&compiled.events, Some(&out_dir.join("events.json")))?;
            ctx.write_json(&compiled.report, Some(&out_dir.join("compilation.json")))?;
        }
    }
    Ok(super::Exit::Success)
}

/// An equilibrated experiment whose run did not pass its residual test is reported in the
/// result and said on stderr (issue #329, slice 3).
fn warn_equilibria(ctx: &Ctx<'_>, certificates: &[qsp::equilibrium::EquilibriumCertificate]) {
    for certificate in certificates.iter().filter(|c| !c.passed) {
        let what = match certificate.duration {
            Some(duration) => {
                format!("its initial state is the end of a {duration}-long run, not an equilibrium")
            }
            None => "no root was certified".into(),
        };
        ctx.frontend.warning(&format!(
            "experiment {}'s equilibration did not pass its residual test: {} (tolerance {}); \
             {what} (`equilibria` in the result)",
            certificate.experiment,
            certificate.residual.map_or_else(
                || certificate.failure.clone().unwrap_or_default(),
                |r| format!("residual {r:e}")
            ),
            certificate.residual_tolerance,
        ));
    }
    for certificate in certificates {
        let class = certificate.root.as_ref().and_then(|root| root.class);
        if let Some(
            class @ (qsp::equilibrium::RootClass::Unstable
            | qsp::equilibrium::RootClass::Marginal
            | qsp::equilibrium::RootClass::Nonphysical),
        ) = class
        {
            ctx.frontend.warning(&format!(
                "experiment {}'s equilibrium is {} (`equilibria` in the result)",
                certificate.experiment,
                serde_json::to_value(class).unwrap_or_default()
            ));
        }
    }
}
