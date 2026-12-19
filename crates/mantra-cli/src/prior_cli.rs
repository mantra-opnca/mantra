//! `mantra prior` (issue #202, `docs/population-priors.md`): what a population prior means against
//! a model before any fit (`check`), what it implies for the data (`predictive`), and a prior made
//! from an earlier fit (`from-fit`). A fit reads a prior with `mantra fit --population-prior`.

use super::{apply_held_request, read_json, Ctx, Exit};
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use mantra_api::engine;
use mantra_api::fit::population_prior::{self, PopulationPriorDocument};
use mantra_api::interop::bundle;
use mantra_api::model;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Subcommand)]
pub enum PriorCommand {
    /// Resolve a `mantra.population-prior/v1alpha1` document against a model, every refusal
    /// applied, and report each factor: the chart coordinates it reads, its measure, its family's
    /// numbers with every dispersion converted, its value at the model's own point and, for an
    /// inverse-Wishart, the mode, mean (where it exists) and `E[Omega^-1]^-1` of its matrix under
    /// its declared convention (`nwpri`: `Psi = df * omega_p`; `mode`: `Psi = (df + q + 1) *
    /// matrix`).
    Check {
        model: PathBuf,
        /// The prior document.
        #[arg(long)]
        request: PathBuf,
        /// A held-parameter request, as the fit will declare it.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Prior-predictive simulation: `--replicates` draws of the prior's coordinates (every other
    /// population parameter at the model's value), each simulated as one stochastic replicate of
    /// the events' design. An improper (`flat`) prior has no draws and is refused.
    Predictive {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        replicates: usize,
        #[arg(long, default_value_t = 20261028)]
        seed: u64,
        /// Simulate the predictions without residual noise.
        #[arg(long)]
        no_residual_noise: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Make a prior from an earlier fit (`docs/population-priors.md` section 9): a verified run
    /// bundle, or a project attempt read by the digests its run record names. The fit's estimate
    /// is the centre and its qualified uncertainty report's marginal covariance the spread, for
    /// the parameters `--map` declares (identical names still declared); a covariance unit takes
    /// the estimate as its centre and the caller's degrees of freedom. Every conversion choice is
    /// recorded in the document's provenance, and the document is checked against `--model`, the
    /// model the fit that reads it will be of.
    FromFit {
        /// A run bundle directory written by `mantra fit` with its uncertainty; or omit and give
        /// `--project` and `--attempt`.
        bundle: Option<PathBuf>,
        #[arg(long, requires = "attempt")]
        project: Option<PathBuf>,
        #[arg(long, requires = "project")]
        attempt: Option<String>,
        /// The model package the prior will be read with.
        #[arg(long)]
        model: PathBuf,
        /// A held-parameter request, as the fit that reads the prior will declare it.
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// `SOURCE=TARGET`, one per fixed-effect or residual parameter carried.
        #[arg(long)]
        map: Vec<String>,
        /// `SOURCE_EFFECTS=TARGET_EFFECTS` (comma-separated effect ids), one per covariance unit,
        /// each with its `--omega-df`.
        #[arg(long)]
        omega: Vec<String>,
        /// The degrees of freedom of each `--omega`, in order: the caller's, never inferred.
        #[arg(long = "omega-df")]
        omega_df: Vec<f64>,
        /// How an estimated covariance is read as an inverse-Wishart's matrix.
        #[arg(long, value_parser = ["nwpri", "mode"], default_value = "nwpri")]
        omega_center: String,
        /// `chart` (the report's coordinate covariance, a chart-measure Gaussian) or `natural`
        /// (the delta-method natural covariance, a lossy re-expression).
        #[arg(long, value_parser = ["chart", "natural"])]
        transport: String,
        /// The caller's statement of how the source's subjects relate to the destination's.
        #[arg(long, value_parser = ["none", "disjoint-subjects", "unknown"])]
        data_overlap: String,
        /// Multiplies the Gaussian's precision (`> 0`).
        #[arg(long)]
        precision_multiplier: Option<f64>,
        /// Accept an unqualified or ridged uncertainty report (recorded).
        #[arg(long)]
        allow_unqualified: bool,
        /// The source was itself prior-informed: take its local posterior as the new prior.
        #[arg(long)]
        source_posterior_as_prior: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Derive a prior from a base prior by a declared `mantra.prior-policy/v1alpha1` (issue #383,
    /// `docs/population-priors.md` section 17): retain, weaken, release (a Gaussian's marginal),
    /// a proper weak target, a skeptical deviation, hold or recenter, in order. The result keeps
    /// the base's provenance and records the base's digest and every step; it is checked against
    /// `--model`. A `hold` step's held-parameter request is written to `--held-output`.
    Policy {
        /// The base prior document.
        base: PathBuf,
        /// The policy request.
        #[arg(long)]
        request: PathBuf,
        /// The model package the derived prior will be read with.
        #[arg(long)]
        model: PathBuf,
        /// A held-parameter request the analysis already declares; a `hold` step adds to it.
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// Where a `hold` step's held-parameter request is written; required when there is one.
        #[arg(long)]
        held_output: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl PriorCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "prior-check",
            Self::Predictive { .. } => "prior-predictive",
            Self::FromFit { .. } => "prior-from-fit",
            Self::Policy { .. } => "prior-policy",
        }
    }
}

/// A fit's `--population-prior`: the document's bytes as given (the bundle stores them) and the
/// document, validated. A prior converted from an earlier fit whose events file is this fit's,
/// byte for byte, is refused as detected reuse of the data (`docs/population-priors.md` section
/// 9); hashes detect identical files only, never a partially overlapping cohort.
pub(crate) fn read_population_prior(
    path: Option<&Path>,
    events: &Path,
) -> Result<Option<(Vec<u8>, Box<PopulationPriorDocument>)>> {
    let Some(path) = path else {
        return Ok(None);
    };
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let document: PopulationPriorDocument =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
    document.validate().map_err(anyhow::Error::msg)?;
    if document
        .provenance
        .as_ref()
        .is_some_and(|p| p.source_events_sha256.is_some())
    {
        let events_bytes =
            fs::read(events).with_context(|| format!("read {}", events.display()))?;
        population_prior::refuse_reused_events(&document, &bundle::compute_sha256(&events_bytes))
            .map_err(anyhow::Error::msg)?;
    }
    Ok(Some((bytes, Box::new(document))))
}

pub(crate) fn run(ctx: &Ctx, action: PriorCommand) -> Result<Exit> {
    match action {
        PriorCommand::Check {
            model: source,
            request,
            held_request,
            output,
        } => {
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let plan = package.compile().map_err(anyhow::Error::msg)?;
            let (plan, _) = apply_held_request(plan, &package, held_request.as_deref())?;
            let document: PopulationPriorDocument = read_json(&request)?;
            let report = population_prior::check_population_prior(&document, &plan)
                .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        PriorCommand::Predictive {
            model: source,
            events,
            request,
            held_request,
            replicates,
            seed,
            no_residual_noise,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let (plan, _) = apply_held_request(plan, &package, held_request.as_deref())?;
            let document: PopulationPriorDocument = read_json(&request)?;
            let config = engine::SimulationConfig {
                seed,
                replicates,
                with_residual_noise: !no_residual_noise,
                ..engine::SimulationConfig::default()
            };
            let report = {
                let _phase = ctx.progress.phase("simulate");
                population_prior::prior_predictive(
                    &document,
                    &package,
                    &plan,
                    &population,
                    &model::RuntimePolicy::default(),
                    &config,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
        }
        PriorCommand::FromFit {
            bundle: bundle_dir,
            project,
            attempt,
            model: target,
            held_request,
            map: mapping,
            omega: covariance_units,
            omega_df,
            omega_center,
            transport,
            data_overlap,
            precision_multiplier,
            allow_unqualified,
            source_posterior_as_prior,
            output,
        } => {
            use population_prior::{
                prior_from_fit, ConversionSource, CovarianceCenter, CovarianceUnitRequest,
                DataOverlap, ParameterMapping, PriorConversionRequest, PriorTransport,
            };
            let mapping = mapping
                .iter()
                .map(|pair| {
                    let (source, target) = pair
                        .split_once('=')
                        .with_context(|| format!("--map {pair}: expected SOURCE=TARGET"))?;
                    Ok(ParameterMapping {
                        source: source.trim().into(),
                        target: target.trim().into(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if covariance_units.len() != omega_df.len() {
                bail!(
                    "{} --omega but {} --omega-df: every covariance unit takes the caller's \
                     degrees of freedom (an estimate carries no prior strength of its own)",
                    covariance_units.len(),
                    omega_df.len()
                );
            }
            let effects = |list: &str| -> Vec<String> {
                list.split(',').map(|e| e.trim().to_string()).collect()
            };
            let covariance_units = covariance_units
                .iter()
                .zip(&omega_df)
                .map(|(pair, df)| {
                    let (source, target) = pair.split_once('=').with_context(|| {
                        format!("--omega {pair}: expected SOURCE_EFFECTS=TARGET_EFFECTS")
                    })?;
                    Ok(CovarianceUnitRequest {
                        source_effects: effects(source),
                        target_effects: effects(target),
                        df: *df,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let request = PriorConversionRequest {
                mapping,
                covariance_units,
                center: if omega_center == "mode" {
                    CovarianceCenter::Mode
                } else {
                    CovarianceCenter::Nwpri
                },
                transport: if transport == "natural" {
                    PriorTransport::Natural
                } else {
                    PriorTransport::Chart
                },
                data_overlap: match data_overlap.as_str() {
                    "none" => DataOverlap::None,
                    "disjoint-subjects" => DataOverlap::DisjointSubjects,
                    _ => DataOverlap::Unknown,
                },
                precision_multiplier,
                allow_unqualified,
                source_posterior_as_prior,
            };
            let bytes = fs::read(&target).with_context(|| format!("read {}", target.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let plan = package.compile().map_err(anyhow::Error::msg)?;
            let (plan, _) = apply_held_request(plan, &package, held_request.as_deref())?;
            let document = match (bundle_dir, project, attempt) {
                (Some(dir), None, None) => {
                    // The one reader of a fit's bundle (issue #339): verified, a failed run
                    // refused, its one fit artifact read; a stage that is no marginal fit, and the
                    // fit of a structured plan, refused by name.
                    let crate::fitted::FitBundle {
                        manifest,
                        manifest_bytes,
                        artifact: estimates,
                    } = crate::fitted::read_fit_bundle(&dir)?;
                    let fit = match super::read_any_fit_result(&dir.join(&estimates.path))? {
                        mantra_api::fit::AnyFitResult::SingleLevel(fit) => *fit,
                        other => bail!(
                            "{} is the fit of {} plans; a prior is read from the fit of a \
                             single-level plan",
                            dir.display(),
                            other.latent_structure().name()
                        ),
                    };
                    let uncertainty = manifest
                        .artifacts
                        .iter()
                        .find(|a| a.kind == "parameter_uncertainty_report")
                        .context(
                            "the bundle has no `parameter_uncertainty_report` artifact (a point \
                             estimate alone is not a prior)",
                        )?;
                    let report: mantra_api::fit::ParameterUncertaintyReport =
                        read_json(&dir.join(&uncertainty.path))?;
                    let source = ConversionSource {
                        fit: &fit,
                        report: &report,
                        estimates_sha256: estimates.sha256.clone(),
                        uncertainty_sha256: uncertainty.sha256.clone(),
                        manifest_sha256: Some(bundle::compute_sha256(&manifest_bytes)),
                        attempt: None,
                        events_sha256: Some(manifest.events.sha256.clone()),
                        engine_version: manifest.engine_version.clone(),
                    };
                    prior_from_fit(&source, &request, &plan).map_err(anyhow::Error::msg)?
                }
                (None, Some(project), Some(attempt)) => {
                    let store = mantra_api::project::Store::open(&project)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    let read = mantra_api::project::prior_source_of(&store, &attempt)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    let source = ConversionSource {
                        fit: &read.fit,
                        report: &read.report,
                        estimates_sha256: read.estimates_sha256.clone(),
                        uncertainty_sha256: read.uncertainty_sha256.clone(),
                        manifest_sha256: None,
                        attempt: Some(attempt.clone()),
                        events_sha256: Some(read.events_sha256.clone()),
                        engine_version: read.engine_version.clone(),
                    };
                    prior_from_fit(&source, &request, &plan).map_err(anyhow::Error::msg)?
                }
                _ => bail!("give a bundle directory, or --project and --attempt, not both"),
            };
            ctx.write_json(&document, output.as_deref())?;
        }
        PriorCommand::Policy {
            base,
            request,
            model: source,
            held_request,
            held_output,
            output,
        } => {
            let base: PopulationPriorDocument = read_json(&base)?;
            let request: population_prior::PriorPolicyRequest = read_json(&request)?;
            let outcome = population_prior::apply_prior_policy(&base, &request)
                .map_err(anyhow::Error::msg)?;
            // The analysis's own held set and the policy's together, as the fit will declare
            // them: the derived prior is checked against that plan.
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let mut held = match held_request.as_deref() {
                Some(path) => Some(super::load_held_parameter_request(path)?),
                None => None,
            };
            if let Some(added) = &outcome.held {
                let combined = held.get_or_insert_with(|| model::held::HeldParameterRequest {
                    schema_version: added.schema_version.clone(),
                    held: Vec::new(),
                });
                combined.held.extend(added.held.iter().cloned());
                let Some(path) = held_output.as_deref() else {
                    bail!(
                        "the policy holds {:?}: give --held-output for the held-parameter request \
                         the analysis must declare",
                        outcome.document.policy.as_ref().map(|p| &p.held)
                    );
                };
                std::fs::write(path, serde_json::to_vec_pretty(combined)?)
                    .with_context(|| format!("write {}", path.display()))?;
            } else if held_output.is_some() {
                bail!("--held-output is written only by a policy with a `hold` step");
            }
            let mut plan = package.compile().map_err(anyhow::Error::msg)?;
            if let Some(request) = &held {
                let resolved =
                    model::held::resolve_held_parameters(&package.scientific_model, request)
                        .map_err(anyhow::Error::msg)?;
                plan = plan
                    .with_held_parameters(&resolved)
                    .map_err(anyhow::Error::msg)?;
            }
            population_prior::check_population_prior(&outcome.document, &plan)
                .map_err(anyhow::Error::msg)?;
            ctx.write_json(&outcome.document, output.as_deref())?;
        }
    }
    Ok(Exit::Success)
}
