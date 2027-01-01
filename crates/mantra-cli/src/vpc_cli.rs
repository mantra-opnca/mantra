//! `mantra vpc` (issue #87, `docs/vpc.md`): a visual predictive check's summary from a fit, the
//! observed events, a simulation of the fitted model on them and a request. It reads artifacts
//! and runs no simulation: `mantra simulate --fit FIT --replicates N --seed S` makes the one it
//! reads, a run of its own.

use super::{fitted, read_json, Ctx};
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::engine::SimulationReport;
use mantra_api::fit;
use mantra_api::interop::bundle::{self, RunBundleManifest, RunBundleStatus};
use mantra_api::model;
use mantra_api::predictive_check::{self as check, vpc::VpcRequest};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

/// The six VPC requests, told apart by their `schema_version`.
enum VpcKind {
    Continuous(VpcRequest),
    Categorical(check::categorical::CategoricalVpcRequest),
    Survival(check::survival::SurvivalVpcRequest),
    EventProcess(check::event_process::EventProcessVpcRequest),
    Derived(check::derived::DerivedMetricVpcRequest),
    StateOccupancy(check::state_occupancy::StateOccupancyVpcRequest),
}

pub(crate) struct VpcArgs {
    pub model: PathBuf,
    pub events: PathBuf,
    pub fit: Option<PathBuf>,
    pub simulation: PathBuf,
    pub request: PathBuf,
    pub reference_events: Option<PathBuf>,
    pub reference_simulation: Option<PathBuf>,
    pub generic_ode_solver: model::GenericOdeSolverPolicy,
    pub output: Option<PathBuf>,
}

/// A simulation read for a check, and what it says of its replicates' parameters.
pub(crate) struct ReadSimulation {
    pub report: SimulationReport,
    pub parameters: SimulatedParameters,
    pub bundle_id: Option<String>,
    /// A FREM simulation's experiment and drawn covariates (issue #405).
    pub frem: Option<FremDraws>,
}

/// What a FREM simulation adds to its records: the experiment and, in the joint one, the
/// covariates and cells it drew.
pub(crate) struct FremDraws {
    pub experiment: mantra_api::engine::frem::FremSimulationExperiment,
    pub covariates: Vec<mantra_api::engine::frem::SimulatedFremCovariate>,
    pub cells: Vec<mantra_api::engine::frem::SimulatedFremCell>,
}

impl FremDraws {
    pub(crate) fn context(&self) -> check::frem::FremContext<'_> {
        check::frem::FremContext {
            experiment: self.experiment,
            covariates: &self.covariates,
            cells: &self.cells,
        }
    }
}

/// Where a simulation's replicates take their parameters.
pub(crate) enum SimulatedParameters {
    /// Every replicate simulates one set of values.
    Fixed,
    /// Each replicate draws them from an uncertainty report, qualified or not.
    Uncertainty { qualified: bool },
    /// Each replicate simulates one draw of a posterior sample (issue #304).
    Posterior(fit::posterior_sampling::PosteriorPredictiveSource),
}

const SIMULATION_KINDS: [&str; 5] = [
    "simulation_report",
    "frem_simulation_report",
    "parameter_uncertainty_simulation_report",
    "occasion_parameter_uncertainty_simulation_report",
    "posterior_predictive_simulation_report",
];

/// A simulation report, a simulation with parameter uncertainty, a posterior predictive
/// simulation, or a run bundle of any of them.
pub(crate) fn read_simulation(path: &Path) -> Result<ReadSimulation> {
    let (bytes, bundle_id) = if path.is_dir() {
        let report = bundle::verify_run_bundle(path).map_err(anyhow::Error::msg)?;
        if !report.valid {
            bail!(
                "{} is not a valid run bundle: {}",
                path.display(),
                report.errors.join("; ")
            );
        }
        let manifest: RunBundleManifest =
            serde_json::from_slice(&fs::read(path.join("manifest.json"))?)
                .context("parse the bundle's manifest")?;
        if manifest.status == RunBundleStatus::Failed {
            bail!(
                "the simulation bundle {} records a failed run",
                manifest.bundle_id
            );
        }
        let artifact = manifest
            .artifacts
            .iter()
            .find(|a| SIMULATION_KINDS.contains(&a.kind.as_str()))
            .ok_or_else(|| {
                anyhow!(
                    "the bundle {} holds no simulation (an artifact of kind {})",
                    path.display(),
                    SIMULATION_KINDS.join(" or ")
                )
            })?;
        (
            fs::read(path.join(&artifact.path))?,
            Some(manifest.bundle_id.clone()),
        )
    } else {
        (
            fs::read(path).with_context(|| format!("read {}", path.display()))?,
            None,
        )
    };
    let value: Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
    if value.get("schema_version").and_then(Value::as_str)
        == Some(mantra_api::engine::frem::FREM_SIMULATION_REPORT_SCHEMA)
    {
        let report: mantra_api::engine::frem::FremSimulationReport = serde_json::from_value(value)
            .with_context(|| format!("parse {} as a FREM simulation", path.display()))?;
        return Ok(ReadSimulation {
            report: report.simulation,
            parameters: SimulatedParameters::Fixed,
            bundle_id,
            frem: Some(FremDraws {
                experiment: report.experiment,
                covariates: report.covariates,
                cells: report.cells,
            }),
        });
    }
    if value.get("schema_version").and_then(Value::as_str)
        == Some(fit::posterior_sampling::POSTERIOR_PREDICTIVE_REPORT_SCHEMA)
    {
        let report: fit::posterior_sampling::PosteriorPredictiveReport =
            serde_json::from_value(value).with_context(|| {
                format!(
                    "parse {} as a posterior predictive simulation",
                    path.display()
                )
            })?;
        return Ok(ReadSimulation {
            parameters: SimulatedParameters::Posterior(report.source),
            report: report.simulation,
            bundle_id,
            frem: None,
        });
    }
    // A simulation with parameter uncertainty wraps the simulation report with its source.
    if value.get("simulation").is_some() && value.get("source").is_some() {
        let mut wrapped: fit::UncertaintySimulationReport = serde_json::from_value(value)
            .with_context(|| {
                format!(
                    "parse {} as a simulation with parameter uncertainty",
                    path.display()
                )
            })?;
        return Ok(ReadSimulation {
            parameters: SimulatedParameters::Uncertainty {
                qualified: wrapped.source.qualified,
            },
            frem: drawn_beside(&mut wrapped.simulation),
            report: wrapped.simulation,
            bundle_id,
        });
    }
    if value.get("simulation").is_some() {
        bail!(
            "{} is a simulation with parameter uncertainty of a kind a VPC does not read yet",
            path.display()
        );
    }
    let mut report: SimulationReport = serde_json::from_value(value)
        .with_context(|| format!("parse {} as a simulation report", path.display()))?;
    Ok(ReadSimulation {
        frem: drawn_beside(&mut report),
        report,
        parameters: SimulatedParameters::Fixed,
        bundle_id,
    })
}

/// What `mantra simulate --experiment` drew of a FREM model's covariates (issue #512).
fn drawn_beside(report: &mut SimulationReport) -> Option<FremDraws> {
    report.frem.take().map(|drawn| FremDraws {
        experiment: drawn.experiment,
        covariates: drawn.covariates,
        cells: drawn.cells,
    })
}

pub(crate) fn run(ctx: &Ctx<'_>, args: VpcArgs) -> Result<()> {
    let raw: Value = read_json(&args.request)?;
    let kind = raw
        .get("schema_version")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let parse = |what: &str, e: serde_json::Error| {
        anyhow!(
            "{} is not a {what} (`schema_version` {kind}): {e}",
            args.request.display()
        )
    };
    let request = match kind.as_str() {
        check::categorical::CATEGORICAL_VPC_REQUEST_SCHEMA => VpcKind::Categorical(
            serde_json::from_value(raw).map_err(|e| parse("categorical VPC request", e))?,
        ),
        check::survival::SURVIVAL_VPC_REQUEST_SCHEMA => VpcKind::Survival(
            serde_json::from_value(raw).map_err(|e| parse("Kaplan-Meier VPC request", e))?,
        ),
        check::event_process::EVENT_PROCESS_VPC_REQUEST_SCHEMA => VpcKind::EventProcess(
            serde_json::from_value(raw).map_err(|e| parse("event-process VPC request", e))?,
        ),
        check::derived::DERIVED_METRIC_VPC_REQUEST_SCHEMA
        | check::derived::DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2
        | check::derived::DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3 => VpcKind::Derived(
            serde_json::from_value(raw).map_err(|e| parse("derived-metric VPC request", e))?,
        ),
        check::state_occupancy::STATE_OCCUPANCY_VPC_REQUEST_SCHEMA => VpcKind::StateOccupancy(
            serde_json::from_value(raw).map_err(|e| parse("state-occupancy VPC request", e))?,
        ),
        _ => VpcKind::Continuous(serde_json::from_value(raw).map_err(|e| parse("VPC request", e))?),
    };
    let (package, population) = ctx.load(&args.model, &args.events)?;
    let (package, generic_ode_solver) = match &args.fit {
        Some(fit) => {
            let (package, _, execution) = fitted::apply_fit(&package, fit)?;
            let solver = ctx.the_fits_solver(args.generic_ode_solver, execution.as_ref());
            (package, solver)
        }
        None => (package, args.generic_ode_solver),
    };
    let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
    let plan = ctx.compile_checked(&package, &population)?;
    let time_unit = mantra_api::data::load_event_document(&fs::read(&args.events)?)
        .map_err(anyhow::Error::msg)?
        .document
        .units
        .map(|u| u.time);
    let simulation = read_simulation(&args.simulation)?;
    let reference_population = match &args.reference_events {
        Some(path) => Some(ctx.load(&args.model, path)?.1),
        None => None,
    };
    if args.reference_simulation.is_some() && reference_population.is_none() {
        bail!(
            "--reference-simulation simulates the reference dataset: give --reference-events too"
        );
    }
    let reference_simulation = match &args.reference_simulation {
        Some(path) => Some(read_simulation(path)?.report),
        None => None,
    };
    let policy = model::RuntimePolicy {
        generic_ode_solver,
        ..model::RuntimePolicy::default()
    };
    let _phase = ctx.progress.phase("predictive check");
    let mut label = uncertainty_label(
        &simulation.parameters,
        if args.fit.is_some() {
            "the fitted estimates"
        } else {
            "the package's own values"
        },
    );
    if let Some(frem) = &simulation.frem {
        label = format!("{label}; FREM experiment {}", frem.experiment.description());
    }
    let sources = check::VpcSources {
        plan: &plan,
        model_hash: &model_hash,
        population: &population,
        time_unit: time_unit.clone(),
        simulation: &simulation.report,
        reference: None,
        frem: simulation.frem.as_ref().map(FremDraws::context),
    };
    let request = match request {
        VpcKind::Continuous(request) => request,
        VpcKind::Categorical(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary =
                check::categorical_vpc(sources, &request).map_err(anyhow::Error::msg)?;
            if let Some(id) = simulation.bundle_id {
                summary.sources.insert("simulation_bundle".into(), id);
            }
            summary.notes.push(label);
            return ctx.write_json(&summary, args.output.as_deref());
        }
        VpcKind::Survival(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary = check::survival_vpc(sources, &request).map_err(anyhow::Error::msg)?;
            if let Some(id) = simulation.bundle_id {
                summary.sources.insert("simulation_bundle".into(), id);
            }
            summary.notes.push(label);
            return ctx.write_json(&summary, args.output.as_deref());
        }
        VpcKind::EventProcess(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary =
                check::event_process_vpc(sources, &request).map_err(anyhow::Error::msg)?;
            if let Some(id) = simulation.bundle_id {
                summary.sources.insert("simulation_bundle".into(), id);
            }
            summary.notes.push(label);
            return ctx.write_json(&summary, args.output.as_deref());
        }
        VpcKind::StateOccupancy(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary = check::state_occupancy_vpc(sources, &request, &policy)
                .map_err(anyhow::Error::msg)?;
            if let Some(id) = simulation.bundle_id {
                summary.sources.insert("simulation_bundle".into(), id);
            }
            summary.notes.push(label);
            return ctx.write_json(&summary, args.output.as_deref());
        }
        VpcKind::Derived(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary =
                check::derived_metric_vpc(sources, &request).map_err(anyhow::Error::msg)?;
            if let Some(id) = simulation.bundle_id {
                summary.sources.insert("simulation_bundle".into(), id);
            }
            summary.notes.push(label);
            return ctx.write_json(&summary, args.output.as_deref());
        }
    };
    let mut summary = check::vpc(
        check::VpcSources {
            plan: &plan,
            model_hash: &model_hash,
            population: &population,
            time_unit,
            simulation: &simulation.report,
            reference: reference_population
                .as_ref()
                .map(|population| check::Reference {
                    population,
                    simulation: reference_simulation.as_ref(),
                }),
            frem: simulation.frem.as_ref().map(FremDraws::context),
        },
        &request,
        &policy,
    )
    .map_err(anyhow::Error::msg)?;
    if let Some(id) = simulation.bundle_id {
        summary.sources.insert("simulation_bundle".into(), id);
    }
    summary.notes.push(label);
    ctx.write_json(&summary, args.output.as_deref())
}

/// What a check's simulation says of its replicates' parameters, as the check is labelled.
pub(crate) fn uncertainty_label(parameters: &SimulatedParameters, estimates: &str) -> String {
    match parameters {
        SimulatedParameters::Fixed => {
            format!("fixed-estimate check: every replicate simulates {estimates}")
        }
        SimulatedParameters::Uncertainty { qualified: true } => {
            "with parameter uncertainty: each replicate draws the parameters from a qualified uncertainty report"
                .into()
        }
        SimulatedParameters::Uncertainty { qualified: false } => {
            "with parameter uncertainty from an unqualified uncertainty report, accepted by the simulation"
                .into()
        }
        SimulatedParameters::Posterior(source) => {
            let which = match source.request.thin {
                1 => "every retained draw".to_string(),
                k => format!("one in {k} retained draws"),
            };
            format!(
                "posterior predictive check: each replicate simulates one draw of {} {} sample \
                 ({which} of each chain), {}",
                if source.qualified {
                    "a qualified"
                } else {
                    "an unqualified"
                },
                source.optimizer,
                match source.request.subjects {
                    fit::posterior_sampling::PredictiveSubjects::New => {
                        "of new subjects with the design's records"
                    }
                    fit::posterior_sampling::PredictiveSubjects::Sampled => {
                        "of the sampled subjects at their drawn effects"
                    }
                }
            )
        }
    }
}
