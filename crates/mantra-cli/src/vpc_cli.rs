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

/// The four VPC requests, told apart by their `schema_version`.
enum VpcKind {
    Continuous(VpcRequest),
    Categorical(check::categorical::CategoricalVpcRequest),
    Survival(check::survival::SurvivalVpcRequest),
    Derived(check::derived::DerivedMetricVpcRequest),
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

/// A simulation read for a check, and what it says of parameter uncertainty.
pub(crate) struct ReadSimulation {
    pub report: SimulationReport,
    /// `Some(qualified)` where the replicates draw the parameters from an uncertainty report.
    pub parameter_uncertainty: Option<bool>,
    pub bundle_id: Option<String>,
}

const SIMULATION_KINDS: [&str; 3] = [
    "simulation_report",
    "parameter_uncertainty_simulation_report",
    "occasion_parameter_uncertainty_simulation_report",
];

/// A simulation report, a simulation with parameter uncertainty, or a run bundle of either.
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
    // A simulation with parameter uncertainty wraps the simulation report with its source.
    if value.get("simulation").is_some() && value.get("source").is_some() {
        let wrapped: fit::UncertaintySimulationReport = serde_json::from_value(value)
            .with_context(|| {
                format!(
                    "parse {} as a simulation with parameter uncertainty",
                    path.display()
                )
            })?;
        return Ok(ReadSimulation {
            parameter_uncertainty: Some(wrapped.source.qualified),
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
    Ok(ReadSimulation {
        report: serde_json::from_value(value)
            .with_context(|| format!("parse {} as a simulation report", path.display()))?,
        parameter_uncertainty: None,
        bundle_id,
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
        check::derived::DERIVED_METRIC_VPC_REQUEST_SCHEMA => VpcKind::Derived(
            serde_json::from_value(raw).map_err(|e| parse("derived-metric VPC request", e))?,
        ),
        _ => VpcKind::Continuous(serde_json::from_value(raw).map_err(|e| parse("VPC request", e))?),
    };
    let (package, population) = ctx.load(&args.model, &args.events)?;
    let package = match &args.fit {
        Some(fit) => fitted::apply_fit(&package, fit)?.0,
        None => package,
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
        generic_ode_solver: args.generic_ode_solver,
        ..model::RuntimePolicy::default()
    };
    let _phase = ctx.progress.phase("predictive check");
    let label = uncertainty_label(
        simulation.parameter_uncertainty,
        if args.fit.is_some() {
            "the fitted estimates"
        } else {
            "the package's own values"
        },
    );
    let sources = check::VpcSources {
        plan: &plan,
        model_hash: &model_hash,
        population: &population,
        time_unit: time_unit.clone(),
        simulation: &simulation.report,
        reference: None,
    };
    let request = match request {
        VpcKind::Continuous(request) => request,
        VpcKind::Categorical(request) => {
            if reference_population.is_some() {
                bail!("a reference dataset corrects a continuous VPC only");
            }
            let mut summary =
                check::categorical_vpc(sources, &request, &policy).map_err(anyhow::Error::msg)?;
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
            let mut summary =
                check::survival_vpc(sources, &request, &policy).map_err(anyhow::Error::msg)?;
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
            let mut summary = check::derived_metric_vpc(sources, &request, &policy)
                .map_err(anyhow::Error::msg)?;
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
        },
        &request,
        &policy,
    )
    .map_err(anyhow::Error::msg)?;
    if let Some(id) = simulation.bundle_id {
        summary.sources.insert("simulation_bundle".into(), id);
    }
    summary.notes.push(uncertainty_label(
        simulation.parameter_uncertainty,
        "the fitted estimates",
    ));
    ctx.write_json(&summary, args.output.as_deref())
}

/// What a check's simulation says of parameter uncertainty, as the check is labelled.
pub(crate) fn uncertainty_label(parameter_uncertainty: Option<bool>, estimates: &str) -> String {
    match parameter_uncertainty {
        None => format!("fixed-estimate check: every replicate simulates {estimates}"),
        Some(true) => {
            "with parameter uncertainty: each replicate draws the parameters from a qualified uncertainty report"
                .into()
        }
        Some(false) => {
            "with parameter uncertainty from an unqualified uncertainty report, accepted by the simulation"
                .into()
        }
    }
}
