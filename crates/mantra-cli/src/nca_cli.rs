//! `mantra nca-check` (issue #87, `docs/nca-check.md`): an NCA predictive check's summary from
//! the observed events, a simulation of the model on them and a request. It reads artifacts and
//! runs no simulation; with `--fit` the simulation must be of the fitted model
//! (`mantra simulate --fit`), without it of the package as given.

use super::{fitted, read_json, vpc_cli, Ctx};
use anyhow::Result;
use mantra_api::predictive_check::{self as check, nca::NcaCheckRequest, nca::Provider};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

pub(crate) struct NcaArgs {
    pub model: PathBuf,
    pub events: PathBuf,
    pub fit: Option<PathBuf>,
    pub simulation: PathBuf,
    pub request: PathBuf,
    pub opnca: Option<PathBuf>,
    pub opnca_timeout: u64,
    pub output: Option<PathBuf>,
}

pub(crate) fn run(ctx: &Ctx<'_>, args: NcaArgs) -> Result<()> {
    let request: NcaCheckRequest = read_json(&args.request)?;
    let (package, population) = ctx.load(&args.model, &args.events)?;
    let package = match &args.fit {
        Some(fit) => fitted::apply_fit(&package, fit)?.0,
        None => package,
    };
    let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
    let plan = ctx.compile_checked(&package, &population)?;
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let time_unit = mantra_api::data::load_event_document(&fs::read(&args.events)?)
        .map_err(anyhow::Error::msg)?
        .document
        .units
        .map(|u| u.time);
    let simulation = vpc_cli::read_simulation(&args.simulation)?;
    let opnca = if request
        .metrics
        .iter()
        .any(|m| m.provider == Provider::Opnca)
    {
        Some(
            check::opnca::Opnca::locate(
                args.opnca.as_deref(),
                Duration::from_secs(args.opnca_timeout),
            )
            .map_err(anyhow::Error::msg)?,
        )
    } else {
        None
    };
    let _phase = ctx.progress.phase("NCA check");
    let mut summary = check::nca_check(
        check::NcaSources {
            endpoints: &endpoints,
            model_hash: &model_hash,
            population: &population,
            time_unit,
            simulation: &simulation.report,
        },
        &request,
        opnca.as_ref(),
    )
    .map_err(anyhow::Error::msg)?;
    if let Some(id) = simulation.bundle_id {
        summary.sources.insert("simulation_bundle".into(), id);
    }
    summary.notes.push(vpc_cli::uncertainty_label(
        simulation.parameter_uncertainty,
        if args.fit.is_some() {
            "the fitted estimates"
        } else {
            "the package's own values"
        },
    ));
    ctx.write_json(&summary, args.output.as_deref())
}
