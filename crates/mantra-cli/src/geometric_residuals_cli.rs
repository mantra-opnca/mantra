//! `mantra geometric-residuals` (issue #501, `docs/geometric-residuals.md`): an endpoint's records
//! measured by their shortest distance to the predicted curve, and the opt-in minimum-distance fit.

use super::{fitted, load_events, read_json, Ctx};
use anyhow::{Context, Result};
use mantra_api::geometric_residuals::{geometric_residuals, GeometricResidualRequest, Inputs};
use mantra_api::model;
use std::path::Path;

pub(crate) fn run(
    ctx: &Ctx<'_>,
    policy: &model::RuntimePolicy,
    source: &Path,
    events: &Path,
    request: &Path,
    fit: Option<&Path>,
    output: Option<&Path>,
) -> Result<()> {
    let request: GeometricResidualRequest = read_json(request)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let (package, population) = ctx.load(source, events)?;
    let package = match fit {
        Some(fit) => fitted::apply_fit(&package, fit)?.0,
        None => package,
    };
    let plan = ctx.compile_checked(&package, &population)?;
    let units = load_events(events)?.document.units.context(
        "the events declare no units, so the time scale cannot be read against their times",
    )?;
    let report = {
        let _phase = ctx.progress.phase("Geometric residuals");
        geometric_residuals(&Inputs {
            package: &package,
            plan: &plan,
            population: &population,
            units: &units,
            request: &request,
            policy,
        })
        .map_err(anyhow::Error::msg)?
    };
    ctx.progress
        .failures("failed_geometric_residuals", report.failures.len());
    ctx.write_json(&report, output)
}
