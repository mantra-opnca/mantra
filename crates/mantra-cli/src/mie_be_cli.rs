//! `mantra mie-be` (issue #237, `docs/mie-bioequivalence.md`): the model-integrated-evidence
//! bioequivalence analysis of one observed 2x2 crossover. The analysis package, its fit, the
//! uncertainty report, the counterfactual template, the request and the runtime policy stay
//! separate artifacts; the report names each.

use super::{fitted, load_events, read_json, Ctx};
use anyhow::{bail, Result};
use mantra_api::evidence::mie_be::{self, MieBeRequest};
use mantra_api::{fit, model};
use std::path::Path;

/// Where the uncertainty draws come from.
pub(crate) enum UncertaintyInput<'a> {
    /// The fit's own recorded report.
    Recorded,
    /// A report of the fit's structure written by `mantra uncertainty`.
    Report(&'a Path),
    /// A `mantra sir` report.
    Sir(&'a Path),
}

/// The fit with `path`'s report in place of its recorded one.
fn with_report(mut any: fit::AnyFitResult, path: &Path) -> Result<fit::AnyFitResult> {
    match &mut any {
        fit::AnyFitResult::SingleLevel(result) => result.uncertainty = Some(read_json(path)?),
        fit::AnyFitResult::Occasion(result) => result.uncertainty = Some(read_json(path)?),
        fit::AnyFitResult::Group(result) => result.uncertainty = Some(read_json(path)?),
        fit::AnyFitResult::GroupChain(result) => result.uncertainty = Some(read_json(path)?),
        fit::AnyFitResult::GroupOccasion(result) => result.uncertainty = Some(read_json(path)?),
        fit::AnyFitResult::SegmentedOccasion(_) => anyhow::bail!(
            "mie-be does not read a segmented occasion-level fit (issue #293): no uncertainty \
             ensemble is derived for it"
        ),
    }
    Ok(any)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ctx: &Ctx<'_>,
    policy: &model::RuntimePolicy,
    source: &Path,
    events: &Path,
    request_path: &Path,
    fit_path: &Path,
    scenario_path: &Path,
    uncertainty: UncertaintyInput<'_>,
    output: Option<&Path>,
) -> Result<()> {
    let request: MieBeRequest = read_json(request_path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let (package, study) = ctx.load(source, events)?;
    let fitted = fitted::read_fitted_for(&package, fit_path)?;
    let policy = &ctx.on_the_fits_solver(policy, fitted.fit.execution());
    let scenario = load_events(scenario_path)?.document;
    let sir;
    let (fit, source) = match uncertainty {
        UncertaintyInput::Recorded => (fitted.fit, fit::UncertaintySource::Recorded),
        UncertaintyInput::Report(path) => (
            with_report(fitted.fit, path)?,
            fit::UncertaintySource::Recorded,
        ),
        UncertaintyInput::Sir(path) => {
            sir = read_json::<fit::AnySirReport>(path)?;
            (fitted.fit, fit::UncertaintySource::Sir(&sir))
        }
    };
    if !fit.has_uncertainty() && matches!(source, fit::UncertaintySource::Recorded) {
        bail!(
            "{} records no uncertainty report; give one with --parameter-uncertainty-report or \
             --sir-report",
            fit_path.display()
        );
    }
    let ensemble = fit::UncertaintyEnsemble::from_fit(
        &package,
        &fit,
        &study,
        source,
        request.allow_unqualified_uncertainty,
    )
    .map_err(anyhow::Error::msg)?;
    let report = {
        let _phase = ctx.progress.phase("MIE bioequivalence");
        mie_be::analyse(&mie_be::MieBeInputs {
            package: &package,
            study: &study,
            fit: &fit,
            ensemble: &ensemble,
            scenario: &scenario,
            request: &request,
            policy,
        })
        .map_err(anyhow::Error::msg)?
    };
    ctx.progress.failures(
        "failed_parameter_draws",
        report.denominators.draws_without_plan,
    );
    ctx.write_json(&report, output)
}
