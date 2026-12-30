//! `mantra causal-er` (issue #281, `docs/causal-er.md`): the average causal exposure-response curve
//! by the discrete-time parametric g-formula. The popPK package, its fit, the events, the request
//! and the runtime policy stay separate artifacts.

use super::{fitted, load_events, read_json, Ctx};
use anyhow::{bail, Context, Result};
use mantra_api::causal_er::{self, CausalErRequest};
use mantra_api::{data, model};
use std::path::Path;

pub(crate) fn run(
    ctx: &Ctx<'_>,
    policy: &model::RuntimePolicy,
    source: &Path,
    events: &Path,
    request_path: &Path,
    fit_path: &Path,
    output: Option<&Path>,
) -> Result<()> {
    let request: CausalErRequest = read_json(request_path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let (package, population) = ctx.load(source, events)?;
    let fitted = fitted::read_fitted_for(&package, fit_path)?;
    let policy = &ctx.on_the_fits_solver(policy, fitted.fit.execution());
    let Some(fit) = fitted.fit.single_level() else {
        bail!(
            "mantra causal-er reads exposure from a single-level popPK fit; {} is a {:?} fit",
            fit_path.display(),
            fitted.fit.latent_structure()
        );
    };
    let document = load_events(events)?.document;
    // The joint route's intervention package (issue #338), named relative to the request file.
    let intervention_model = match &request.joint_model {
        Some(route) => {
            let path = request_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(&route.intervention_model);
            let bytes = std::fs::read(&path)
                .with_context(|| format!("read intervention package {}", path.display()))?;
            Some(
                model::load_model_package(&bytes)
                    .map_err(anyhow::Error::msg)?
                    .package,
            )
        }
        None => None,
    };
    let inputs = causal_er::Inputs {
        package: &package,
        fit,
        document: &document,
        population: &population,
        policy,
        events_fingerprint: data::semantic_fingerprint(&document).map_err(anyhow::Error::msg)?,
        intervention_model: intervention_model.as_ref(),
    };
    let report = {
        let _phase = ctx.progress.phase("causal exposure-response");
        causal_er::run(&inputs, &request).map_err(anyhow::Error::msg)?
    };
    ctx.write_json(&report, output)
}
