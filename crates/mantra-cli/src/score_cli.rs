//! `mantra score` (issue #422, docs/composite-scores.md): a composite score's assessments, observed
//! or in a simulation's replicates, scored by a `mantra.score-definition/v1alpha1`.

use super::{fitted, read_json, Ctx};
use crate::vpc_cli::{read_simulation, SimulatedParameters};
use anyhow::{anyhow, bail, Result};
use mantra_api::engine::composite_score::{
    score_events, score_simulation, CompositeScoreReport, ScoreBudget,
};
use mantra_api::model::score_definition::ScoreDefinition;
use std::path::Path;

pub(crate) struct ScoreArgs<'a> {
    pub model: &'a Path,
    pub events: &'a Path,
    pub definition: &'a Path,
    pub fit: Option<&'a Path>,
    pub simulation: Option<&'a Path>,
    pub enumeration_limit: Option<u64>,
}

pub(crate) fn run(ctx: &Ctx, args: ScoreArgs) -> Result<CompositeScoreReport> {
    let definition: ScoreDefinition = read_json(args.definition)?;
    let (package, population) = ctx.load(args.model, args.events)?;
    let package = match args.fit {
        Some(fit) => fitted::apply_fit(&package, fit)?.0,
        None => package,
    };
    let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
    let plan = ctx.compile_checked(&package, &population)?;
    let score = definition
        .compile(&plan)
        .map_err(|e| anyhow!("score `{}`: {e}", definition.id.0))?;
    let mut budget = ScoreBudget::default();
    if let Some(limit) = args.enumeration_limit {
        if limit == 0 {
            bail!("--enumeration-limit: a positive number of joint outcomes");
        }
        budget.enumeration_limit = limit;
    }
    let _phase = ctx.progress.phase("evaluation");
    let Some(path) = args.simulation else {
        return score_events(
            &plan,
            &score,
            &population,
            &package.scientific_model.id.0,
            &model_hash,
        )
        .map_err(anyhow::Error::msg);
    };
    let simulation = read_simulation(path)?;
    if simulation.report.model_hash != model_hash {
        bail!(
            "the simulation is of the model with semantic hash {}, not this one ({model_hash}): \
             score a simulation of the same model (with --fit when it was simulated at a fit)",
            simulation.report.model_hash
        );
    }
    let refusal = match (&simulation.parameters, &simulation.frem) {
        (_, Some(_)) => Some(
            "a FREM simulation: its replicates' effects are drawn with the modelled covariates, \
             which the record laws here do not condition on",
        ),
        (SimulatedParameters::Fixed, None) => None,
        (SimulatedParameters::Uncertainty { .. }, None) => Some(
            "a simulation with parameter uncertainty: each replicate's parameters are its own \
             draw, not the model's",
        ),
        (SimulatedParameters::Posterior(_), None) => Some(
            "a posterior predictive simulation: each replicate's parameters are a posterior \
             draw, not the model's",
        ),
    };
    score_simulation(&plan, &score, &simulation.report, budget, refusal).map_err(anyhow::Error::msg)
}
