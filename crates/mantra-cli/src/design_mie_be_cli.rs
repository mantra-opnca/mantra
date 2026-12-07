//! `mantra design-mie-be` (issue #237, `docs/mie-bioequivalence.md`): the prospective evaluation of
//! candidate 2x2 crossover designs for the MIE bioequivalence procedure. Every path the request
//! names (truths, design template, counterfactual template) is read beside the request.

use super::{load_events, read_json, Ctx};
use anyhow::{Context, Result};
use mantra_api::design::mie_be::{
    evaluate_design, CheckpointFile, DesignRun, MieBeDesignRequest, NoStore, OutcomeStore,
    StudyDirectory,
};
use mantra_api::model;
use std::path::Path;

pub(crate) fn run(
    ctx: &Ctx<'_>,
    policy: &model::RuntimePolicy,
    source: &Path,
    request_path: &Path,
    checkpoint: Option<&Path>,
    studies: Option<&Path>,
    output: Option<&Path>,
) -> Result<()> {
    let request: MieBeDesignRequest = read_json(request_path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let beside = request_path.parent().unwrap_or_else(|| Path::new("."));
    let analysis = model::load_model_package(&std::fs::read(source)?)
        .map_err(anyhow::Error::msg)?
        .package;
    let design_template = load_events(&beside.join(&request.design_template))?.document;
    let scenario = load_events(&beside.join(&request.analysis.scenario))?.document;
    let truths = request
        .truths
        .iter()
        .map(|truth| -> Result<_> {
            let path = beside.join(&truth.model);
            let bytes = std::fs::read(&path)
                .with_context(|| format!("truth `{}`: {}", truth.id, path.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            Ok((truth.clone(), package))
        })
        .collect::<Result<Vec<_>>>()?;
    let file;
    let store: &dyn OutcomeStore = match checkpoint {
        Some(path) => {
            // What the outcomes are computed from: the request, the analysis model and every
            // file the request names, as their bytes.
            let mut parts = vec![std::fs::read(request_path)?, std::fs::read(source)?];
            for named in [&request.design_template, &request.analysis.scenario]
                .into_iter()
                .chain(request.truths.iter().map(|truth| &truth.model))
            {
                parts.push(std::fs::read(beside.join(named))?);
            }
            let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            let fingerprint = mantra_api::interop::checkpoint::fingerprint(&parts);
            file = CheckpointFile::open_for(path, &fingerprint).map_err(anyhow::Error::msg)?;
            &file
        }
        None => &NoStore,
    };
    let directory = studies
        .map(|path| StudyDirectory::open(path, &request))
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let report = {
        let _phase = ctx.progress.phase("MIE bioequivalence design");
        evaluate_design(&DesignRun {
            analysis: &analysis,
            design_template: &design_template,
            scenario: &scenario,
            truths: &truths,
            request: &request,
            policy,
            store,
            studies: directory
                .as_ref()
                .map(|directory| directory as &dyn mantra_api::design::mie_be::StudySink),
        })
        .map_err(anyhow::Error::msg)?
    };
    ctx.write_json(&report, output)
}
