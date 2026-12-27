//! `mantra average-models` (issue #322, `docs/model-averaging.md`): one target answered by a
//! frozen set of fitted models and combined under declared weights. The request names each
//! candidate's files beside itself; the events and the runtime policy are the command's.

use super::{fitted, load_events, read_json, Ctx};
use anyhow::{bail, Context, Result};
use mantra_api::averaging::{
    self, report::ReplicateReport, request::FileRef, request::TargetSpec, request::WeightSpec,
    Candidate, Inputs, ModelAveragingRequest, Resolved,
};
use mantra_api::interop::checkpoint::{fingerprint, Checkpoint};
use mantra_api::model;
use std::path::{Path, PathBuf};

/// `file` beside the request, held to its declared digest: a file's own, a run bundle's
/// `manifest.json`.
fn resolved(base: &Path, file: &FileRef) -> Result<PathBuf> {
    let path = base.join(&file.path);
    if let Some(declared) = &file.sha256 {
        let read = if path.is_dir() {
            path.join("manifest.json")
        } else {
            path.clone()
        };
        let bytes = std::fs::read(&read).with_context(|| format!("read {}", read.display()))?;
        let found = mantra_api::plot::bytes_digest(&bytes);
        let bare = |digest: &str| digest.trim_start_matches("sha256:").to_ascii_lowercase();
        if bare(&found) != bare(declared) {
            bail!(
                "{} has sha256 {found}, not the {declared} the request declares",
                read.display()
            );
        }
    }
    Ok(path)
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    policy: &model::RuntimePolicy,
    events_path: &Path,
    request_path: &Path,
    dry_run: bool,
    checkpoint: Option<&Path>,
    output: Option<&Path>,
) -> Result<()> {
    let request: ModelAveragingRequest = read_json(request_path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let base = request_path.parent().unwrap_or(Path::new("."));
    let events = load_events(events_path)?.document;
    let mut candidates = Vec::with_capacity(request.candidates.len());
    for spec in &request.candidates {
        let read = || -> Result<Candidate> {
            let path = resolved(base, &spec.model)?;
            let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let fit = match &spec.fit {
                Some(fit) => Some(fitted::read_fitted_for(&package, &resolved(base, fit)?)?.fit),
                None => None,
            };
            let events = match &spec.events {
                Some(events) => Some(load_events(&resolved(base, events)?)?.document),
                None => None,
            };
            Ok(Candidate {
                package,
                fit,
                events,
            })
        };
        candidates.push(read().with_context(|| format!("candidate `{}`", spec.id))?);
    }
    let target = match &request.target {
        TargetSpec::DerivedMetric(target) => Resolved::DerivedMetric {
            template: load_events(&resolved(base, &target.template)?)?.document,
        },
        TargetSpec::MieBioequivalence { request, template } => Resolved::MieBioequivalence {
            request: Box::new(read_json(&resolved(base, request)?)?),
            template: load_events(&resolved(base, template)?)?.document,
        },
    };
    let store = match checkpoint {
        None => None,
        Some(_) if !matches!(request.weights, WeightSpec::BootstrapSelection(_)) => bail!(
            "--checkpoint keeps finished bootstrap replicates, and the request's weights are {}",
            request.weights.name()
        ),
        Some(path) => {
            // What a replicate depends on: the request, every file it names, the events and the
            // numerical policy. The thread count changes no bit and is left out.
            let policy = model::RuntimePolicy {
                num_threads: None,
                ..policy.clone()
            };
            let mut parts = vec![
                serde_json::to_vec(&request)?,
                serde_json::to_vec(&policy)?,
                std::fs::read(events_path)?,
            ];
            for file in request.files() {
                let file = base.join(&file.path);
                let read = if file.is_dir() {
                    file.join("manifest.json")
                } else {
                    file
                };
                parts.push(std::fs::read(&read).with_context(|| read.display().to_string())?);
            }
            let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            Some(
                Checkpoint::<ReplicateReport>::open(path, Some(&fingerprint(&parts)), |one| {
                    one.replicate.to_string()
                })
                .map_err(anyhow::Error::msg)?,
            )
        }
    };
    let inputs = Inputs {
        request: &request,
        candidates: &candidates,
        events: &events,
        target: &target,
        policy,
        checkpoint: store.as_ref(),
    };
    let report = {
        let _phase = ctx.progress.phase("Model averaging");
        if dry_run {
            averaging::inspect(&inputs)
        } else {
            averaging::average_models(&inputs)
        }
        .map_err(anyhow::Error::msg)?
    };
    ctx.progress.failures(
        "failed_candidates",
        report
            .candidates
            .iter()
            .filter(|candidate| !candidate.ineligible_because.is_empty())
            .count(),
    );
    ctx.write_json(&report, output)
}
