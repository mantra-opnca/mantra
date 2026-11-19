//! A posterior sample read for its draws (issue #304): `mantra simulate --posterior-sample`. One
//! reader of a `mantra fit` bundle of `nuts` or `metropolis-gibbs` (verified, its package checked
//! against the one given) and of a stage result file, whose draws are inline or in the artifact
//! beside it; the draws are read only under the digest the result records.

use anyhow::{bail, Context, Result};
use mantra_api::fit;
use mantra_api::fit::posterior_sampling::PosteriorDraw;
use mantra_api::interop::bundle::{self, RunBundleStatus};
use mantra_api::model::ModelPackage;
use std::fs;
use std::path::{Path, PathBuf};

/// A posterior sample and its verified draws, with where they came from.
pub(crate) struct ReadSample {
    pub sample: fit::PosteriorSampleResult,
    pub draws: Vec<PosteriorDraw>,
    /// The digest of the stage result's bytes.
    pub digest: String,
    pub bundle_id: Option<String>,
}

/// The posterior sample at `path`: a `mantra fit` run bundle, or a stage result file. A bundle
/// recorded from another package than `source` is refused by name.
pub(crate) fn read_posterior_sample(source: &ModelPackage, path: &Path) -> Result<ReadSample> {
    let (stage_path, draws_path, bundle_id) = if path.is_dir() {
        let report = bundle::verify_run_bundle(path).map_err(anyhow::Error::msg)?;
        if !report.valid {
            bail!(
                "{} is not a valid run bundle: {}",
                path.display(),
                report.errors.join("; ")
            );
        }
        let manifest: bundle::RunBundleManifest = serde_json::from_slice(
            &fs::read(path.join("manifest.json")).context("read the bundle's manifest")?,
        )
        .context("parse the bundle's manifest")?;
        if manifest.status == RunBundleStatus::Failed {
            bail!(
                "the bundle {} records a failed run: it has no posterior draws",
                manifest.bundle_id
            );
        }
        let package = mantra_api::model::load_model_package(
            &fs::read(path.join(&manifest.model.path)).context("read the bundle's model")?,
        )
        .map_err(anyhow::Error::msg)?
        .package;
        let recorded = package.semantic_hash().map_err(anyhow::Error::msg)?;
        let given = source.semantic_hash().map_err(anyhow::Error::msg)?;
        if recorded != given {
            bail!(
                "the posterior sample in {} was drawn for a package with semantic hash \
                 {recorded}, not the given package ({given}): its draws are of another model",
                path.display()
            );
        }
        let find = |kind: &str| manifest.artifacts.iter().find(|a| a.kind == kind);
        let Some(stage) = find("fit_stage_result") else {
            bail!(
                "the bundle {} holds no stage result (a `mantra fit` bundle does); for a \
                 pipeline's stage give its file, `stage-<id>.json`, which its draws artifact sits \
                 beside",
                path.display()
            );
        };
        (
            path.join(&stage.path),
            find("posterior_draws").map(|a| path.join(&a.path)),
            Some(manifest.bundle_id.clone()),
        )
    } else {
        (path.to_path_buf(), None, None)
    };
    let bytes = fs::read(&stage_path).with_context(|| format!("read {}", stage_path.display()))?;
    let stage: fit::stage::StageResult = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse {} as a stage result", stage_path.display()))?;
    let stage = stage.verified().map_err(anyhow::Error::msg)?;
    let fit::stage::StagePayload::PosteriorSample(sample) = stage.payload else {
        bail!(
            "{} is a {} stage result, not a posterior sample (`mantra fit --optimizer nuts` or \
             `metropolis-gibbs`, issue #304)",
            stage_path.display(),
            stage.header.objective_name
        );
    };
    let sample = *sample;
    let text = match (&sample.draws, draws_path) {
        (Some(_), _) => None,
        (None, Some(path)) => Some(fs::read_to_string(&path)?),
        (None, None) => {
            let path = beside(&stage_path, &sample.draws_artifact.filename).with_context(|| {
                format!(
                    "the posterior sample in {} moved its draws to their artifact, and none is \
                     beside it",
                    stage_path.display()
                )
            })?;
            Some(fs::read_to_string(&path)?)
        }
    };
    let draws = sample
        .verified_draws(text.as_deref())
        .map_err(anyhow::Error::msg)?;
    Ok(ReadSample {
        sample,
        draws,
        digest: mantra_api::plot::bytes_digest(&bytes),
        bundle_id,
    })
}

/// The draws artifact beside a stage result: a pipeline's `stage-<id>-posterior-draws.ndjson` for
/// `stage-<id>.json`, else the file the result names.
fn beside(stage: &Path, filename: &str) -> Option<PathBuf> {
    let dir = stage.parent().unwrap_or(Path::new("."));
    let stem = stage.file_stem()?.to_str()?;
    [
        dir.join(format!("{stem}-posterior-draws.ndjson")),
        dir.join(filename),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}
