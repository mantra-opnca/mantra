//! A posterior sample read for its draws, and a support distribution read for its support (issue
//! #304): `mantra simulate --posterior-sample` and `--support-distribution`. One reader of a
//! `mantra fit` bundle (verified, its package checked against the one given) and of a stage result
//! file; a sample's draws are inline or in the artifact beside it, read only under the digest the
//! result records.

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

/// A stage result read from a `mantra fit` bundle or a file, with where it came from.
struct ReadStage {
    stage: fit::stage::StageResult,
    bytes: Vec<u8>,
    stage_path: PathBuf,
    /// A bundle's posterior-draws artifact, where it has one.
    draws_path: Option<PathBuf>,
    bundle_id: Option<String>,
}

/// The stage result at `path`: a `mantra fit` run bundle, or a stage result file. A bundle
/// recorded from another package than `source` is refused by name, where one is given; `what`
/// names what is read.
fn read_stage(source: Option<&ModelPackage>, path: &Path, what: &str) -> Result<ReadStage> {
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
                "the bundle {} records a failed run: it has no {what}",
                manifest.bundle_id
            );
        }
        if let Some(source) = source {
            let package = mantra_api::model::load_model_package(
                &fs::read(path.join(&manifest.model.path)).context("read the bundle's model")?,
            )
            .map_err(anyhow::Error::msg)?
            .package;
            let recorded = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let given = source.semantic_hash().map_err(anyhow::Error::msg)?;
            if recorded != given {
                bail!(
                    "the {what} in {} was made for a package with semantic hash {recorded}, not \
                     the given package ({given}): it is of another model",
                    path.display()
                );
            }
        }
        let find = |kind: &str| manifest.artifacts.iter().find(|a| a.kind == kind);
        let Some(stage) = find(bundle::FIT_STAGE_RESULT_KIND) else {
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
    Ok(ReadStage {
        stage,
        bytes,
        stage_path,
        draws_path,
        bundle_id,
    })
}

/// The posterior sample at `path`: a `mantra fit` run bundle, or a stage result file.
pub(crate) fn read_posterior_sample(source: &ModelPackage, path: &Path) -> Result<ReadSample> {
    sample_at(Some(source), path)
}

/// [`read_posterior_sample`] for a reader of the draws alone, which is given no model (`plot
/// posterior-trace`): the bundle and the draws' digest are checked the same.
pub(crate) fn read_posterior_draws(path: &Path) -> Result<ReadSample> {
    sample_at(None, path)
}

/// The sample of a `mantra qsp posterior` result, where `path` is one.
fn read_qsp_sample(path: &Path) -> Result<Option<(fit::PosteriorSampleResult, Vec<u8>)>> {
    #[derive(serde::Deserialize)]
    struct Versioned {
        schema_version: Option<String>,
    }
    if path.is_dir() {
        return Ok(None);
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let versioned: Option<Versioned> = serde_json::from_slice(&bytes).ok();
    if versioned.and_then(|v| v.schema_version).as_deref()
        != Some(mantra_api::qsp::posterior::QSP_POSTERIOR_RESULT_SCHEMA)
    {
        return Ok(None);
    }
    let result: mantra_api::qsp::posterior::QspPosteriorResult = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse {} as a QSP posterior result", path.display()))?;
    Ok(Some((result.sample, bytes)))
}

fn sample_at(source: Option<&ModelPackage>, path: &Path) -> Result<ReadSample> {
    if let Some((sample, bytes)) = read_qsp_sample(path)? {
        if source.is_some() {
            bail!(
                "{} is a sample of {}, a protocol's calibration with no population behind it; \
                 this reader takes a population model's posterior sample (`mantra fit --optimizer \
                 nuts` or `metropolis-gibbs`)",
                path.display(),
                sample.objective_name
            );
        }
        return with_draws(sample, &bytes, path, None, None);
    }
    let ReadStage {
        stage,
        bytes,
        stage_path,
        draws_path,
        bundle_id,
    } = read_stage(source, path, "posterior sample")?;
    let fit::stage::StagePayload::PosteriorSample(sample) = stage.payload else {
        bail!(
            "{} is a {} stage result, not a posterior sample (`mantra fit --optimizer nuts` or \
             `metropolis-gibbs`, issue #304)",
            stage_path.display(),
            stage.header.objective_name
        );
    };
    with_draws(*sample, &bytes, &stage_path, draws_path, bundle_id)
}

/// `sample` with its draws, its own or the artifact's, under the digest it records.
fn with_draws(
    sample: fit::PosteriorSampleResult,
    bytes: &[u8],
    stage_path: &Path,
    draws_path: Option<PathBuf>,
    bundle_id: Option<String>,
) -> Result<ReadSample> {
    let text = match (&sample.draws, draws_path) {
        (Some(_), _) => None,
        (None, Some(path)) => Some(fs::read_to_string(&path)?),
        (None, None) => {
            let path = beside(stage_path, &sample.draws_artifact.filename).with_context(|| {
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
        digest: mantra_api::plot::bytes_digest(bytes),
        bundle_id,
    })
}

/// A support distribution and where it came from.
pub(crate) struct ReadSupport {
    pub fit: fit::SupportDistributionResult,
    pub digest: String,
    pub bundle_id: Option<String>,
}

/// The support distribution at `path`: a `mantra fit --optimizer npag` run bundle, or a stage
/// result file.
pub(crate) fn read_support_distribution(source: &ModelPackage, path: &Path) -> Result<ReadSupport> {
    let read = read_stage(Some(source), path, "support distribution")?;
    let fit::stage::StagePayload::SupportDistribution(fit) = read.stage.payload else {
        bail!(
            "{} is a {} stage result, not a support distribution (`mantra fit --optimizer npag`, \
             issue #304)",
            read.stage_path.display(),
            read.stage.header.objective_name
        );
    };
    Ok(ReadSupport {
        fit: *fit,
        digest: mantra_api::plot::bytes_digest(&read.bytes),
        bundle_id: read.bundle_id,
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
