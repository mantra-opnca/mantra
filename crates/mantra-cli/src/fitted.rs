//! A fit's estimates applied to the package they were fitted from (issue #87): one reader of a
//! fit result or a fit's verified run bundle, and one place that puts the fitted scientific model
//! into a package. `simulate --fit`, `vpc`, the FREM commands and the readers of `--fit-result`
//! go through it.

use anyhow::{bail, Context, Result};
use mantra_api::engine::simulate::FittedEstimates;
use mantra_api::fit::AnyFitResult;
use mantra_api::interop::bundle::{self, RunBundleStatus};
use mantra_api::model::{ModelPackage, ScientificModel};
use mantra_api::types::ExecutionProvenance;
use std::fs;
use std::path::Path;

/// A fit read for its estimates, with where they came from.
pub(crate) struct Fitted {
    pub fit: AnyFitResult,
    pub record: FittedEstimates,
    /// The semantic hash of the package the fit started from, where a bundle records it.
    pub source_model_hash: Option<String>,
}

/// The package `source` with the fitted scientific model of `model`.
pub(crate) fn with_fitted_model(source: &ModelPackage, model: &ScientificModel) -> ModelPackage {
    let mut package = source.clone();
    package.scientific_model = model.clone();
    package
}

/// A fit's verified run bundle (issue #339): its manifest, the manifest's bytes, and the one
/// artifact that holds its result (`bundle::the_fit_artifact`: a `fit_estimates` or a
/// `fit_stage_result`, never a pick among several).
pub(crate) struct FitBundle {
    pub manifest: bundle::RunBundleManifest,
    pub manifest_bytes: Vec<u8>,
    pub artifact: bundle::BundleArtifactEntry,
}

/// Verifies the bundle at `dir`, refuses a failed run, and finds its one fit artifact. Every
/// command that reads a fit from a bundle (`--fit`, `prior from-fit`) reads it here.
pub(crate) fn read_fit_bundle(dir: &Path) -> Result<FitBundle> {
    let report = bundle::verify_run_bundle(dir).map_err(anyhow::Error::msg)?;
    if !report.valid {
        bail!(
            "{} is not a valid run bundle: {}",
            dir.display(),
            report.errors.join("; ")
        );
    }
    let manifest_bytes =
        fs::read(dir.join("manifest.json")).context("read the bundle's manifest")?;
    let manifest: bundle::RunBundleManifest =
        serde_json::from_slice(&manifest_bytes).context("parse the bundle's manifest")?;
    if manifest.status == RunBundleStatus::Failed {
        bail!(
            "the fit bundle {} records a failed run: it has no estimates to apply",
            manifest.bundle_id
        );
    }
    let artifact = bundle::the_fit_artifact(&manifest.artifacts, |a| &a.kind, |a| &a.path)
        .map_err(|why| anyhow::anyhow!("the bundle {} holds {why}", dir.display()))?
        .clone();
    Ok(FitBundle {
        manifest,
        manifest_bytes,
        artifact,
    })
}

/// Reads a fit from `path`: a fit result file, or a fit's run bundle (verified, refused when the
/// fit failed), whose one fit artifact is read. A stage that is not a marginal fit is refused by
/// its objective's name.
pub(crate) fn read_fitted(path: &Path) -> Result<Fitted> {
    if !path.is_dir() {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        return Ok(with_objective(Fitted {
            fit: super::read_any_fit_result(path)?,
            record: FittedEstimates {
                digest: mantra_api::plot::bytes_digest(&bytes),
                bundle_id: None,
                objective: None,
            },
            source_model_hash: None,
        }));
    }
    let FitBundle {
        manifest, artifact, ..
    } = read_fit_bundle(path)?;
    let file = path.join(&artifact.path);
    let bytes = fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let package = mantra_api::model::load_model_package(
        &fs::read(path.join(&manifest.model.path)).context("read the bundle's model")?,
    )
    .map_err(anyhow::Error::msg)?
    .package;
    Ok(with_objective(Fitted {
        fit: super::read_any_fit_result(&file)?,
        record: FittedEstimates {
            digest: mantra_api::plot::bytes_digest(&bytes),
            bundle_id: Some(manifest.bundle_id.clone()),
            objective: None,
        },
        source_model_hash: Some(package.semantic_hash().map_err(anyhow::Error::msg)?),
    }))
}

fn with_objective(mut fitted: Fitted) -> Fitted {
    fitted.record.objective = Some(fitted.fit.objective_name());
    fitted
}

/// `source` with the estimates of the fit at `path`, the record of them, and how the fit was
/// executed (its solver, `Ctx::the_fits_solver`). A fit from a bundle
/// whose package is not `source` is refused by name: its estimates are of another model.
pub(crate) fn apply_fit(
    source: &ModelPackage,
    path: &Path,
) -> Result<(ModelPackage, FittedEstimates, Option<ExecutionProvenance>)> {
    let fitted = read_fitted_for(source, path)?;
    Ok((
        with_fitted_model(source, fitted.fit.model()),
        fitted.record,
        fitted.fit.execution().cloned(),
    ))
}

/// The fit at `path`, refused by name when a bundle records that it was fitted from a package
/// other than `source`: its estimates are of another model.
pub(crate) fn read_fitted_for(source: &ModelPackage, path: &Path) -> Result<Fitted> {
    let fitted = read_fitted(path)?;
    if let Some(hash) = &fitted.source_model_hash {
        let given = source.semantic_hash().map_err(anyhow::Error::msg)?;
        if &given != hash {
            bail!(
                "the fit in {} was fitted from a package with semantic hash {hash}, not the given \
                 package ({given}): its estimates are of another model",
                path.display()
            );
        }
    }
    Ok(fitted)
}
