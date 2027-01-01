//! `mantra model expand` and `--model-source` (issue #19, `docs/model-macros.md`): a model source
//! expanded into an ordinary package, and a run bundle that carries the source its model came
//! from. No other command runs a macro, and none reads one while it computes.

use super::{Command, Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::bundle::RunBundleBuilder;
use mantra_api::jobs::write_file_atomically;
use mantra_macros::{expand as expand_source, AuthoredFile, LoadedSource};
use std::path::{Path, PathBuf};

/// Where a bundle keeps the source document, its base model and its modules: at the paths the
/// source names them by, so `mantra model expand` reads them there.
const AUTHORING_DIR: &str = "authoring";
const EXPANSION_FILE: &str = "model-expansion.json";

/// `--model-source`, on every command that reads one MODEL and writes `--bundle`.
#[derive(Debug, Clone, Default, clap::Args)]
pub(super) struct ModelSourceArgs {
    /// The model source MODEL was expanded from (issue #19, `docs/model-macros.md`): the bundle
    /// then carries the source, its base model, its modules and the expansion report. The source
    /// is expanded again first and refused unless it gives MODEL's semantic hash. It changes no
    /// result, and is refused without `--bundle`.
    #[arg(long, value_name = "SOURCE")]
    model_source: Option<PathBuf>,
}

/// The source of the model a run reads, checked against that model before the run's work.
pub(super) struct ModelSourceFiles {
    files: Vec<AuthoredFile>,
    report: Vec<u8>,
}

impl ModelSourceFiles {
    /// The source `command` names, expanded, and refused unless its model is the command's by
    /// semantic hash. The run writes a bundle with `--bundle`, or as a project's run record
    /// (`recorded`).
    pub(super) fn for_command(command: &Command, recorded: bool) -> Result<Option<Self>> {
        let Some((model, bundle, source)) = command.model_source() else {
            return Ok(None);
        };
        if bundle.is_none() && !recorded {
            bail!("--model-source goes into the run's bundle, and this run writes none: add `--bundle DIR`")
        }
        let loaded = LoadedSource::load(source).map_err(|e| anyhow!("--model-source: {e}"))?;
        let expansion = expand_source(&loaded)
            .map_err(|e| anyhow!("--model-source {}: {e}", source.display()))?;
        let bytes = std::fs::read(model).with_context(|| format!("read {}", model.display()))?;
        let hash = mantra_api::model::load_model_package(&bytes)
            .and_then(|loaded| loaded.package.semantic_hash())
            .map_err(|e| anyhow!("{}: {e}", model.display()))?;
        if hash != expansion.report.model.semantic_hash {
            bail!(
                "--model-source {} expands to a model of semantic hash {}, and {} is {hash}: it is not that source's model",
                source.display(),
                expansion.report.model.semantic_hash,
                model.display()
            );
        }
        Ok(Some(Self {
            files: loaded.files(),
            report: serde_json::to_vec_pretty(&expansion.report)?,
        }))
    }

    pub(super) fn attach(&self, builder: RunBundleBuilder) -> RunBundleBuilder {
        self.files
            .iter()
            .fold(builder, |builder, file| {
                let name = match file.kind {
                    "module" => format!("module:{}", file.path),
                    kind => kind.to_string(),
                };
                builder.with_artifact(
                    name,
                    format!("{AUTHORING_DIR}/{}", file.path),
                    file.kind,
                    file.bytes.clone(),
                )
            })
            .with_artifact(
                "model_expansion",
                EXPANSION_FILE,
                "model_expansion",
                self.report.clone(),
            )
    }
}

impl Command {
    /// The MODEL, the bundle and the `--model-source` of a command given one.
    #[rustfmt::skip]
    fn model_source(&self) -> Option<(&Path, Option<&Path>, &Path)> {
        let (model, bundle, args): (&PathBuf, &Option<PathBuf>, &ModelSourceArgs) = match self {
            Command::Simulate { model, bundle, model_source, .. }
            | Command::Metrics { model, bundle, model_source, .. }
            | Command::DesignSampling { model, bundle, model_source, .. }
            | Command::Explore { model, bundle, model_source, .. }
            | Command::EvaluatePopulation { model, bundle, model_source, .. }
            | Command::Diagnostics { model, bundle, model_source, .. }
            | Command::Classify { model, bundle, model_source, .. }
            | Command::Uncertainty { model, bundle, model_source, .. }
            | Command::Sir { model, bundle, model_source, .. }
            | Command::FitPipeline { model, bundle, model_source, .. }
            | Command::ScreenModels { model, bundle, model_source, .. }
            | Command::ScreenCovariates { model, bundle, model_source, .. }
            | Command::SearchCovariates { model, bundle, model_source, .. } => (model, bundle, model_source),
            Command::Fit { model, args, .. } => (model, &args.bundle, &args.model_source),
            _ => return None,
        };
        let source = args.model_source.as_deref()?;
        Some((model, bundle.as_deref(), source))
    }
}

/// `mantra model expand`: the package at `output`, the report on stdout and at `report`.
pub(super) fn expand(
    ctx: &Ctx<'_>,
    source: &Path,
    output: &Path,
    report: Option<&Path>,
) -> Result<Exit> {
    let loaded = LoadedSource::load(source).map_err(anyhow::Error::msg)?;
    let expansion = expand_source(&loaded).map_err(|e| anyhow!("{}: {e}", source.display()))?;
    let directory = source.parent().unwrap_or_else(|| Path::new("."));
    for written in std::iter::once(output).chain(report) {
        let Ok(there) = written.canonicalize() else {
            continue;
        };
        for file in loaded.files() {
            if directory.join(&file.path).canonicalize().ok().as_ref() == Some(&there) {
                bail!(
                    "{} is read by the source; the expansion is written elsewhere",
                    written.display()
                );
            }
        }
    }
    let text = serde_json::to_string_pretty(&expansion.report)?;
    write_file_atomically(output, &expansion.model)
        .with_context(|| format!("write {}", output.display()))?;
    if let Some(path) = report {
        write_file_atomically(path, format!("{text}\n").as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
    }
    ctx.frontend.stdout(&text);
    Ok(Exit::Success)
}
