//! `mantra dsl export` of a composition (issue #503, `docs/model-text.md`): the composition and each
//! of its models as a document of its own, so that each can still be edited alone.

use super::dsl_cli::refuse_input;
use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::composition::document::ModelComposition;
use mantra_api::model::{load_model_package, ModelPackage};
use mantra_model_text::{export as document_of, export_composition};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The package each `NAME=PATH` names, every child of the composition once.
fn packages(
    composition: &ModelComposition,
    given: &[String],
) -> Result<BTreeMap<String, (PathBuf, ModelPackage)>> {
    let mut out = BTreeMap::new();
    for child in given {
        let Some((name, path)) = child.split_once('=') else {
            bail!("--child takes NAME=MODEL.json, got {child}");
        };
        if !composition.children.iter().any(|c| c.namespace == name) {
            bail!("the composition has no child `{name}`");
        }
        let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
        let loaded = load_model_package(&bytes).map_err(|e| anyhow!("{path}: {e}"))?;
        let entry = (PathBuf::from(path), loaded.package);
        if out.insert(name.to_string(), entry).is_some() {
            bail!("--child names `{name}` more than once");
        }
    }
    let missing: Vec<String> = composition
        .children
        .iter()
        .filter(|c| !out.contains_key(&c.namespace))
        .map(|c| match &c.source {
            Some(source) => format!("--child {}={source}", c.namespace),
            None => format!("--child {}=MODEL.json", c.namespace),
        })
        .collect();
    if !missing.is_empty() {
        bail!(
            "a composition is written with its models beside it, and these are not given: {}. \
             Without them, `mantra dsl export` of the package `mantra compose` writes gives one \
             document that needs no other file",
            missing.join(" ")
        );
    }
    Ok(out)
}

/// Writes the composition at `output` and each of its models beside it, all or none.
pub(super) fn export(
    ctx: &Ctx<'_>,
    composition: &ModelComposition,
    input: &Path,
    given: &[String],
    output: Option<&Path>,
    overwrite: bool,
) -> Result<Exit> {
    let Some(output) = output else {
        bail!("a composition is several documents; name the first with -o STUDY.mantra");
    };
    let packages = packages(composition, given)?;
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    let mut sources = BTreeMap::new();
    for child in &composition.children {
        let (path, package) = &packages[&child.namespace];
        let hash = package.semantic_hash().map_err(|e| anyhow!("{e}"))?;
        if hash != child.semantic_hash {
            bail!(
                "{} is not the model the composition pins as `{}`: its hash is {hash}, and the \
                 pinned one is {}",
                path.display(),
                child.namespace,
                child.semantic_hash
            );
        }
        let text = document_of(package).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        let name = format!("{}.mantra", child.namespace);
        files.push((output.with_file_name(&name), text));
        sources.insert(child.namespace.clone(), name);
    }
    let text = export_composition(composition, &sources).map_err(|e| anyhow!("{e}"))?;
    files.push((output.to_path_buf(), text));
    for (at, (path, _)) in files.iter().enumerate() {
        // Two names may be one file where the file system ignores case.
        let name = |p: &Path| p.to_string_lossy().to_lowercase();
        if files[..at]
            .iter()
            .any(|(other, _)| name(other) == name(path))
        {
            bail!(
                "{} would be written twice; name the composition's document differently",
                path.display()
            );
        }
        for read in packages.values().map(|(read, _)| read.as_path()) {
            refuse_input(path, read)?;
        }
        refuse_input(path, input)?;
        if path.exists() && !overwrite {
            bail!("{} exists; pass --overwrite to replace it", path.display());
        }
    }
    for (path, text) in &files {
        write_file_atomically(path, text.as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        ctx.frontend.note(&format!("wrote {}", path.display()));
    }
    Ok(Exit::Success)
}
