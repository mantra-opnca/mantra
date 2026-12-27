//! The documents and everything they name, read from disk or from a project once.

use crate::assess::Inputs;
use crate::assessment::EvidenceSource;
use crate::evidence::{load_document, load_project_attempt, load_run_bundle, Payload};
use mantra_project::store::Store;
use std::path::{Path, PathBuf};

fn read(what: &str, path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{what} {}: {error}", path.display()))
}

/// Reads a request, a plan and an optional assessment, with the evidence the assessment names.
/// A path in the assessment is relative to the assessment. Evidence that cannot be read is kept as
/// unavailable, so that it shows in the packet; a missing file of any other kind is an error.
pub fn load(
    request: &Path,
    plan: &Path,
    assessment: Option<&Path>,
    project: Option<&Store>,
) -> Result<Inputs, String> {
    let assessment_bytes = assessment
        .map(|path| read("assessment", path))
        .transpose()?;
    let mut inputs = Inputs::new(
        read("request", request)?,
        read("plan", plan)?,
        assessment_bytes.as_deref(),
    )?;
    let base: PathBuf = assessment
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_default();
    // Checked before any path is followed or any id becomes a file name.
    inputs.request.validate()?;
    inputs.plan.validate()?;
    inputs.assessment.validate()?;
    for supplied in &inputs.assessment.evidence {
        let payload = match &supplied.source {
            EvidenceSource::RunBundle { path } => load_run_bundle(&base.join(path)),
            EvidenceSource::Document { path } => load_document(&base.join(path)),
            EvidenceSource::ProjectAttempt { attempt_id } => {
                let store = project.ok_or_else(|| {
                    format!(
                        "evidence `{}` is attempt `{attempt_id}`: name its project with --project",
                        supplied.evidence
                    )
                })?;
                load_project_attempt(store, attempt_id)?
            }
            EvidenceSource::Reference { .. } => Payload::None,
        };
        inputs.payloads.insert(supplied.evidence.clone(), payload);
    }
    for dataset in &inputs.assessment.datasets {
        inputs.datasets.insert(
            dataset.data.clone(),
            read(
                &format!("data `{}`", dataset.data),
                &base.join(&dataset.path),
            )?,
        );
    }
    for file in &inputs.assessment.supporting_files {
        let path = base.join(&file.path);
        let name = path
            .file_name()
            .ok_or_else(|| format!("supporting file `{}` names no file", file.id))?
            .to_string_lossy()
            .into_owned();
        let bytes = read(&format!("supporting file `{}`", file.id), &path)?;
        inputs
            .supporting_files
            .insert(file.id.clone(), (name, bytes));
    }
    if let Some(pinned) = &inputs.assessment.superseded_plan {
        inputs.superseded_plan = Some(read("superseded plan", &base.join(&pinned.path))?);
    }
    if let Some(pinned) = &inputs.assessment.previous {
        inputs.previous = Some(read("previous assessment", &base.join(&pinned.path))?);
    }
    Ok(inputs)
}
