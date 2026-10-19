//! The copyable step directory as built (section 9): creating one from recorded inputs,
//! resolving a copy back to its store, and preparing a submission from whatever the copy holds.

use crate::identity::Digest;
use crate::manifests::*;
use crate::provenance::{Capture, Derivation};
use crate::register::{record_analysis, register_model, AnalysisInputs, Recorder};
use crate::step::*;
use crate::store::{read_json, Store, StoreError};
use mantra_jobs::write_json_atomically;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, StoreError>;

pub const STEP_ANALYSIS_SCHEMA: &str = "mantra.step-analysis/v1alpha1";
pub const SOURCE_DIR: &str = "source";
pub const OUTPUT_DIR: &str = "output";
pub const LAUNCHER_FILE: &str = "run";

/// `source/analysis.json`: the analysis request before resolution. The command, its flags, and
/// its request documents by the flag that passes them, each a file beside this one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra step analysis request")]
pub struct StepAnalysis {
    /// Always `mantra.step-analysis/v1alpha1`.
    pub schema_version: String,
    /// The subcommand (`fit`, `simulate`, ...), one that writes a bundle.
    pub command: String,
    /// The command's flags as written on a command line, `--max-iterations 30`; never a
    /// positional, a result path or a presentation flag.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<String>,
    /// Request documents by role: the flag that passes them (`held_request`) to a file name
    /// beside this one.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requests: BTreeMap<String, String>,
}

impl StepAnalysis {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.schema_version != STEP_ANALYSIS_SCHEMA {
            return Err(format!("step analysis schema `{}`", self.schema_version));
        }
        if self.command.is_empty() {
            return Err("a step analysis names its command".into());
        }
        for forbidden in [
            "--bundle",
            "--output",
            "--record-run",
            "--attempt",
            "--overwrite",
        ] {
            if self
                .arguments
                .iter()
                .any(|a| a == forbidden || a.starts_with(&format!("{forbidden}=")))
            {
                return Err(format!(
                    "a step analysis carries no `{forbidden}`: the submitter decides where the result goes"
                ));
            }
        }
        for presentation in [
            "--progress",
            "--verbosity",
            "-q",
            "-v",
            "--quiet",
            "--verbose",
        ] {
            if self.arguments.iter().any(|a| {
                a == presentation
                    || a.starts_with(&format!("{presentation}-"))
                    || a.starts_with(&format!("{presentation}="))
            }) {
                return Err(format!(
                    "a step analysis carries no presentation flag (`{presentation}`)"
                ));
            }
        }
        for (role, file) in &self.requests {
            if file.contains('/') || file.contains("..") || file.is_empty() {
                return Err(format!(
                    "request {role} `{file}` must be a file name beside analysis.json"
                ));
            }
        }
        Ok(())
    }
}

/// What `new-step` writes.
#[derive(Debug, Clone)]
pub struct NewStep<'a> {
    pub name: String,
    pub revision: &'a ModelRevision,
    pub view: &'a DataView,
    pub analysis: StepAnalysis,
    /// Request documents by role, the bytes to write beside `analysis.json`.
    pub request_bytes: BTreeMap<String, Vec<u8>>,
    /// The runtime policy the command resolves from `analysis.arguments`.
    pub runtime_policy: Vec<u8>,
    pub external: Option<ExternalStep>,
    /// The directory the step is created in, in place of the project's `steps/`: an external
    /// project manager's own folder.
    pub parent: Option<PathBuf>,
    /// How a copy finds the project. `None` is the path from the step's `source/` to the
    /// project, relative, so a sibling copy resolves wherever the two directories sit.
    pub resolver: Option<Resolver>,
}

/// The relative path from directory `from` to directory `to`, both absolute and canonical.
fn relative_path(from: &Path, to: &Path) -> Option<String> {
    let from: Vec<_> = from.components().collect();
    let to: Vec<_> = to.components().collect();
    if from.first() != to.first() {
        return None;
    }
    let common = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
    let mut parts: Vec<String> = vec!["..".to_string(); from.len() - common];
    parts.extend(
        to[common..]
            .iter()
            .map(|c| c.as_os_str().to_string_lossy().into_owned()),
    );
    Some(if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    })
}

/// Creates `steps/<name>/{source,output}` (or `<parent>/<name>/...`) with the descriptor, the
/// model's bytes, the analysis request, its request documents, the resolved policy and a
/// launcher. The resolver is relative by default (`../../..` under `steps/`): a copy made as a
/// sibling still resolves.
pub fn create_step(store: &Store, step: &NewStep<'_>) -> Result<PathBuf> {
    if step.name.is_empty() || step.name.contains('/') || step.name.contains("..") {
        return Err(StoreError::Invalid(format!(
            "step name `{}` must be one path component",
            step.name
        )));
    }
    step.analysis.validate().map_err(StoreError::Invalid)?;
    if matches!(step.resolver, Some(Resolver::Configured { .. })) {
        return Err(StoreError::Invalid(
            "a configured resolver is read by no version yet; use a relative or env resolver"
                .into(),
        ));
    }
    let dir = step
        .parent
        .clone()
        .unwrap_or_else(|| store.root().join(crate::layout::STEPS_DIR))
        .join(&step.name);
    if dir.exists() {
        return Err(StoreError::Invalid(format!(
            "step {} exists; a copy is made by copying it, not by `new-step`",
            dir.display()
        )));
    }
    let source = dir.join(SOURCE_DIR);
    let output = dir.join(OUTPUT_DIR);
    fs::create_dir_all(&source).map_err(|e| StoreError::Io {
        path: source.clone(),
        error: e,
    })?;
    fs::create_dir_all(&output).map_err(|e| StoreError::Io {
        path: output.clone(),
        error: e,
    })?;
    let model_bytes = store.read_object(&step.revision.model.digest)?;
    let write = |name: &str, bytes: &[u8]| -> Result<()> {
        let path = source.join(name);
        fs::write(&path, bytes).map_err(|e| StoreError::Io { path, error: e })
    };
    write("model.json", &model_bytes)?;
    write("runtime-policy.json", &step.runtime_policy)?;
    for (role, file) in &step.analysis.requests {
        let bytes = step.request_bytes.get(role).ok_or_else(|| {
            StoreError::Invalid(format!(
                "request {role} names {file} but no bytes were given"
            ))
        })?;
        write(file, bytes)?;
    }
    let mut analysis_bytes = serde_json::to_vec_pretty(&step.analysis)
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    analysis_bytes.push(b'\n');
    write("analysis.json", &analysis_bytes)?;
    let descriptor = StepDescriptor {
        schema_version: STEP_SCHEMA.into(),
        project: StepProject {
            project_id: store.project().project_id.clone(),
            name: store.project().name.clone(),
        },
        resolver: match &step.resolver {
            Some(resolver) => resolver.clone(),
            None => {
                let canonical = |path: &Path| {
                    fs::canonicalize(path).map_err(|e| StoreError::Io {
                        path: path.to_path_buf(),
                        error: e,
                    })
                };
                let path = relative_path(&canonical(&source)?, &canonical(store.root())?)
                    .ok_or_else(|| {
                        StoreError::Invalid(format!(
                            "{} and the project {} share no root a relative locator can name; use an env resolver",
                            source.display(),
                            store.root().display()
                        ))
                    })?;
                Resolver::Relative { path }
            }
        },
        origin: StepOrigin {
            revision_id: step.revision.revision_id.clone(),
            view_id: step.view.view_id.clone(),
            analysis_id: None,
            attempt_id: None,
            external: step.external.clone(),
        },
        inputs: StepInputs {
            model: "model.json".into(),
            analysis: "analysis.json".into(),
            runtime_policy: "runtime-policy.json".into(),
        },
    };
    descriptor.validate().map_err(StoreError::Invalid)?;
    let descriptor_path = source.join("step.json");
    write_json_atomically(&descriptor_path, &descriptor).map_err(|e| StoreError::Io {
        path: descriptor_path,
        error: e,
    })?;
    write(
        LAUNCHER_FILE,
        b"#!/bin/sh\n# Submit this step to its project: a copy of this directory is new work.\nexec mantra project submit --step \"$(dirname \"$0\")\" \"$@\"\n",
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let launcher = source.join(LAUNCHER_FILE);
        let _ = fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755));
    }
    Ok(dir)
}

/// Why a step's project could not be found, with the three ways out named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingResolver {
    pub resolver: Resolver,
    pub looked: String,
    pub project_id: String,
}

impl std::fmt::Display for MissingResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the step's project {} was not found at {}: rebind the step to its project (`mantra project submit --step DIR --project ROOT`), fetch the project to that location, or materialize the step's inputs as a one-off run",
            self.project_id, self.looked
        )
    }
}

/// A step whose `source/` was read and whose project was found.
#[derive(Debug, Clone)]
pub struct ResolvedStep {
    pub source_dir: PathBuf,
    pub descriptor: StepDescriptor,
    pub store: Store,
}

/// Reads `source/step.json` and finds the project through the resolver, or `override_root`
/// when the caller rebinds. A project found by location is still checked by id: a directory
/// is never bound to a store by its name alone.
pub fn resolve_step(
    source_dir: &Path,
    override_root: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
) -> std::result::Result<ResolvedStep, StepResolveError> {
    let descriptor_path = source_dir.join("step.json");
    let descriptor: StepDescriptor =
        read_json(&descriptor_path).map_err(StepResolveError::Store)?;
    descriptor
        .validate()
        .map_err(|e| StepResolveError::Store(StoreError::Invalid(e)))?;
    let (root, looked) = match (override_root, &descriptor.resolver) {
        (Some(root), _) => (Some(root.to_path_buf()), root.display().to_string()),
        (None, Resolver::Relative { path }) => {
            let root = source_dir.join(path);
            (Some(root.clone()), root.display().to_string())
        }
        (None, Resolver::Env { var }) => match env(var) {
            Some(value) => (Some(PathBuf::from(&value)), format!("{var}={value}")),
            None => (None, format!("{var} (unset)")),
        },
        (None, Resolver::Configured { name }) => (
            None,
            format!("configured resolver `{name}` (no configuration is read in this version)"),
        ),
    };
    let store = match root {
        Some(root) if root.join(crate::layout::PROJECT_FILE).is_file() => {
            Store::open(&root).map_err(StepResolveError::Store)?
        }
        _ => {
            return Err(StepResolveError::Missing(MissingResolver {
                resolver: descriptor.resolver.clone(),
                looked,
                project_id: descriptor.project.project_id.clone(),
            }))
        }
    };
    if store.project().project_id != descriptor.project.project_id {
        return Err(StepResolveError::Store(StoreError::Invalid(format!(
            "{} holds project {}, not the step's project {}",
            store.root().display(),
            store.project().project_id,
            descriptor.project.project_id
        ))));
    }
    Ok(ResolvedStep {
        source_dir: source_dir.to_path_buf(),
        descriptor,
        store,
    })
}

#[derive(Debug)]
pub enum StepResolveError {
    Missing(MissingResolver),
    Store(StoreError),
}

impl std::fmt::Display for StepResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(missing) => missing.fmt(f),
            Self::Store(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for StepResolveError {}

/// What a submission found in a step's `source/`, recorded before the job starts.
#[derive(Debug, Clone)]
pub struct Submission {
    pub revision: ModelRevision,
    pub disposition: StepInputDisposition,
    pub view: DataView,
    pub analysis: Analysis,
    pub step_analysis: StepAnalysis,
    pub model_bytes: Vec<u8>,
}

/// Hashes the local model bytes: equal to the origin's, the revision is reused; different, a
/// new revision `transformed_from` the origin with `capture: unknown`. Records the analysis
/// from the step's request. `resolved_policy` is the policy the command resolves from the
/// step's arguments, given by the caller that owns the parser; it must equal the step's
/// `runtime-policy.json`, which is derived, never authored.
pub fn prepare_submission(
    step: &ResolvedStep,
    resolved_policy: &[u8],
    engine_version: &str,
    recorder: &Recorder,
) -> Result<Submission> {
    let source = &step.source_dir;
    let read = |name: &str| -> Result<Vec<u8>> {
        let path = source.join(name);
        fs::read(&path).map_err(|e| StoreError::Io { path, error: e })
    };
    let model_bytes = read(&step.descriptor.inputs.model)?;
    let step_analysis: StepAnalysis = read_json(&source.join(&step.descriptor.inputs.analysis))?;
    step_analysis.validate().map_err(StoreError::Invalid)?;
    let declared_policy = read(&step.descriptor.inputs.runtime_policy)?;
    let policy_path = source.join(&step.descriptor.inputs.runtime_policy);
    let declared_policy: serde_json::Value = serde_json::from_slice(&declared_policy)
        .map_err(|e| StoreError::Invalid(format!("{} is not JSON: {e}", policy_path.display())))?;
    let resolved_value: serde_json::Value =
        serde_json::from_slice(resolved_policy).map_err(|e| {
            StoreError::Invalid(format!("the resolved runtime policy is not JSON: {e}"))
        })?;
    let same_policy = declared_policy == resolved_value;
    if !same_policy {
        return Err(StoreError::Invalid(format!(
            "{} is not the policy `{}` resolves from the step's arguments; the policy document is derived from analysis.json, so change the arguments there",
            policy_path.display(),
            step_analysis.command
        )));
    }
    let store = &step.store;
    let origin = store.revision(&step.descriptor.origin.revision_id)?;
    let view = store.view(&step.descriptor.origin.view_id)?;
    let digest = Digest::of_bytes(&model_bytes);
    let (revision, disposition) = if digest == origin.model.digest {
        (origin, StepInputDisposition::ReusedOrigin)
    } else {
        let revision = register_model(
            store,
            &model_bytes,
            Derivation::TransformedFrom {
                source: origin.revision_id.clone(),
                operations: Vec::new(),
                diff: None,
            },
            Capture::Unknown,
            Some(format!(
                "submitted from step {}",
                source
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            )),
            recorder,
        )?;
        (revision, StepInputDisposition::NewRevision)
    };
    let mut requests = BTreeMap::new();
    for (role, file) in &step_analysis.requests {
        requests.insert(role.clone(), read(file)?);
    }
    let data = store.data(&view.source)?;
    let analysis = record_analysis(
        store,
        &AnalysisInputs {
            command: step_analysis.command.clone(),
            revision: &revision,
            view: &view,
            requests,
            runtime_policy: resolved_policy.to_vec(),
            arguments: step_analysis.arguments.clone(),
            engine_version: engine_version.to_string(),
            events_schema_version: data
                .events
                .as_ref()
                .map(|e| e.schema_version.clone())
                .unwrap_or_default(),
        },
    )?;
    Ok(Submission {
        revision,
        disposition,
        view,
        analysis,
        step_analysis,
        model_bytes,
    })
}

/// After a submission that recorded a new revision, the step's origin is refreshed to it so a
/// later copy derives from what was last submitted. The descriptor still holds no attempt id of
/// its own: `origin.analysis_id` is the analysis these inputs were last recorded as.
pub fn refresh_origin(step: &ResolvedStep, submission: &Submission) -> Result<StepDescriptor> {
    let mut descriptor = step.descriptor.clone();
    descriptor.origin.revision_id = submission.revision.revision_id.clone();
    descriptor.origin.analysis_id = Some(submission.analysis.analysis_id.clone());
    let path = step.source_dir.join("step.json");
    write_json_atomically(&path, &descriptor).map_err(|e| StoreError::Io { path, error: e })?;
    Ok(descriptor)
}

/// Writes the receipt outside the copy boundary.
pub fn write_receipt(step: &ResolvedStep, receipt: &StepReceipt) -> Result<PathBuf> {
    let output = step
        .source_dir
        .parent()
        .map(|p| p.join(OUTPUT_DIR))
        .unwrap_or_else(|| step.source_dir.join("..").join(OUTPUT_DIR));
    fs::create_dir_all(&output).map_err(|e| StoreError::Io {
        path: output.clone(),
        error: e,
    })?;
    let path = output.join(format!("receipt-{}.json", receipt.attempt_id));
    write_json_atomically(&path, receipt).map_err(|e| StoreError::Io {
        path: path.clone(),
        error: e,
    })?;
    Ok(path)
}
