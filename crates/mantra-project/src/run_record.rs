//! The project-resident run record: a `mantra.run-bundle/v1alpha1` manifest whose payloads are
//! references into the project's object store. It materializes to the standalone bundle's
//! manifest byte for byte, and a verified bundle ingests to one. The standalone bundle schema is
//! unchanged: a missing bundle file is never read as an acceptable external reference.

use crate::identity::Digest;
use mantra_interop::bundle::{
    BundleArtifactEntry, BundleEnvironment, BundleEventsEntry, BundleFileEntry, BundleModelEntry,
    RunBundleManifest, RunBundleStatus, RUN_BUNDLE_SCHEMA,
};
use mantra_model::CompilationNotice;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const RUN_RECORD_SCHEMA: &str = "mantra.run-record/v1alpha1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordModelEntry {
    /// The bundle-relative path the payload materializes to.
    pub path: String,
    pub digest: Digest,
    pub model_id: String,
    pub semantic_hash: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compilation_notices: Vec<CompilationNotice>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordEventsEntry {
    pub path: String,
    pub digest: Digest,
    pub record_count: u64,
    pub subject_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordFileEntry {
    pub path: String,
    pub digest: Digest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordArtifactEntry {
    pub name: String,
    pub path: String,
    pub kind: String,
    pub digest: Digest,
}

/// `manifests/runs/<id>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra run record")]
pub struct RunRecord {
    /// Always `mantra.run-record/v1alpha1`.
    pub schema_version: String,
    /// `run-<bundle_id>`: the bundle id the command gave, which is unique within one root.
    pub run_id: String,
    /// The attempt that produced it.
    pub attempt_id: String,
    /// The fields of the standalone manifest, as it was or will be written.
    pub bundle_id: String,
    pub created_at: String,
    pub engine_version: String,
    pub command: String,
    pub status: RunBundleStatus,
    pub environment: BundleEnvironment,
    pub model: RecordModelEntry,
    pub events: RecordEventsEntry,
    pub runtime_policy: RecordFileEntry,
    pub artifacts: Vec<RecordArtifactEntry>,
    pub warnings_count: u64,
    pub failures_count: u64,
}

impl RunRecord {
    /// Splits a verified bundle's manifest into a record whose payloads are digests.
    pub fn from_bundle_manifest(manifest: &RunBundleManifest, attempt_id: &str) -> Self {
        Self {
            schema_version: RUN_RECORD_SCHEMA.to_string(),
            run_id: format!("run-{}", manifest.bundle_id),
            attempt_id: attempt_id.to_string(),
            bundle_id: manifest.bundle_id.clone(),
            created_at: manifest.created_at.clone(),
            engine_version: manifest.engine_version.clone(),
            command: manifest.command.clone(),
            status: manifest.status,
            environment: manifest.environment.clone(),
            model: RecordModelEntry {
                path: manifest.model.path.clone(),
                digest: Digest::sha256(&manifest.model.sha256, manifest.model.size_bytes),
                model_id: manifest.model.model_id.clone(),
                semantic_hash: manifest.model.semantic_hash.clone(),
                compilation_notices: manifest.model.compilation_notices.clone(),
            },
            events: RecordEventsEntry {
                path: manifest.events.path.clone(),
                digest: Digest::sha256(&manifest.events.sha256, manifest.events.size_bytes),
                record_count: manifest.events.record_count as u64,
                subject_count: manifest.events.subject_count as u64,
            },
            runtime_policy: RecordFileEntry {
                path: manifest.runtime_policy.path.clone(),
                digest: Digest::sha256(
                    &manifest.runtime_policy.sha256,
                    manifest.runtime_policy.size_bytes,
                ),
            },
            artifacts: manifest
                .artifacts
                .iter()
                .map(|artifact| RecordArtifactEntry {
                    name: artifact.name.clone(),
                    path: artifact.path.clone(),
                    kind: artifact.kind.clone(),
                    digest: Digest::sha256(&artifact.sha256, artifact.size_bytes),
                })
                .collect(),
            warnings_count: manifest.warnings_count as u64,
            failures_count: manifest.failures_count as u64,
        }
    }

    /// The standalone manifest this record materializes to.
    pub fn to_bundle_manifest(&self) -> RunBundleManifest {
        RunBundleManifest {
            schema_version: RUN_BUNDLE_SCHEMA.to_string(),
            bundle_id: self.bundle_id.clone(),
            created_at: self.created_at.clone(),
            engine_version: self.engine_version.clone(),
            command: self.command.clone(),
            status: self.status,
            environment: self.environment.clone(),
            model: BundleModelEntry {
                path: self.model.path.clone(),
                model_id: self.model.model_id.clone(),
                semantic_hash: self.model.semantic_hash.clone(),
                sha256: self.model.digest.hex.clone(),
                size_bytes: self.model.digest.size_bytes,
                compilation_notices: self.model.compilation_notices.clone(),
            },
            events: BundleEventsEntry {
                path: self.events.path.clone(),
                sha256: self.events.digest.hex.clone(),
                size_bytes: self.events.digest.size_bytes,
                record_count: self.events.record_count as usize,
                subject_count: self.events.subject_count as usize,
            },
            runtime_policy: BundleFileEntry {
                path: self.runtime_policy.path.clone(),
                sha256: self.runtime_policy.digest.hex.clone(),
                size_bytes: self.runtime_policy.digest.size_bytes,
            },
            artifacts: self
                .artifacts
                .iter()
                .map(|artifact| BundleArtifactEntry {
                    name: artifact.name.clone(),
                    path: artifact.path.clone(),
                    kind: artifact.kind.clone(),
                    sha256: artifact.digest.hex.clone(),
                    size_bytes: artifact.digest.size_bytes,
                })
                .collect(),
            warnings_count: self.warnings_count as usize,
            failures_count: self.failures_count as usize,
        }
    }

    /// Every payload the record references, model and events first.
    pub fn digests(&self) -> Vec<&Digest> {
        let mut all = vec![
            &self.model.digest,
            &self.events.digest,
            &self.runtime_policy.digest,
        ];
        all.extend(self.artifacts.iter().map(|a| &a.digest));
        all
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != RUN_RECORD_SCHEMA {
            return Err(format!("run record schema `{}`", self.schema_version));
        }
        if self.run_id != format!("run-{}", self.bundle_id) {
            return Err(format!(
                "run id {} is not run-<bundle id> for bundle {}",
                self.run_id, self.bundle_id
            ));
        }
        mantra_jobs::JobId::parse(&self.attempt_id)?;
        let mut paths = vec![
            ("model", self.model.path.as_str()),
            ("events", self.events.path.as_str()),
            ("runtime_policy", self.runtime_policy.path.as_str()),
        ];
        paths.extend(
            self.artifacts
                .iter()
                .map(|a| (a.name.as_str(), a.path.as_str())),
        );
        for (role, path) in paths {
            safe_relative_path(path).map_err(|why| format!("{role} path `{path}` {why}"))?;
        }
        for digest in self.digests() {
            digest.validate()?;
        }
        Ok(())
    }
}

/// A path a run record names inside its bundle: relative, and made only of ordinary
/// components, so materializing it can never write outside the bundle directory.
pub fn safe_relative_path(path: &str) -> Result<(), String> {
    use std::path::{Component, Path};
    if path.is_empty() {
        return Err("is empty".into());
    }
    if path.contains('\\') {
        return Err("holds a backslash".into());
    }
    for component in Path::new(path).components() {
        match component {
            Component::Normal(_) => {}
            Component::CurDir => return Err("holds a `.` component".into()),
            Component::ParentDir => return Err("leaves the bundle (`..`)".into()),
            Component::RootDir | Component::Prefix(_) => return Err("is absolute".into()),
        }
    }
    Ok(())
}
