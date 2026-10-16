//! Portable result artifacts: atomic run bundles and provenance manifests.
//!
//! Governed by schema `mantra.run-bundle/v1alpha1`, a run bundle captures the complete,
//! reproducible state of an execution: model package, event dataset, runtime policy,
//! analysis configuration, parameter estimates, subject results, diagnostics, warnings,
//! execution environment, and cryptographic SHA-256 hashes of all artifacts.
//!
//! Writes are guaranteed atomic via an isolated staging directory and atomic filesystem
//! rename. Verification checks schema conformity, file existence, exact SHA-256 digests,
//! model semantic hash invariances, and rejects untracked files.

use mantra_data::CanonicalEventDocument;
use mantra_model::{CompilationNotice, ModelPackage};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

pub const RUN_BUNDLE_SCHEMA: &str = "mantra.run-bundle/v1alpha1";

/// Overall execution and convergence status of a run bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunBundleStatus {
    Success,
    Partial,
    Failed,
}

/// Execution environment capturing OS, hardware architecture, toolchain, and CLI arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleEnvironment {
    pub os: String,
    pub arch: String,
    pub rustc_version: String,
    pub cli_args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    /// The language binding a run was started from (issue #43), when it was not the `mantra`
    /// binary: `cli_args` is then the command line the binding ran, which the binary given the
    /// same arguments runs the same way. Absent for a CLI run, so a CLI bundle is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontend: Option<BundleFrontend>,
}

/// A language binding that started a run (issue #43).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleFrontend {
    /// The binding, such as `mantra-r`.
    pub name: String,
    /// The binding's own version.
    pub version: String,
    /// The call made in the binding's language, as it rendered it.
    pub call: String,
}

impl BundleEnvironment {
    pub fn capture(cli_args: Vec<String>) -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            rustc_version: option_env!("RUSTC_VERSION_OVERRIDE")
                .unwrap_or("rustc 1.98.0")
                .to_string(),
            cli_args,
            git_commit: option_env!("GIT_HASH").map(|s| s.to_string()),
            frontend: None,
        }
    }
}

/// Model package reference in the run bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleModelEntry {
    pub path: String,
    pub model_id: String,
    pub semantic_hash: String,
    pub sha256: String,
    pub size_bytes: u64,
    /// What compilation resolved about how the model executes that the model does not state
    /// (issue #92: an inferred execution backend). Absent when there is none, so a bundle of a
    /// model with none is what it was before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compilation_notices: Vec<CompilationNotice>,
}

/// Canonical event dataset reference in the run bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleEventsEntry {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub record_count: usize,
    pub subject_count: usize,
}

/// General file entry in the run bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleFileEntry {
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

/// Named result artifact entry in the run bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BundleArtifactEntry {
    pub name: String,
    pub path: String,
    pub kind: String,
    pub sha256: String,
    pub size_bytes: u64,
}

/// Root manifest for a MANTRA run bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunBundleManifest {
    pub schema_version: String,
    pub bundle_id: String,
    pub created_at: String,
    pub engine_version: String,
    pub command: String,
    pub status: RunBundleStatus,
    pub environment: BundleEnvironment,
    pub model: BundleModelEntry,
    pub events: BundleEventsEntry,
    pub runtime_policy: BundleFileEntry,
    pub artifacts: Vec<BundleArtifactEntry>,
    pub warnings_count: usize,
    pub failures_count: usize,
}

/// Diagnostic report returned by `verify_run_bundle`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunBundleVerificationReport {
    pub valid: bool,
    pub bundle_id: String,
    pub verified_files: usize,
    pub errors: Vec<String>,
}

/// An artifact input provided to `RunBundleBuilder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleArtifactInput {
    pub name: String,
    pub path: String,
    pub kind: String,
    pub bytes: Vec<u8>,
}

/// Builder for constructing and atomically writing a run bundle.
#[derive(Debug, Clone)]
pub struct RunBundleBuilder {
    pub bundle_id: String,
    pub created_at: Option<String>,
    pub command: String,
    pub status: RunBundleStatus,
    pub environment: BundleEnvironment,
    pub model_bytes: Vec<u8>,
    pub model_relative_path: String,
    pub events_bytes: Vec<u8>,
    pub events_relative_path: String,
    pub runtime_policy_bytes: Vec<u8>,
    pub runtime_policy_relative_path: String,
    pub artifacts: Vec<BundleArtifactInput>,
    pub warnings_count: usize,
    pub failures_count: usize,
}

impl RunBundleBuilder {
    pub fn new(
        bundle_id: impl Into<String>,
        command: impl Into<String>,
        status: RunBundleStatus,
        environment: BundleEnvironment,
        model_bytes: Vec<u8>,
        events_bytes: Vec<u8>,
        runtime_policy_bytes: Vec<u8>,
    ) -> Self {
        Self {
            bundle_id: bundle_id.into(),
            created_at: None,
            command: command.into(),
            status,
            environment,
            model_bytes,
            model_relative_path: "model/package.json".into(),
            events_bytes,
            events_relative_path: "events.json".into(),
            runtime_policy_bytes,
            runtime_policy_relative_path: "runtime-policy.json".into(),
            artifacts: Vec::new(),
            warnings_count: 0,
            failures_count: 0,
        }
    }

    pub fn with_created_at(mut self, timestamp: impl Into<String>) -> Self {
        self.created_at = Some(timestamp.into());
        self
    }

    pub fn with_artifact(
        mut self,
        name: impl Into<String>,
        path: impl Into<String>,
        kind: impl Into<String>,
        bytes: Vec<u8>,
    ) -> Self {
        self.artifacts.push(BundleArtifactInput {
            name: name.into(),
            path: path.into(),
            kind: kind.into(),
            bytes,
        });
        self
    }

    pub fn with_counts(mut self, warnings_count: usize, failures_count: usize) -> Self {
        self.warnings_count = warnings_count;
        self.failures_count = failures_count;
        self
    }

    /// Atomically writes the run bundle to `target_dir`.
    ///
    /// The bundle is assembled in an adjacent staging directory `<target_dir>.staging.<pid>.<nanos>`.
    /// Only when all files are written, fsynced, and the manifest is committed does an atomic
    /// rename transfer the directory to `target_dir`.
    ///
    /// If an error occurs or the process is aborted before rename, the staging directory is
    /// removed, ensuring no corrupted or partial directory is ever left at `target_dir`.
    pub fn write_atomically(self, target_dir: &Path, overwrite: bool) -> Result<RunBundleManifest> {
        if target_dir.exists() && !overwrite {
            return Err(MantraError::Validation(format!(
                "target bundle directory already exists at '{}'; pass overwrite to replace it",
                target_dir.display()
            )));
        }

        let parent_dir = target_dir.parent().unwrap_or_else(|| Path::new("."));
        if !parent_dir.exists() {
            fs::create_dir_all(parent_dir).map_err(|e| MantraError::Io(e.to_string()))?;
        }

        let target_name = target_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bundle");
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let staging_dir = parent_dir.join(format!("{target_name}.staging.{pid}.{nanos}"));
        fs::create_dir_all(&staging_dir).map_err(|e| MantraError::Io(e.to_string()))?;

        struct StagingGuard<'a> {
            path: &'a Path,
            active: bool,
        }
        impl<'a> Drop for StagingGuard<'a> {
            fn drop(&mut self) {
                if self.active && self.path.exists() {
                    let _ = fs::remove_dir_all(self.path);
                }
            }
        }

        let mut guard = StagingGuard {
            path: &staging_dir,
            active: true,
        };

        let write_res = (|| -> Result<RunBundleManifest> {
            // 1. Write Model
            let model_dest = staging_dir.join(&self.model_relative_path);
            write_file_with_parents(&model_dest, &self.model_bytes)?;
            let model_sha256 = compute_sha256(&self.model_bytes);
            let model_package: ModelPackage = serde_json::from_slice(&self.model_bytes)
                .map_err(|e| MantraError::Validation(format!("invalid model package: {e}")))?;
            let semantic_hash = model_package.semantic_hash()?;
            let model_id = model_package.scientific_model.id.0.clone();
            let compilation_notices = model_package.compile()?.compilation_notices();

            // 2. Write Events
            let events_dest = staging_dir.join(&self.events_relative_path);
            write_file_with_parents(&events_dest, &self.events_bytes)?;
            let events_sha256 = compute_sha256(&self.events_bytes);
            let events_doc: CanonicalEventDocument = serde_json::from_slice(&self.events_bytes)
                .map_err(|e| MantraError::Validation(format!("invalid event document: {e}")))?;
            let record_count = events_doc.records.len();
            let subject_count = events_doc
                .records
                .iter()
                .map(|r| &r.subject)
                .collect::<BTreeSet<_>>()
                .len();

            // 3. Write Runtime Policy
            let policy_dest = staging_dir.join(&self.runtime_policy_relative_path);
            write_file_with_parents(&policy_dest, &self.runtime_policy_bytes)?;
            let policy_sha256 = compute_sha256(&self.runtime_policy_bytes);

            // 4. Write Artifacts
            let mut artifact_entries = Vec::with_capacity(self.artifacts.len());
            for art in &self.artifacts {
                let art_dest = staging_dir.join(&art.path);
                write_file_with_parents(&art_dest, &art.bytes)?;
                let sha256 = compute_sha256(&art.bytes);
                artifact_entries.push(BundleArtifactEntry {
                    name: art.name.clone(),
                    path: art.path.clone(),
                    kind: art.kind.clone(),
                    sha256,
                    size_bytes: art.bytes.len() as u64,
                });
            }

            // 5. Construct and write Manifest
            let created_at = self
                .created_at
                .unwrap_or_else(|| format_utc_rfc3339(std::time::SystemTime::now()));
            let manifest = RunBundleManifest {
                schema_version: RUN_BUNDLE_SCHEMA.to_string(),
                bundle_id: self.bundle_id,
                created_at,
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
                command: self.command,
                status: self.status,
                environment: self.environment,
                model: BundleModelEntry {
                    path: self.model_relative_path,
                    model_id,
                    semantic_hash,
                    sha256: model_sha256,
                    size_bytes: self.model_bytes.len() as u64,
                    compilation_notices,
                },
                events: BundleEventsEntry {
                    path: self.events_relative_path,
                    sha256: events_sha256,
                    size_bytes: self.events_bytes.len() as u64,
                    record_count,
                    subject_count,
                },
                runtime_policy: BundleFileEntry {
                    path: self.runtime_policy_relative_path,
                    sha256: policy_sha256,
                    size_bytes: self.runtime_policy_bytes.len() as u64,
                },
                artifacts: artifact_entries,
                warnings_count: self.warnings_count,
                failures_count: self.failures_count,
            };

            let manifest_bytes = serde_json::to_vec_pretty(&manifest)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            let manifest_dest = staging_dir.join("manifest.json");
            write_file_with_parents(&manifest_dest, &manifest_bytes)?;

            // 6. Atomic directory transition
            if target_dir.exists() && overwrite {
                let tombstone = parent_dir.join(format!("{target_name}.tombstone.{pid}.{nanos}"));
                fs::rename(target_dir, &tombstone)
                    .map_err(|e| MantraError::Io(format!("failed to move existing bundle: {e}")))?;
                if let Err(e) = fs::rename(&staging_dir, target_dir) {
                    let _ = fs::rename(&tombstone, target_dir);
                    return Err(MantraError::Io(format!(
                        "failed to commit staging directory: {e}"
                    )));
                }
                let _ = fs::remove_dir_all(&tombstone);
            } else {
                fs::rename(&staging_dir, target_dir).map_err(|e| {
                    MantraError::Io(format!("failed to commit staging directory: {e}"))
                })?;
            }

            Ok(manifest)
        })();

        if write_res.is_ok() {
            guard.active = false;
        }
        write_res
    }
}

fn write_file_with_parents(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| MantraError::Io(e.to_string()))?;
        }
    }
    let mut file = File::create(dest).map_err(|e| MantraError::Io(e.to_string()))?;
    file.write_all(bytes)
        .map_err(|e| MantraError::Io(e.to_string()))?;
    file.sync_all()
        .map_err(|e| MantraError::Io(e.to_string()))?;
    Ok(())
}

/// Computes a hex-encoded lowercase SHA-256 digest of `bytes`.
pub fn compute_sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Formats a `SystemTime` as an ISO 8601 / RFC 3339 UTC timestamp string.
pub fn format_utc_rfc3339(time: std::time::SystemTime) -> String {
    let duration = time
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = duration.as_secs();
    let days = (secs / 86400) as i64;
    let day_secs = (secs % 86400) as u32;
    let hour = day_secs / 3600;
    let minute = (day_secs % 3600) / 60;
    let second = day_secs % 60;

    // Howard Hinnant proleptic Gregorian civil calendar algorithm
    let z = days + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };

    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Cryptographically verifies a run bundle directory.
///
/// Ensures:
/// 1. `manifest.json` exists, parses, and matches schema version `mantra.run-bundle/v1alpha1`.
/// 2. Every declared file exists, matches its recorded byte length, and matches its recorded SHA-256 hash.
/// 3. The model package matches the manifest model ID and canonical scientific hash.
/// 4. The canonical event document matches the manifest record count and subject count.
/// 5. No untracked or rogue files exist anywhere within the bundle directory.
fn check_single_file(
    bundle_dir: &Path,
    rel_path: &str,
    expected_sha: &str,
    expected_size: u64,
    tracked_files: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
    verified_files: &mut usize,
) -> Option<Vec<u8>> {
    tracked_files.insert(rel_path.to_string());
    let full_path = bundle_dir.join(rel_path);
    if !full_path.exists() {
        errors.push(format!("declared file '{rel_path}' does not exist"));
        return None;
    }
    let bytes = match fs::read(&full_path) {
        Ok(b) => b,
        Err(e) => {
            errors.push(format!("failed to read declared file '{rel_path}': {e}"));
            return None;
        }
    };
    let actual_size = bytes.len() as u64;
    if actual_size != expected_size {
        errors.push(format!(
            "file size mismatch for '{rel_path}': manifest declared {expected_size} bytes, got {actual_size} bytes"
        ));
    }
    let actual_sha = compute_sha256(&bytes);
    if actual_sha != expected_sha {
        errors.push(format!(
            "SHA-256 mismatch for '{rel_path}': manifest declared '{expected_sha}', got '{actual_sha}'"
        ));
    }
    *verified_files += 1;
    Some(bytes)
}

pub fn verify_run_bundle(bundle_dir: &Path) -> Result<RunBundleVerificationReport> {
    let mut errors = Vec::new();
    let mut verified_files = 0;

    if !bundle_dir.exists() || !bundle_dir.is_dir() {
        return Ok(RunBundleVerificationReport {
            valid: false,
            bundle_id: String::new(),
            verified_files: 0,
            errors: vec![format!(
                "bundle directory does not exist or is not a directory: '{}'",
                bundle_dir.display()
            )],
        });
    }

    let manifest_path = bundle_dir.join("manifest.json");
    if !manifest_path.exists() {
        return Ok(RunBundleVerificationReport {
            valid: false,
            bundle_id: String::new(),
            verified_files: 0,
            errors: vec!["manifest.json is missing from bundle directory".to_string()],
        });
    }

    let manifest_bytes = match fs::read(&manifest_path) {
        Ok(b) => b,
        Err(e) => {
            return Ok(RunBundleVerificationReport {
                valid: false,
                bundle_id: String::new(),
                verified_files: 0,
                errors: vec![format!("failed to read manifest.json: {e}")],
            });
        }
    };

    let manifest: RunBundleManifest = match serde_json::from_slice(&manifest_bytes) {
        Ok(m) => m,
        Err(e) => {
            return Ok(RunBundleVerificationReport {
                valid: false,
                bundle_id: String::new(),
                verified_files: 0,
                errors: vec![format!("failed to parse manifest.json: {e}")],
            });
        }
    };

    if manifest.schema_version != RUN_BUNDLE_SCHEMA {
        errors.push(format!(
            "unsupported schema version '{}', expected '{RUN_BUNDLE_SCHEMA}'",
            manifest.schema_version
        ));
    }

    let mut tracked_files = BTreeSet::new();
    tracked_files.insert("manifest.json".to_string());

    // 1. Model verification
    if let Some(model_bytes) = check_single_file(
        bundle_dir,
        &manifest.model.path,
        &manifest.model.sha256,
        manifest.model.size_bytes,
        &mut tracked_files,
        &mut errors,
        &mut verified_files,
    ) {
        match serde_json::from_slice::<ModelPackage>(&model_bytes) {
            Ok(package) => {
                if package.scientific_model.id.0 != manifest.model.model_id {
                    errors.push(format!(
                        "model ID mismatch: manifest declared '{}', model package contains '{}'",
                        manifest.model.model_id, package.scientific_model.id.0
                    ));
                }
                match package.semantic_hash() {
                    Ok(hash) => {
                        if hash != manifest.model.semantic_hash {
                            errors.push(format!(
                                "model semantic hash mismatch: manifest declared '{}', computed '{}'",
                                manifest.model.semantic_hash, hash
                            ));
                        }
                    }
                    Err(e) => errors.push(format!("failed to compute model canonical hash: {e}")),
                }
                match package.compile() {
                    Ok(plan) => {
                        if plan.compilation_notices() != manifest.model.compilation_notices {
                            errors.push(
                                "model compilation notices mismatch: the manifest's do not match \
what the bundled model compiles to"
                                    .to_string(),
                            );
                        }
                    }
                    Err(e) => errors.push(format!("failed to compile model package: {e}")),
                }
            }
            Err(e) => errors.push(format!("failed to deserialize model package: {e}")),
        }
    }

    // 2. Events verification
    if let Some(events_bytes) = check_single_file(
        bundle_dir,
        &manifest.events.path,
        &manifest.events.sha256,
        manifest.events.size_bytes,
        &mut tracked_files,
        &mut errors,
        &mut verified_files,
    ) {
        match serde_json::from_slice::<CanonicalEventDocument>(&events_bytes) {
            Ok(doc) => {
                if doc.records.len() != manifest.events.record_count {
                    errors.push(format!(
                        "record count mismatch in events: manifest declared {}, document contains {}",
                        manifest.events.record_count,
                        doc.records.len()
                    ));
                }
                let subject_count = doc
                    .records
                    .iter()
                    .map(|r| &r.subject)
                    .collect::<BTreeSet<_>>()
                    .len();
                if subject_count != manifest.events.subject_count {
                    errors.push(format!(
                        "subject count mismatch in events: manifest declared {}, document contains {}",
                        manifest.events.subject_count, subject_count
                    ));
                }
            }
            Err(e) => errors.push(format!("failed to deserialize event document: {e}")),
        }
    }

    // 3. Runtime policy verification
    check_single_file(
        bundle_dir,
        &manifest.runtime_policy.path,
        &manifest.runtime_policy.sha256,
        manifest.runtime_policy.size_bytes,
        &mut tracked_files,
        &mut errors,
        &mut verified_files,
    );

    // 4. Artifact verification
    for art in &manifest.artifacts {
        check_single_file(
            bundle_dir,
            &art.path,
            &art.sha256,
            art.size_bytes,
            &mut tracked_files,
            &mut errors,
            &mut verified_files,
        );
    }

    // 5. Detect untracked rogue files
    fn collect_relative_files(
        base: &Path,
        current: &Path,
        out: &mut Vec<String>,
    ) -> std::io::Result<()> {
        for entry in fs::read_dir(current)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                collect_relative_files(base, &path, out)?;
            } else if path.is_file() {
                if let Ok(rel) = path.strip_prefix(base) {
                    out.push(rel.to_string_lossy().to_string());
                }
            }
        }
        Ok(())
    }

    let mut actual_files = Vec::new();
    if let Err(e) = collect_relative_files(bundle_dir, bundle_dir, &mut actual_files) {
        errors.push(format!("failed to scan bundle directory: {e}"));
    } else {
        for file in actual_files {
            if !tracked_files.contains(&file) {
                errors.push(format!("untracked file found in bundle: '{file}'"));
            }
        }
    }

    let valid = errors.is_empty();
    Ok(RunBundleVerificationReport {
        valid,
        bundle_id: manifest.bundle_id,
        verified_files,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_model_bytes() -> Vec<u8> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/one_compartment_oral.model.json");
        fs::read(path).expect("fixture model must exist")
    }

    fn sample_events_bytes() -> Vec<u8> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/one_compartment_oral.events.json");
        fs::read(path).expect("fixture events must exist")
    }

    fn sample_policy_bytes() -> Vec<u8> {
        b"{\"threads\":null,\"capture_subject_failures\":false}".to_vec()
    }

    #[test]
    fn format_utc_rfc3339_converts_known_epoch_times() {
        let epoch = std::time::UNIX_EPOCH;
        assert_eq!(format_utc_rfc3339(epoch), "1970-01-01T00:00:00Z");

        // 2026-09-04 12:00:00 UTC
        let t = epoch + std::time::Duration::from_secs(20700 * 86400 + 43200);
        assert_eq!(format_utc_rfc3339(t), "2026-09-04T12:00:00Z");
    }

    #[test]
    fn atomic_write_and_verify_roundtrip() {
        let temp_dir = std::env::temp_dir().join(format!("test_bundle_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("test_run_bundle");

        let env = BundleEnvironment {
            os: "macos".into(),
            arch: "aarch64".into(),
            rustc_version: "rustc 1.98.0".into(),
            cli_args: vec!["mantra".into(), "fit".into()],
            git_commit: Some("testcommit123".into()),
            frontend: None,
        };

        let builder = RunBundleBuilder::new(
            "run-20260904-001",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .with_created_at("2026-09-04T12:00:00Z")
        .with_artifact(
            "estimates",
            "estimates.json",
            "fit_estimates",
            b"{\"objective\": 42.0}".to_vec(),
        );

        let manifest = builder
            .write_atomically(&bundle_dir, false)
            .expect("bundle write must succeed");
        assert_eq!(manifest.schema_version, RUN_BUNDLE_SCHEMA);
        assert_eq!(manifest.bundle_id, "run-20260904-001");
        assert_eq!(manifest.artifacts.len(), 1);

        let report = verify_run_bundle(&bundle_dir).expect("verify must execute");
        assert!(report.valid, "errors: {:?}", report.errors);
        assert_eq!(report.bundle_id, "run-20260904-001");
        assert_eq!(report.verified_files, 4); // model, events, policy, 1 artifact

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn write_rejects_existing_dir_without_overwrite() {
        let temp_dir = std::env::temp_dir().join(format!("test_bundle_dup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("existing_dir");
        fs::create_dir_all(&bundle_dir).unwrap();

        let env = BundleEnvironment::capture(vec![]);
        let builder = RunBundleBuilder::new(
            "run-dup",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );

        let err = builder
            .clone()
            .write_atomically(&bundle_dir, false)
            .unwrap_err();
        assert!(err.to_string().contains("already exists"));

        // With overwrite=true, succeeds
        let res = builder.write_atomically(&bundle_dir, true);
        assert!(res.is_ok());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verify_detects_sha256_tampering() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_bundle_tamper_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("tampered_bundle");

        let env = BundleEnvironment::capture(vec![]);
        let builder = RunBundleBuilder::new(
            "run-tampered",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .with_artifact(
            "estimates",
            "estimates.json",
            "fit_estimates",
            b"{\"objective\": 42.0}".to_vec(),
        );

        builder.write_atomically(&bundle_dir, false).unwrap();

        // Tamper with estimates.json
        let est_path = bundle_dir.join("estimates.json");
        fs::write(est_path, b"{\"objective\": 999.0}").unwrap();

        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(report
            .errors
            .iter()
            .any(|e| e.contains("SHA-256 mismatch") && e.contains("estimates.json")));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verify_detects_missing_file() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_bundle_missing_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("missing_file_bundle");

        let env = BundleEnvironment::capture(vec![]);
        let builder = RunBundleBuilder::new(
            "run-missing",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );

        builder.write_atomically(&bundle_dir, false).unwrap();

        // Delete events.json
        fs::remove_file(bundle_dir.join("events.json")).unwrap();

        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(report
            .errors
            .iter()
            .any(|e| e.contains("declared file 'events.json' does not exist")));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verify_detects_untracked_file() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_bundle_untracked_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("untracked_bundle");

        let env = BundleEnvironment::capture(vec![]);
        let builder = RunBundleBuilder::new(
            "run-untracked",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );

        builder.write_atomically(&bundle_dir, false).unwrap();

        // Add rogue file
        fs::write(bundle_dir.join("rogue_notes.txt"), b"secret notes").unwrap();

        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(report
            .errors
            .iter()
            .any(|e| e.contains("untracked file found in bundle: 'rogue_notes.txt'")));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verify_detects_model_semantic_hash_mismatch() {
        let temp_dir = std::env::temp_dir().join(format!("test_bundle_sem_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("semantic_mismatch_bundle");

        let env = BundleEnvironment::capture(vec![]);
        let builder = RunBundleBuilder::new(
            "run-semantic",
            "fit",
            RunBundleStatus::Success,
            env,
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );

        builder.write_atomically(&bundle_dir, false).unwrap();

        // Tamper with manifest.json's semantic hash while keeping model file SHA-256 matching
        let manifest_path = bundle_dir.join("manifest.json");
        let mut manifest: RunBundleManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest.model.semantic_hash = "0000000000000000".into();
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(report
            .errors
            .iter()
            .any(|e| e.contains("model semantic hash mismatch")));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn interrupted_write_cleans_up_staging_and_leaves_no_target_dir() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_bundle_interrupted_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();
        let bundle_dir = temp_dir.join("should_not_exist_bundle");

        let env = BundleEnvironment::capture(vec![]);
        // Corrupted model bytes simulate a failure during the write staging process
        let builder = RunBundleBuilder::new(
            "run-interrupted",
            "fit",
            RunBundleStatus::Success,
            env,
            b"not valid json model".to_vec(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );

        let err = builder.write_atomically(&bundle_dir, false).unwrap_err();
        assert!(err.to_string().contains("invalid model package"));

        // Target directory must NOT exist
        assert!(
            !bundle_dir.exists(),
            "target bundle directory must not have been created"
        );

        // Staging directory must have been cleaned up
        let lingering_entries: Vec<_> = fs::read_dir(&temp_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert!(
            lingering_entries.is_empty(),
            "staging directories must be cleaned up on failure: {:?}",
            lingering_entries
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
