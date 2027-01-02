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

/// The artifact kind a fit's estimates are written under (any latent structure).
pub const FIT_ESTIMATES_KIND: &str = "fit_estimates";
/// The artifact kind a stage result is written under (issue #305).
pub const FIT_STAGE_RESULT_KIND: &str = "fit_stage_result";
/// The artifact kind a deterministic mechanistic calibration's result is written under (issue
/// #329). It is a run's one fit result, so a reader finds it and refuses it by its objective's
/// name (`mantra_fit::stage::FitDocument`), never misses it or reads another artifact instead.
pub const QSP_FIT_RESULT_KIND: &str = "qsp_fit_result";

/// Whether an artifact of `kind` holds a run's fit result: a fit's estimates, a stage result or a
/// QSP calibration result.
pub fn is_fit_result_kind(kind: &str) -> bool {
    matches!(
        kind,
        FIT_ESTIMATES_KIND | FIT_STAGE_RESULT_KIND | QSP_FIT_RESULT_KIND
    )
}

/// The one artifact of `artifacts` that holds a fit's result, by its kind (issue #339): a
/// `fit_estimates`, a `fit_stage_result` or a `qsp_fit_result` (issue #329). A run with none has no fit to read, and a run with
/// more than one (a pipeline's stages) names no single fit: each is refused by name, so a reader
/// never picks one. `kind` and `path` read an entry (a bundle manifest's or a project run's).
pub fn the_fit_artifact<A>(
    artifacts: &[A],
    kind: impl Fn(&A) -> &str,
    path: impl Fn(&A) -> &str,
) -> std::result::Result<&A, String> {
    let found: Vec<&A> = artifacts
        .iter()
        .filter(|a| is_fit_result_kind(kind(a)))
        .collect();
    match found.as_slice() {
        [one] => Ok(one),
        [] => Err(format!(
            "no fit result (an artifact of kind `{FIT_ESTIMATES_KIND}`, \
             `{FIT_STAGE_RESULT_KIND}` or `{QSP_FIT_RESULT_KIND}`)"
        )),
        many => Err(format!(
            "{} fit results ({}), so no single fit; read one stage's result instead",
            many.len(),
            many.iter().map(|a| path(a)).collect::<Vec<_>>().join(", ")
        )),
    }
}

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

    /// The manifest this builder's bytes describe, with every digest, count and compilation
    /// notice computed and nothing written: what `write_atomically` writes as `manifest.json`,
    /// and what a project run record is made from (issue #274) when the payloads go to a store
    /// instead of a directory.
    pub fn manifest(&self, created_at: String) -> Result<RunBundleManifest> {
        let model_sha256 = compute_sha256(&self.model_bytes);
        let model_package: ModelPackage = serde_json::from_slice(&self.model_bytes)
            .map_err(|e| MantraError::Validation(format!("invalid model package: {e}")))?;
        let semantic_hash = model_package.semantic_hash()?;
        let model_id = model_package.scientific_model.id.0.clone();
        let compilation_notices = model_package.compile()?.compilation_notices();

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

        let policy_sha256 = compute_sha256(&self.runtime_policy_bytes);

        let artifacts = self
            .artifacts
            .iter()
            .map(|art| BundleArtifactEntry {
                name: art.name.clone(),
                path: art.path.clone(),
                kind: art.kind.clone(),
                sha256: compute_sha256(&art.bytes),
                size_bytes: art.bytes.len() as u64,
            })
            .collect();

        Ok(RunBundleManifest {
            schema_version: RUN_BUNDLE_SCHEMA.to_string(),
            bundle_id: self.bundle_id.clone(),
            created_at,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            command: self.command.clone(),
            status: self.status,
            environment: self.environment.clone(),
            model: BundleModelEntry {
                path: self.model_relative_path.clone(),
                model_id,
                semantic_hash,
                sha256: model_sha256,
                size_bytes: self.model_bytes.len() as u64,
                compilation_notices,
            },
            events: BundleEventsEntry {
                path: self.events_relative_path.clone(),
                sha256: events_sha256,
                size_bytes: self.events_bytes.len() as u64,
                record_count,
                subject_count,
            },
            runtime_policy: BundleFileEntry {
                path: self.runtime_policy_relative_path.clone(),
                sha256: policy_sha256,
                size_bytes: self.runtime_policy_bytes.len() as u64,
            },
            artifacts,
            warnings_count: self.warnings_count,
            failures_count: self.failures_count,
        })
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
        let created_at = self
            .created_at
            .clone()
            .unwrap_or_else(|| format_utc_rfc3339(std::time::SystemTime::now()));
        publish_directory_atomically(target_dir, overwrite, |staging_dir| {
            let manifest = self.manifest(created_at)?;

            // 1. Write Model
            write_file_with_parents(
                &staging_dir.join(&self.model_relative_path),
                &self.model_bytes,
            )?;
            // 2. Write Events
            write_file_with_parents(
                &staging_dir.join(&self.events_relative_path),
                &self.events_bytes,
            )?;
            // 3. Write Runtime Policy
            write_file_with_parents(
                &staging_dir.join(&self.runtime_policy_relative_path),
                &self.runtime_policy_bytes,
            )?;
            // 4. Write Artifacts
            for art in &self.artifacts {
                write_file_with_parents(&staging_dir.join(&art.path), &art.bytes)?;
            }
            // 5. Write Manifest
            let manifest_bytes = serde_json::to_vec_pretty(&manifest)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            write_file_with_parents(&staging_dir.join("manifest.json"), &manifest_bytes)?;
            Ok(manifest)
        })
    }
}

/// Publishes a directory whole or not at all: `fill` writes into an adjacent staging directory
/// `<target>.staging.<pid>.<nanos>`, which an atomic rename then makes `target_dir`. An error or
/// an early return removes the staging directory and leaves `target_dir` as it was. An existing
/// target is refused unless `overwrite`. What a run bundle and an evidence export (issue #328)
/// are written by.
pub fn publish_directory_atomically<T>(
    target_dir: &Path,
    overwrite: bool,
    fill: impl FnOnce(&Path) -> Result<T>,
) -> Result<T> {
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
    impl Drop for StagingGuard<'_> {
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

    let written = fill(&staging_dir)?;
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
        fs::rename(&staging_dir, target_dir)
            .map_err(|e| MantraError::Io(format!("failed to commit staging directory: {e}")))?;
    }
    guard.active = false;
    Ok(written)
}

/// Writes one file of a staged directory, its parent directories made, synced to disk.
pub fn write_file_with_parents(dest: &Path, bytes: &[u8]) -> Result<()> {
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

/// A new run bundle id: `run-<yyyymmddhhmmss UTC>-<4 hex>`. The hex mixes the sub-second time,
/// the process and a per-process counter, so bundles written within one second, by one process
/// or several, are told apart when a project ingests them (a fit and its simulation made in one
/// second shared an id when it was the time alone, issue #87). Uniqueness within a root is still
/// what an id promises; a project refuses a run id it already holds with other content.
pub fn new_bundle_id() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = std::time::SystemTime::now();
    let nanos = now
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mixed = (nanos ^ (u64::from(std::process::id()) << 20) ^ count.rotate_left(40))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!(
        "run-{}-{:04x}",
        format_utc_rfc3339(now).replace(['-', ':', 'T', 'Z'], ""),
        (mixed >> 48) & 0xffff
    )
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

/// Every entry under `base` that is not a directory, `/`-separated and relative to it, in
/// directory order: what a verifier compares with the files a manifest tracks.
pub fn relative_files(base: &Path) -> std::io::Result<Vec<String>> {
    let mut files = Vec::new();
    collect_relative_files(base, base, &mut files)?;
    Ok(files)
}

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
        } else {
            // Every other entry is listed, not only regular files: a dangling link or any
            // other entry the manifest does not track is then reported as untracked.
            if let Ok(rel) = path.strip_prefix(base) {
                // Manifest paths are `/`-separated on every platform.
                let parts: Vec<_> = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect();
                out.push(parts.join("/"));
            }
        }
    }
    Ok(())
}

/// A path a manifest names inside its bundle: relative, and made only of ordinary
/// components, so reading or materializing it never leaves the bundle directory.
pub fn safe_relative_path(path: &str) -> std::result::Result<(), String> {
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

fn check_single_file(
    bundle_dir: &Path,
    rel_path: &str,
    expected_sha: &str,
    expected_size: u64,
    tracked_files: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
    verified_files: &mut usize,
) -> Option<Vec<u8>> {
    if let Err(why) = safe_relative_path(rel_path) {
        errors.push(format!("declared file '{rel_path}' {why}"));
        return None;
    }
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

/// Cryptographically verifies a run bundle directory.
///
/// Ensures:
/// 1. `manifest.json` exists, parses, and matches schema version `mantra.run-bundle/v1alpha1`.
/// 2. Every declared file exists, matches its recorded byte length, and matches its recorded SHA-256 hash.
/// 3. The model package matches the manifest model ID and canonical scientific hash.
/// 4. The canonical event document matches the manifest record count and subject count.
/// 5. No untracked or rogue files exist anywhere within the bundle directory.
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
    match relative_files(bundle_dir) {
        Err(e) => errors.push(format!("failed to scan bundle directory: {e}")),
        Ok(actual_files) => {
            for file in actual_files {
                if !tracked_files.contains(&file) {
                    errors.push(format!("untracked file found in bundle: '{file}'"));
                }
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

    #[test]
    fn a_path_of_a_manifest_stays_in_its_bundle() {
        for (path, why) in [
            ("", "empty"),
            ("model\\package.json", "backslash"),
            ("./model/package.json", "`.`"),
            ("model/../../package.json", "`..`"),
            ("/model/package.json", "absolute"),
        ] {
            let said = safe_relative_path(path).unwrap_err();
            assert!(said.contains(why), "{path:?}: {said}");
        }
        assert_eq!(safe_relative_path("model/package.json"), Ok(()));
    }

    #[test]
    fn bundle_ids_made_in_one_second_are_told_apart() {
        let ids: Vec<String> = (0..64).map(|_| new_bundle_id()).collect();
        let distinct: std::collections::BTreeSet<&String> = ids.iter().collect();
        assert_eq!(distinct.len(), ids.len(), "{ids:?}");
        for id in &ids {
            let rest = id.strip_prefix("run-").unwrap();
            let (time, hex) = rest.split_once('-').unwrap();
            assert_eq!(time.len(), 14);
            assert!(time.chars().all(|c| c.is_ascii_digit()));
            assert_eq!(hex.len(), 4);
            assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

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
    fn a_run_names_its_one_fit_artifact_and_refuses_none_or_several() {
        let entry = |kind: &str, path: &str| (kind.to_string(), path.to_string());
        let kind = |a: &(String, String)| a.0.clone();
        let read = |artifacts: &[(String, String)]| {
            the_fit_artifact(artifacts, |a| a.0.as_str(), |a| a.1.as_str()).map(kind)
        };
        let estimates = entry(FIT_ESTIMATES_KIND, "estimates.json");
        let stage = entry(FIT_STAGE_RESULT_KIND, "stage-result.json");
        let other = entry("population_evaluation", "subject-results.json");
        assert_eq!(
            read(&[other.clone(), estimates.clone()]).unwrap(),
            FIT_ESTIMATES_KIND
        );
        assert_eq!(
            read(&[stage.clone(), other.clone()]).unwrap(),
            FIT_STAGE_RESULT_KIND
        );
        let none = read(std::slice::from_ref(&other)).unwrap_err();
        assert!(none.contains("no fit result"), "{none}");
        let several = read(&[stage, entry(FIT_STAGE_RESULT_KIND, "stage-2.json")]).unwrap_err();
        assert!(
            several.contains("2 fit results (stage-result.json, stage-2.json)"),
            "{several}"
        );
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
    fn verify_names_a_model_that_is_json_but_no_package_and_a_directory_it_cannot_scan() {
        let temp_dir = scratch("json_no_package");
        let bundle_dir = temp_dir.join("bundle");
        RunBundleBuilder::new(
            "run-unreadable",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .with_artifact("note", "extra/note.json", "note", b"{}".to_vec())
        .write_atomically(&bundle_dir, false)
        .unwrap();
        // The model file is valid JSON that is no model package, with its digest kept current, so
        // the finding is the deserialization and not a hash.
        let manifest_path = bundle_dir.join("manifest.json");
        let mut manifest: RunBundleManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        fs::write(bundle_dir.join(&manifest.model.path), b"{}").unwrap();
        manifest.model.sha256 = compute_sha256(b"{}");
        manifest.model.size_bytes = 2;
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.contains("failed to deserialize model package")),
            "{:?}",
            report.errors
        );
        assert!(
            !report.errors.iter().any(|e| e.contains("sha256")),
            "{:?}",
            report.errors
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let extra = bundle_dir.join("extra");
            fs::set_permissions(&extra, fs::Permissions::from_mode(0o000)).unwrap();
            let report = verify_run_bundle(&bundle_dir).unwrap();
            fs::set_permissions(&extra, fs::Permissions::from_mode(0o755)).unwrap();
            let scan_failed = report
                .errors
                .iter()
                .any(|e| e.contains("failed to scan bundle directory"));
            // A superuser reads the directory regardless; everyone else gets the finding.
            assert!(
                scan_failed || fs::read_dir(&extra).is_ok(),
                "{:?}",
                report.errors
            );
        }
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

    /// A scratch directory unique to the test and the process, emptied on entry.
    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("test_bundle_{label}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture_bytes(name: &str) -> Vec<u8> {
        fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures")
                .join(name),
        )
        .expect("fixture must exist")
    }

    /// Writes the one-compartment sample bundle under `dir/bundle` and returns its directory.
    fn write_sample(dir: &Path, with_artifact: bool) -> PathBuf {
        let bundle_dir = dir.join("bundle");
        let mut builder = RunBundleBuilder::new(
            "run-sample",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        );
        if with_artifact {
            builder =
                builder.with_artifact("estimates", "out/estimates.json", "fit", b"{}".to_vec());
        }
        builder.write_atomically(&bundle_dir, false).unwrap();
        bundle_dir
    }

    fn edit_manifest(bundle_dir: &Path, edit: impl FnOnce(&mut RunBundleManifest)) {
        let path = bundle_dir.join("manifest.json");
        let mut manifest: RunBundleManifest =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        edit(&mut manifest);
        fs::write(path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    }

    /// The sample model with its structural component list emptied: valid JSON for a package,
    /// refused by the compiler.
    fn uncompilable_model_bytes() -> Vec<u8> {
        let mut model: serde_json::Value = serde_json::from_slice(&sample_model_bytes()).unwrap();
        model["scientific_model"]["components"] = serde_json::json!([]);
        serde_json::to_vec(&model).unwrap()
    }

    #[test]
    fn compute_sha256_matches_the_published_test_vectors() {
        assert_eq!(
            compute_sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            compute_sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn capture_records_the_host_the_arguments_and_no_frontend() {
        let env = BundleEnvironment::capture(vec!["mantra".into(), "fit".into()]);
        assert_eq!(env.os, std::env::consts::OS);
        assert_eq!(env.arch, std::env::consts::ARCH);
        assert_eq!(env.cli_args, vec!["mantra".to_string(), "fit".to_string()]);
        assert_eq!(env.frontend, None);
        assert!(env.rustc_version.starts_with("rustc "));
    }

    #[test]
    fn builder_defaults_and_setters_land_in_the_manifest() {
        let dir = scratch("builder");
        let bundle_dir = dir.join("b");
        let manifest = RunBundleBuilder::new(
            "run-b",
            "simulate",
            RunBundleStatus::Partial,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .with_counts(3, 2)
        .write_atomically(&bundle_dir, false)
        .unwrap();
        assert_eq!(manifest.status, RunBundleStatus::Partial);
        assert_eq!((manifest.warnings_count, manifest.failures_count), (3, 2));
        assert_eq!(manifest.model.path, "model/package.json");
        assert_eq!(manifest.events.path, "events.json");
        assert_eq!(manifest.runtime_policy.path, "runtime-policy.json");
        assert_eq!(manifest.model.size_bytes, sample_model_bytes().len() as u64);
        assert_eq!(manifest.model.sha256, compute_sha256(&sample_model_bytes()));
        // Without a stated time the bundle is stamped with the clock, in RFC 3339 UTC form.
        assert_eq!(manifest.created_at.len(), "2026-09-04T12:00:00Z".len());
        assert!(manifest.created_at.ends_with('Z'));
        let doc: CanonicalEventDocument = serde_json::from_slice(&sample_events_bytes()).unwrap();
        assert_eq!(manifest.events.record_count, doc.records.len());
        let on_disk: RunBundleManifest =
            serde_json::from_slice(&fs::read(bundle_dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(on_disk, manifest);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn overwrite_replaces_the_old_bundle_and_leaves_no_tombstone() {
        let dir = scratch("overwrite");
        let bundle_dir = write_sample(&dir, true);
        assert!(bundle_dir.join("out/estimates.json").exists());
        // The replacement has no artifact: nothing of the old bundle may survive in the target.
        RunBundleBuilder::new(
            "run-second",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .write_atomically(&bundle_dir, true)
        .unwrap();
        assert!(!bundle_dir.join("out/estimates.json").exists());
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(report.valid, "{:?}", report.errors);
        assert_eq!(report.bundle_id, "run-second");
        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            entries,
            vec!["bundle".to_string()],
            "no staging or tombstone"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// The old directory has been moved aside when the new one cannot take its place, and comes back.
    #[test]
    fn a_directory_that_cannot_be_put_in_place_leaves_the_old_one_there() {
        let dir = scratch("lost_staging");
        let target = dir.join("b");
        let write = |lose: bool| {
            publish_directory_atomically(&target, true, |staging| {
                write_file_with_parents(&staging.join("kept"), b"old")?;
                if lose {
                    fs::remove_dir_all(staging).unwrap();
                }
                Ok(())
            })
        };
        let first = write(true).unwrap_err().to_string();
        assert!(first.contains("failed to commit"), "{first}");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        write(false).unwrap();
        let second = write(true).unwrap_err().to_string();
        assert!(second.contains("failed to commit"), "{second}");
        assert_eq!(fs::read(target.join("kept")).unwrap(), b"old");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "no tombstone");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_invalid_event_document_is_refused_and_leaves_nothing_behind() {
        let dir = scratch("bad_events");
        let bundle_dir = dir.join("b");
        let err = RunBundleBuilder::new(
            "run-bad-events",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            b"[1, 2]".to_vec(),
            sample_policy_bytes(),
        )
        .write_atomically(&bundle_dir, false)
        .unwrap_err();
        assert!(err.to_string().contains("invalid event document"), "{err}");
        assert!(!bundle_dir.exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "staging removed");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_model_that_parses_but_does_not_compile_is_refused() {
        let dir = scratch("uncompilable");
        let bundle_dir = dir.join("b");
        let result = RunBundleBuilder::new(
            "run-uncompilable",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            uncompilable_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .write_atomically(&bundle_dir, false);
        // It is the compiler that refuses it, not the package parser.
        let message = result.unwrap_err().to_string();
        assert!(!message.contains("invalid model package"), "{message}");
        assert!(!bundle_dir.exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "staging removed");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_reports_a_missing_directory_as_invalid_without_a_bundle_id() {
        let dir = scratch("nodir");
        let missing = dir.join("absent");
        let report = verify_run_bundle(&missing).unwrap();
        assert!(!report.valid);
        assert_eq!(report.bundle_id, "");
        assert_eq!(report.verified_files, 0);
        assert_eq!(
            report.errors,
            vec![format!(
                "bundle directory does not exist or is not a directory: '{}'",
                missing.display()
            )]
        );
        // A file where the directory should be is the same refusal.
        let file = dir.join("file.txt");
        fs::write(&file, b"x").unwrap();
        let report = verify_run_bundle(&file).unwrap();
        assert!(!report.valid);
        assert!(report.errors[0].contains("not a directory"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_reports_a_missing_or_unparseable_manifest() {
        let dir = scratch("manifest");
        let report = verify_run_bundle(&dir).unwrap();
        assert!(!report.valid);
        assert_eq!(
            report.errors,
            vec!["manifest.json is missing from bundle directory".to_string()]
        );

        fs::write(dir.join("manifest.json"), b"{ not json").unwrap();
        let report = verify_run_bundle(&dir).unwrap();
        assert!(!report.valid);
        assert_eq!(report.verified_files, 0);
        assert!(report.errors[0].starts_with("failed to parse manifest.json:"));

        // A manifest that is a directory exists but cannot be read.
        fs::remove_file(dir.join("manifest.json")).unwrap();
        fs::create_dir(dir.join("manifest.json")).unwrap();
        let report = verify_run_bundle(&dir).unwrap();
        assert!(!report.valid);
        assert!(report.errors[0].starts_with("failed to read manifest.json:"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_refuses_an_unknown_schema_version_and_still_checks_the_files() {
        let dir = scratch("schema");
        let bundle_dir = write_sample(&dir, false);
        edit_manifest(&bundle_dir, |m| {
            m.schema_version = "mantra.run-bundle/v0".into()
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(
            report.errors,
            vec![format!(
                "unsupported schema version 'mantra.run-bundle/v0', expected '{RUN_BUNDLE_SCHEMA}'"
            )]
        );
        assert_eq!(report.verified_files, 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_a_model_id_that_differs_from_the_package() {
        let dir = scratch("model_id");
        let bundle_dir = write_sample(&dir, false);
        edit_manifest(&bundle_dir, |m| {
            m.model.model_id = "some-other-model".into()
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(report.errors[0].starts_with(
            "model ID mismatch: manifest declared 'some-other-model', model package contains '"
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_compilation_notices_that_differ_from_the_bundled_model() {
        let dir = scratch("notices");
        let bundle_dir = dir.join("b");
        let manifest = RunBundleBuilder::new(
            "run-five",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            fixture_bytes("mammillary_five_compartment.model.json"),
            fixture_bytes("mammillary_five_compartment.events.json"),
            sample_policy_bytes(),
        )
        .write_atomically(&bundle_dir, false)
        .unwrap();
        // The notice the compiler resolved is carried, and verification agrees with it.
        assert_eq!(manifest.model.compilation_notices.len(), 1);
        assert_eq!(
            manifest.model.compilation_notices[0].peripheral_count,
            Some(4)
        );
        assert!(verify_run_bundle(&bundle_dir).unwrap().valid);

        edit_manifest(&bundle_dir, |m| m.model.compilation_notices.clear());
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(report.errors.len(), 1);
        assert!(report.errors[0].starts_with("model compilation notices mismatch"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_a_model_file_that_is_not_a_model_package() {
        let dir = scratch("model_junk");
        let bundle_dir = write_sample(&dir, false);
        let junk = b"[]".to_vec();
        fs::write(bundle_dir.join("model/package.json"), &junk).unwrap();
        edit_manifest(&bundle_dir, |m| {
            m.model.sha256 = compute_sha256(&junk);
            m.model.size_bytes = junk.len() as u64;
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(report.errors[0].starts_with("failed to deserialize model package:"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_a_model_that_parses_but_no_longer_compiles() {
        let dir = scratch("model_uncompilable");
        let bundle_dir = write_sample(&dir, false);
        let bytes = uncompilable_model_bytes();
        fs::write(bundle_dir.join("model/package.json"), &bytes).unwrap();
        edit_manifest(&bundle_dir, |m| {
            m.model.sha256 = compute_sha256(&bytes);
            m.model.size_bytes = bytes.len() as u64;
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.starts_with("failed to compile model package:")),
            "{:?}",
            report.errors
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_event_counts_that_differ_from_the_document() {
        let dir = scratch("event_counts");
        let bundle_dir = write_sample(&dir, false);
        let doc: CanonicalEventDocument = serde_json::from_slice(&sample_events_bytes()).unwrap();
        let records = doc.records.len();
        let subjects = doc
            .records
            .iter()
            .map(|r| &r.subject)
            .collect::<BTreeSet<_>>()
            .len();
        edit_manifest(&bundle_dir, |m| {
            m.events.record_count += 1;
            m.events.subject_count += 2;
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(
            report.errors,
            vec![
                format!(
                    "record count mismatch in events: manifest declared {}, document contains {records}",
                    records + 1
                ),
                format!(
                    "subject count mismatch in events: manifest declared {}, document contains {subjects}",
                    subjects + 2
                ),
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_an_events_file_that_is_not_an_event_document() {
        let dir = scratch("events_junk");
        let bundle_dir = write_sample(&dir, false);
        let junk = b"{\"records\": 3}".to_vec();
        fs::write(bundle_dir.join("events.json"), &junk).unwrap();
        edit_manifest(&bundle_dir, |m| {
            m.events.sha256 = compute_sha256(&junk);
            m.events.size_bytes = junk.len() as u64;
        });
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(report.errors[0].starts_with("failed to deserialize event document:"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_a_size_that_differs_even_when_the_digest_is_declared_right() {
        let dir = scratch("size");
        let bundle_dir = write_sample(&dir, true);
        edit_manifest(&bundle_dir, |m| m.artifacts[0].size_bytes = 99);
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(
            report.errors,
            vec![
                "file size mismatch for 'out/estimates.json': manifest declared 99 bytes, got 2 bytes"
                    .to_string()
            ]
        );
        assert_eq!(report.verified_files, 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_names_a_declared_file_that_cannot_be_read() {
        let dir = scratch("unreadable");
        let bundle_dir = write_sample(&dir, true);
        // A directory stands where the artifact should be: it exists, but is no file to hash.
        fs::remove_file(bundle_dir.join("out/estimates.json")).unwrap();
        fs::create_dir(bundle_dir.join("out/estimates.json")).unwrap();
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.starts_with("failed to read declared file 'out/estimates.json':")),
            "{:?}",
            report.errors
        );
        assert_eq!(
            report.verified_files, 3,
            "an unreadable file is not counted verified"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_finds_an_untracked_file_in_a_subdirectory() {
        let dir = scratch("nested_rogue");
        let bundle_dir = write_sample(&dir, true);
        fs::create_dir_all(bundle_dir.join("out/deep")).unwrap();
        fs::write(bundle_dir.join("out/deep/extra.txt"), b"x").unwrap();
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(!report.valid);
        assert_eq!(
            report.errors,
            vec!["untracked file found in bundle: 'out/deep/extra.txt'".to_string()]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bundle_is_written_under_parent_directories_that_do_not_exist_yet() {
        let dir = scratch("nested_target");
        let bundle_dir = dir.join("runs/2026/bundle");
        RunBundleBuilder::new(
            "run-nested",
            "fit",
            RunBundleStatus::Success,
            BundleEnvironment::capture(vec![]),
            sample_model_bytes(),
            sample_events_bytes(),
            sample_policy_bytes(),
        )
        .write_atomically(&bundle_dir, false)
        .unwrap();
        assert!(bundle_dir.join("manifest.json").exists());
        let report = verify_run_bundle(&bundle_dir).unwrap();
        assert!(report.valid, "{:?}", report.errors);
        // Only the bundle and its parents were made: no staging directory beside it.
        let beside: Vec<String> = fs::read_dir(bundle_dir.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(beside, vec!["bundle".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }
}
