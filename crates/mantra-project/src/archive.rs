//! The project archive (issue #290, Stage 2; `docs/project-contract.md` section 7, form 3): a
//! directory holding a project's manifests and refs and every retained payload once, with the
//! payloads it does not hold declared by state. `withheld` is a payload the exporter kept back;
//! `external` is one kept at a declared locator outside the project. Neither is read here, and
//! the operations that would need one are listed by name, so a restricted archive never claims
//! what it cannot do. Import publishes the objects, then the manifests that name them, then the
//! refs, and verifies the result.

use crate::identity::Digest;
use crate::layout::*;
use crate::manifests::*;
use crate::run_record::RunRecord;
use crate::store::{
    id_from_file_stem, manifest_kinds, read_json, PayloadState, Store, StoreError,
    StoreVerification,
};
use crate::Recorder;
use mantra_jobs::write_json_atomically;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const PROJECT_ARCHIVE_SCHEMA: &str = "mantra.project-archive/v1alpha1";
pub const ARCHIVE_FILE: &str = "archive.json";

type Result<T> = std::result::Result<T, StoreError>;

/// What the archive holds, or declares, for one payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PayloadDisposition {
    Included,
    Withheld {
        reason: String,
    },
    External {
        locator: String,
        reason: String,
    },
    /// Not shipped: the filtered view's dataset, derived from its source after import.
    Derivable {
        view: String,
    },
    /// Not shipped: garbage collection removed it from the exporting project (section 18),
    /// and the import keeps that record.
    Collected {
        recorded_at: String,
        runs: Vec<String>,
    },
}

impl PayloadDisposition {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Included => "included",
            Self::Withheld { .. } => "withheld",
            Self::External { .. } => "external",
            Self::Derivable { .. } => "derivable",
            Self::Collected { .. } => "collected",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchivePayload {
    pub digest: Digest,
    pub disposition: PayloadDisposition,
    /// The manifests that name it.
    pub referenced_by: Vec<String>,
}

/// `archive.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra project archive")]
pub struct ArchiveManifest {
    /// Always `mantra.project-archive/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub project_name: String,
    pub refs_generation: u64,
    /// Manifest ids by listing name (`revisions`, `attempts`, ...).
    pub manifests: BTreeMap<String, Vec<String>>,
    pub payloads: Vec<ArchivePayload>,
    /// What a store imported from this archive cannot do, each with the payload state that
    /// stops it. Empty where every payload is included.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations_unavailable: Vec<String>,
    /// RFC 3339 UTC.
    pub exported_at: String,
    pub agent: Agent,
}

impl ArchiveManifest {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.schema_version != PROJECT_ARCHIVE_SCHEMA {
            return Err(format!("archive schema `{}`", self.schema_version));
        }
        mantra_jobs::JobId::parse(&self.project_id)?;
        let mut seen = BTreeSet::new();
        for payload in &self.payloads {
            payload.digest.validate()?;
            if !seen.insert(payload.digest.hex.as_str()) {
                return Err(format!("payload {} is listed twice", payload.digest));
            }
        }
        Ok(())
    }

    pub fn payload(&self, hex: &str) -> Option<&ArchivePayload> {
        self.payloads.iter().find(|p| p.digest.hex == hex)
    }
}

/// What to leave out of an export.
#[derive(Debug, Clone, Default)]
pub struct ExportOptions {
    /// Withhold every data payload (source and canonical events artifacts).
    pub withhold_data: bool,
    /// Payloads to declare external, by hex, with their locators.
    pub external: BTreeMap<String, String>,
}

fn io(path: &Path, error: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        error,
    }
}

fn copy_file(from: &Path, to: &Path) -> Result<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    // A plain copy a buffer at a time: never a clone of the file, which a filesystem may make
    // for `fs::copy` and which would make the archive share blocks with the store.
    let source = fs::File::open(from).map_err(|e| io(from, e))?;
    fs::File::create(to)
        .and_then(|target| Digest::copy_hashing(source, target))
        .map_err(|e| io(to, e))?;
    Ok(())
}

/// Writes the archive at `target` (which must not exist): staging directory, then one rename.
/// A payload the store holds as missing, altered or inaccessible refuses the export by name;
/// an exporter does not ship a damaged project as a whole one.
pub fn export_archive(
    store: &Store,
    target: &Path,
    options: &ExportOptions,
    recorder: &Recorder,
) -> Result<ArchiveManifest> {
    // Holds off a collection while the objects this copies are read.
    let _guard = store.publication_guard()?;
    if target.exists() {
        return Err(StoreError::Invalid(format!(
            "{} exists; export into a new directory",
            target.display()
        )));
    }
    let verification = store.verify()?;
    if let Some(check) = verification.manifests.iter().find(|m| !m.errors.is_empty()) {
        return Err(StoreError::Invalid(format!(
            "{} {} does not verify: {}",
            check.kind,
            check.id,
            check.errors.join("; ")
        )));
    }
    // Data payloads, for `withhold_data`.
    let mut data_payloads = BTreeSet::new();
    for id in store.list_ids(DATA_DIR)? {
        let data = store.data(&id)?;
        if matches!(data.kind, DataKind::CanonicalEvents | DataKind::SourceCsv) {
            data_payloads.insert(data.payload.hex.clone());
        }
    }
    for hex in options.external.keys() {
        if verification.payloads.iter().all(|p| p.digest.hex != *hex) {
            return Err(StoreError::Invalid(format!(
                "no manifest names payload {hex}; nothing to declare external"
            )));
        }
    }
    let mut payloads = Vec::new();
    for check in &verification.payloads {
        let hex = &check.digest.hex;
        let disposition = if let Some(locator) = options.external.get(hex) {
            PayloadDisposition::External {
                locator: locator.clone(),
                reason: "declared external at export".into(),
            }
        } else if options.withhold_data && data_payloads.contains(hex) {
            PayloadDisposition::Withheld {
                reason: "data withheld at export".into(),
            }
        } else {
            match &check.state {
                PayloadState::Present => PayloadDisposition::Included,
                PayloadState::Withheld { reason } => PayloadDisposition::Withheld {
                    reason: reason.clone(),
                },
                PayloadState::External { locator, reason } => PayloadDisposition::External {
                    locator: locator.clone(),
                    reason: reason.clone(),
                },
                PayloadState::Derivable { view } => {
                    PayloadDisposition::Derivable { view: view.clone() }
                }
                PayloadState::Collected { recorded_at, runs } => PayloadDisposition::Collected {
                    recorded_at: recorded_at.clone(),
                    runs: runs.clone(),
                },
                other => {
                    return Err(StoreError::Invalid(format!(
                        "payload {} is {} here (named by {}); an export does not ship a damaged project",
                        check.digest,
                        other.word(),
                        check.referenced_by.join(", ")
                    )));
                }
            }
        };
        payloads.push(ArchivePayload {
            digest: check.digest.clone(),
            disposition,
            referenced_by: check.referenced_by.clone(),
        });
    }
    let mut absent: BTreeMap<&str, &str> = payloads
        .iter()
        .filter(|p| {
            !matches!(
                p.disposition,
                PayloadDisposition::Included | PayloadDisposition::Derivable { .. }
            )
        })
        .map(|p| (p.digest.hex.as_str(), p.disposition.word()))
        .collect();
    // A derived dataset is available after import only when its source is shipped.
    for payload in &payloads {
        if let PayloadDisposition::Derivable { view } = &payload.disposition {
            let source = store.data(&store.view(view)?.source)?;
            if absent.contains_key(source.payload.hex.as_str()) {
                absent.insert(
                    payload.digest.hex.as_str(),
                    "not derivable: its source is not shipped",
                );
            }
        }
    }
    let mut operations_unavailable = Vec::new();
    let mut manifests: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (kind, listing, dir) in manifest_kinds() {
        let ids = store.list_ids(dir)?;
        if kind == "run" {
            for id in &ids {
                let run: RunRecord = store.run(id)?;
                let mut states: Vec<String> = Vec::new();
                for digest in run.digests() {
                    if let Some(word) = absent.get(digest.hex.as_str()) {
                        states.push(format!("{} is {word}", digest));
                    }
                }
                if !states.is_empty() {
                    operations_unavailable
                        .push(format!("materialize run {id}: {}", states.join(", ")));
                    if let Some(word) = absent.get(run.events.digest.hex.as_str()) {
                        operations_unavailable.push(format!(
                            "compare attempt {}: its events are {word}",
                            run.attempt_id
                        ));
                    }
                }
            }
        }
        if kind == "view" {
            for id in &ids {
                let view = store.view(id)?;
                if let Some(word) = absent.get(view.effective.digest.hex.as_str()) {
                    operations_unavailable.push(format!(
                        "submit a step on view {id}: its effective data is {word}"
                    ));
                }
            }
        }
        manifests.insert(listing.to_string(), ids);
    }
    let refs = store.refs()?;
    let manifest = ArchiveManifest {
        schema_version: PROJECT_ARCHIVE_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        project_name: store.project().name.clone(),
        refs_generation: refs.generation,
        manifests,
        payloads,
        operations_unavailable,
        exported_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
    };

    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let staging = parent.join(format!(
        "{}.staging.{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("archive"),
        std::process::id()
    ));
    let result = (|| -> Result<()> {
        fs::create_dir_all(&staging).map_err(|e| io(&staging, e))?;
        copy_file(
            &store.root().join(PROJECT_FILE),
            &staging.join(PROJECT_FILE),
        )?;
        copy_file(&store.root().join(REFS_FILE), &staging.join(REFS_FILE))?;
        for (_, _, dir) in manifest_kinds() {
            for id in store.list_ids(dir)? {
                let relative = manifest_path(dir, &id);
                copy_file(&store.root().join(&relative), &staging.join(&relative))?;
            }
        }
        for payload in &manifest.payloads {
            match &payload.disposition {
                PayloadDisposition::Included => {
                    let relative = Path::new(OBJECTS_DIR).join(payload.digest.object_path());
                    store.copy_object_to(&payload.digest, &staging.join(&relative))?;
                }
                PayloadDisposition::Withheld { reason } => {
                    write_marker(
                        &staging,
                        &payload.digest,
                        reason,
                        None,
                        &recorder.recorded_at,
                    )?;
                }
                PayloadDisposition::External { locator, reason } => write_marker(
                    &staging,
                    &payload.digest,
                    reason,
                    Some(locator.clone()),
                    &recorder.recorded_at,
                )?,
                // Derived from its source, which the archive ships, after import.
                PayloadDisposition::Derivable { .. } => {}
                PayloadDisposition::Collected { recorded_at, runs } => {
                    let marker = crate::store::CollectedMarker {
                        digest: payload.digest.clone(),
                        runs: runs.clone(),
                        recorded_at: recorded_at.clone(),
                    };
                    let path = staging
                        .join(COLLECTED_DIR)
                        .join(format!("{}.json", payload.digest.hex));
                    write_json_atomically(&path, &marker).map_err(|e| io(&path, e))?;
                }
            }
        }
        let path = staging.join(ARCHIVE_FILE);
        write_json_atomically(&path, &manifest).map_err(|e| io(&path, e))?;
        fs::rename(&staging, target).map_err(|e| io(target, e))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result?;
    Ok(manifest)
}

fn write_marker(
    root: &Path,
    digest: &Digest,
    reason: &str,
    locator: Option<String>,
    recorded_at: &str,
) -> Result<()> {
    let marker = crate::store::WithheldMarker {
        digest: digest.clone(),
        reason: reason.to_string(),
        recorded_at: recorded_at.to_string(),
        locator,
    };
    let path = root.join(WITHHELD_DIR).join(format!("{}.json", digest.hex));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    write_json_atomically(&path, &marker).map_err(|e| io(&path, e))
}

/// Reads an archive's manifest.
pub fn read_archive(archive: &Path) -> Result<ArchiveManifest> {
    let manifest: ArchiveManifest = read_json(&archive.join(ARCHIVE_FILE))?;
    manifest.validate().map_err(StoreError::Invalid)?;
    Ok(manifest)
}

/// Imports an archive into `into`: a new store of the archived project, or a merge into the
/// store already there, which must be the same project (a manifest that exists with other
/// bytes is a conflict, by name). Objects first, then manifests, then the refs the store does
/// not already name. A payload the archive holds whose bytes do not hash to its name is
/// refused. Returns the store and its verification, which names every withheld and external
/// payload.
pub fn import_archive(archive: &Path, into: &Path) -> Result<(Store, StoreVerification)> {
    let manifest = read_archive(archive)?;
    // Run records name files inside a bundle: one that names a path outside it is refused
    // before anything is written.
    let runs = archive.join(RUNS_DIR);
    if let Ok(entries) = fs::read_dir(&runs) {
        for entry in entries.flatten() {
            let path = entry.path();
            let record: RunRecord = read_json(&path)?;
            record.validate().map_err(|why| {
                StoreError::Invalid(format!("archive run record {}: {why}", path.display()))
            })?;
        }
    }
    let project: Project = read_json(&archive.join(PROJECT_FILE))?;
    if project.project_id != manifest.project_id {
        return Err(StoreError::Invalid(format!(
            "archive.json is project {} but project.json is {}",
            manifest.project_id, project.project_id
        )));
    }
    let store = if into.join(PROJECT_FILE).is_file() {
        let store = Store::open(into)?;
        if store.project().project_id != manifest.project_id {
            return Err(StoreError::Invalid(format!(
                "{} holds project {}; the archive is project {}",
                into.display(),
                store.project().project_id,
                manifest.project_id
            )));
        }
        store
    } else {
        fs::create_dir_all(into).map_err(|e| io(into, e))?;
        Store::init(into, project)?
    };
    // Objects before the manifests that name them, with no collection in between.
    let _guard = store.publication_guard()?;
    for payload in &manifest.payloads {
        match &payload.disposition {
            PayloadDisposition::Included => {
                let path = archive.join(OBJECTS_DIR).join(payload.digest.object_path());
                let actual = fs::File::open(&path)
                    .and_then(Digest::of_reader)
                    .map_err(|e| io(&path, e))?;
                if actual != payload.digest {
                    return Err(StoreError::Invalid(format!(
                        "archive payload {} is altered: its bytes hash to {}",
                        payload.digest, actual.hex
                    )));
                }
                store.publish_file(&path, Some(&payload.digest))?;
            }
            PayloadDisposition::Withheld { reason } => {
                if store.payload_state(&payload.digest) != PayloadState::Present {
                    store.withhold(&payload.digest, reason, &manifest.exported_at)?;
                }
            }
            PayloadDisposition::Derivable { .. } => {}
            PayloadDisposition::Collected { recorded_at, runs } => {
                if store.payload_state(&payload.digest) != PayloadState::Present {
                    store.record_collected(&payload.digest, runs, recorded_at)?;
                }
            }
            PayloadDisposition::External { locator, reason } => {
                if store.payload_state(&payload.digest) != PayloadState::Present {
                    store.withhold_external(
                        &payload.digest,
                        locator,
                        reason,
                        &manifest.exported_at,
                    )?;
                }
            }
        }
    }
    for (_, _, dir) in manifest_kinds() {
        let source = archive.join(dir);
        let entries = match fs::read_dir(&source) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(io(&source, error)),
        };
        let mut files: Vec<PathBuf> = entries
            .map(|e| e.map(|e| e.path()))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| io(&source, e))?;
        files.sort();
        for path in files {
            let Some(stem) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".json"))
            else {
                continue;
            };
            let id = id_from_file_stem(dir, stem);
            let bytes = fs::read(&path).map_err(|e| io(&path, e))?;
            store.write_manifest_bytes(dir, &id, &bytes)?;
        }
    }
    let archived_refs: ProjectRefs = read_json(&archive.join(REFS_FILE))?;
    store.update_refs(None, |refs| {
        for (name, target) in archived_refs.refs {
            refs.entry(name).or_insert(target);
        }
    })?;
    let verification = store.verify()?;
    Ok((store, verification))
}
