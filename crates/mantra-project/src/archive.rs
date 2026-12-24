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
    /// The exporter, with no user name: an archive leaves the machine it was made on.
    pub agent: Agent,
    /// The identifying fields this archive's copies hold back (issue #430), each with the copied
    /// manifests it changed. The exporting store keeps every field as it was recorded. Empty where
    /// the export changed nothing, and in an archive written before the field existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withheld_fields: Vec<WithheldField>,
    /// Identifying fields the archive ships as recorded because they sit inside a manifest whose
    /// id is a hash over its content: changing one would change the id every other record names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained_fields: Vec<RetainedField>,
}

/// The placeholder for an absolute path outside the project root in an archive's copy.
pub const WITHHELD_VALUE: &str = "<withheld>";

/// A field of a copied manifest that can identify a person or a machine.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub enum IdentifyingField {
    /// The recorded command line of an attempt or a run.
    #[serde(rename = "environment.cli_args")]
    EnvironmentCliArgs,
    /// The call a binding recorded for an attempt or a run.
    #[serde(rename = "environment.frontend.call")]
    EnvironmentFrontendCall,
    /// The recording user's name.
    #[serde(rename = "agent.user")]
    AgentUser,
    /// An analysis's recorded flags.
    #[serde(rename = "arguments")]
    AnalysisArguments,
}

/// How an archive's copy holds a field back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WithheldTreatment {
    /// Every absolute path is made relative to the project root where it lies under it, and is
    /// `<withheld>` where it does not.
    PathsRelativeOrWithheld,
    /// The field is left out.
    Dropped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WithheldField {
    pub field: IdentifyingField,
    pub treatment: WithheldTreatment,
    /// The copied manifests the treatment changed, by id; `archive` is the archive's own.
    pub manifests: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetainedField {
    pub field: IdentifyingField,
    /// The content-addressed manifests that hold it, by id.
    pub manifests: Vec<String>,
    pub reason: String,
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
        // A population's report names the source subjects a resample drew.
        if matches!(
            data.kind,
            DataKind::CanonicalEvents | DataKind::SourceCsv | DataKind::VirtualPopulationReport
        ) {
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
    let copies = ExportCopies::of(store)?;
    let mut withheld_fields = copies.withheld_fields();
    if recorder.agent.user.is_some() {
        withheld_fields.push(WithheldField {
            field: IdentifyingField::AgentUser,
            treatment: WithheldTreatment::Dropped,
            manifests: vec!["archive".into()],
        });
    }
    let manifest = ArchiveManifest {
        schema_version: PROJECT_ARCHIVE_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        project_name: store.project().name.clone(),
        refs_generation: refs.generation,
        manifests,
        payloads,
        operations_unavailable,
        exported_at: recorder.recorded_at.clone(),
        agent: Agent {
            frontend: recorder.agent.frontend.clone(),
            user: None,
        },
        withheld_fields,
        retained_fields: copies.retained_fields(),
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
                match copies.rewritten.get(&(dir, id.clone())) {
                    Some(bytes) => {
                        let path = staging.join(&relative);
                        if let Some(parent) = path.parent() {
                            fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
                        }
                        fs::write(&path, bytes).map_err(|e| io(&path, e))?;
                    }
                    None => copy_file(&store.root().join(&relative), &staging.join(&relative))?,
                }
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

/// What an export changes in its copies (issue #430): attempts and runs, whose ids are not hashes
/// over their content, have the absolute paths of their recorded command line and binding call
/// made project-relative or withheld; a content-addressed manifest is copied as it is and its
/// identifying fields are reported. Job records, the only place a hostname is kept, are never
/// copied.
struct ExportCopies {
    rewritten: BTreeMap<(&'static str, String), Vec<u8>>,
    changed: BTreeMap<IdentifyingField, Vec<String>>,
    retained: BTreeMap<IdentifyingField, Vec<String>>,
}

impl ExportCopies {
    fn of(store: &Store) -> Result<Self> {
        let mut roots = vec![store.root().to_path_buf()];
        if let Ok(canonical) = store.root().canonicalize() {
            if !roots.contains(&canonical) {
                roots.push(canonical);
            }
        }
        let mut copies = Self {
            rewritten: BTreeMap::new(),
            changed: BTreeMap::new(),
            retained: BTreeMap::new(),
        };
        for (kind, _, dir) in manifest_kinds() {
            for id in store.list_ids(dir)? {
                match kind {
                    "attempt" => {
                        let mut attempt = store.attempt(&id)?;
                        if copies.redact(&id, &mut attempt.environment, &roots) {
                            copies.rewrite(dir, &id, &attempt)?;
                        }
                    }
                    "run" => {
                        let mut run = store.run(&id)?;
                        if copies.redact(&id, &mut run.environment, &roots) {
                            copies.rewrite(dir, &id, &run)?;
                        }
                    }
                    _ => {
                        let path = store.root().join(manifest_path(dir, &id));
                        let value: serde_json::Value = read_json(&path)?;
                        if value
                            .get("agent")
                            .and_then(|agent| agent.get("user"))
                            .is_some_and(|user| !user.is_null())
                        {
                            copies.retain(IdentifyingField::AgentUser, &id);
                        }
                        let holds_path = value
                            .get("arguments")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(|arguments| {
                                arguments
                                    .iter()
                                    .filter_map(|a| a.as_str())
                                    .any(|argument| redact_argument(argument, &roots).is_some())
                            });
                        if holds_path {
                            copies.retain(IdentifyingField::AnalysisArguments, &id);
                        }
                    }
                }
            }
        }
        Ok(copies)
    }

    fn retain(&mut self, field: IdentifyingField, id: &str) {
        self.retained.entry(field).or_default().push(id.to_string());
    }

    /// Redacts `environment` in place; true where anything changed.
    fn redact(
        &mut self,
        id: &str,
        environment: &mut mantra_interop::bundle::BundleEnvironment,
        roots: &[PathBuf],
    ) -> bool {
        let mut changed = false;
        for argument in &mut environment.cli_args {
            if let Some(redacted) = redact_argument(argument, roots) {
                *argument = redacted;
                changed = true;
            }
        }
        if changed {
            self.changed
                .entry(IdentifyingField::EnvironmentCliArgs)
                .or_default()
                .push(id.to_string());
        }
        if let Some(frontend) = environment.frontend.as_mut() {
            let call = redact_call(&frontend.call, roots);
            if call != frontend.call {
                frontend.call = call;
                self.changed
                    .entry(IdentifyingField::EnvironmentFrontendCall)
                    .or_default()
                    .push(id.to_string());
                changed = true;
            }
        }
        changed
    }

    fn rewrite<T: Serialize>(&mut self, dir: &'static str, id: &str, value: &T) -> Result<()> {
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| StoreError::Parse {
            path: PathBuf::from(manifest_path(dir, id)),
            error: e.to_string(),
        })?;
        bytes.push(b'\n');
        self.rewritten.insert((dir, id.to_string()), bytes);
        Ok(())
    }

    fn withheld_fields(&self) -> Vec<WithheldField> {
        self.changed
            .iter()
            .map(|(field, manifests)| WithheldField {
                field: *field,
                treatment: WithheldTreatment::PathsRelativeOrWithheld,
                manifests: manifests.clone(),
            })
            .collect()
    }

    fn retained_fields(&self) -> Vec<RetainedField> {
        self.retained
            .iter()
            .map(|(field, manifests)| RetainedField {
                field: *field,
                manifests: manifests.clone(),
                reason: "the manifest's id is a hash over its content; changing the field would \
                         change the id other records name"
                    .into(),
            })
            .collect()
    }
}

/// Whether `text` is an absolute path on any platform a project is recorded on.
fn is_absolute_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    text.starts_with('/')
        || text.starts_with('\\')
        || (bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'\\' | b'/'))
}

/// An absolute path made relative to the project root it lies under, written with `/` whatever
/// the platform that recorded it (an archive is read elsewhere), or `<withheld>`.
fn redact_path(text: &str, roots: &[PathBuf]) -> String {
    for root in roots {
        if let Ok(relative) = Path::new(text).strip_prefix(root) {
            let parts: Vec<String> = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect();
            return if parts.is_empty() {
                ".".into()
            } else {
                parts.join("/")
            };
        }
    }
    WITHHELD_VALUE.into()
}

/// The archive's copy of one command-line argument, or `None` where it holds no absolute path:
/// a path argument, or a `--flag=PATH`.
fn redact_argument(argument: &str, roots: &[PathBuf]) -> Option<String> {
    if is_absolute_path(argument) {
        return Some(redact_path(argument, roots));
    }
    let (flag, value) = argument.split_once('=')?;
    is_absolute_path(value).then(|| format!("{flag}={}", redact_path(value, roots)))
}

/// The archive's copy of a binding's recorded call: every quoted absolute path redacted.
fn redact_call(call: &str, roots: &[PathBuf]) -> String {
    let mut out = String::with_capacity(call.len());
    let mut rest = call;
    while let Some(open) = rest.find(['"', '\'']) {
        let quote = rest[open..].chars().next().unwrap_or('"');
        out.push_str(&rest[..=open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find(quote) else {
            out.push_str(after);
            return out;
        };
        let inner = &after[..close];
        if is_absolute_path(inner) {
            out.push_str(&redact_path(inner, roots));
        } else {
            out.push_str(inner);
        }
        out.push(quote);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Two copies of an attempt or a run that differ only in their recorded environment: the
/// exporter's store and its archive's redacted copy (issue #430).
fn same_but_environment(existing: &[u8], incoming: &[u8]) -> bool {
    let parse = |bytes: &[u8]| -> Option<serde_json::Value> {
        let mut value: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        value.as_object_mut()?.remove("environment");
        Some(value)
    };
    matches!((parse(existing), parse(incoming)), (Some(a), Some(b)) if a == b)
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
            // An archive whose copies withheld identifying fields merges back into the store it
            // came from: that store keeps its own attempt or run as recorded.
            let redacted = !manifest.withheld_fields.is_empty()
                && (dir == ATTEMPTS_DIR || dir == RUNS_DIR)
                && store.manifest_exists(dir, &id);
            if redacted {
                let existing = store.root().join(manifest_path(dir, &id));
                let existing = fs::read(&existing).map_err(|e| io(&existing, e))?;
                if existing != bytes && same_but_environment(&existing, &bytes) {
                    continue;
                }
            }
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
