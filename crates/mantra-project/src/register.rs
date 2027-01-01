//! Registration: the operations that turn bytes, bundles and job directories into manifests in
//! a store, in the order the contract fixes (objects, then the manifests that name them, then
//! refs). The CLI's `mantra project` arms and its bundle-writing site are thin over these.

use crate::built::{register_build, BuildFiles, BuildOrigin, WrittenModel};
use crate::fingerprint::{analysis_fingerprint, ResolvedAnalysis};
use crate::identity::Digest;
use crate::layout::*;
use crate::manifests::*;
use crate::provenance::{Capture, Derivation};
use crate::run_record::RunRecord;
use crate::store::{read_json, ManifestWrite, PayloadState, Store, StoreError};
use mantra_interop::bundle::{
    verify_run_bundle, BundleArtifactEntry, BundleEnvironment, RunBundleBuilder, RunBundleManifest,
    RunBundleStatus,
};
use mantra_jobs::{job_state, JobFiles, JobId, JobResult, JobState};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

type Result<T> = std::result::Result<T, StoreError>;

/// The message of a job's terminal failure event, where its command ended failed.
fn failure_message(job_dir: &Path) -> Option<String> {
    let mut tail = mantra_jobs::ProgressTail::new(1);
    tail.read_from(&job_dir.join(mantra_jobs::record::PROGRESS_FILE))
        .ok()?;
    tail.outcome
        .filter(|event| event.status == mantra_jobs::progress_event::Status::Failed)
        .and_then(|event| event.message)
}

/// Who records and when: the agent the manifests carry and the RFC 3339 time they are stamped.
#[derive(Debug, Clone)]
pub struct Recorder {
    pub agent: Agent,
    pub recorded_at: String,
}

/// Validates and publishes a model package and records its revision. The same bytes recorded
/// again under another derivation are another revision sharing the one object.
pub fn register_model(
    store: &Store,
    model_bytes: &[u8],
    derivation: Derivation,
    capture: Capture,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    register(
        store,
        model_bytes,
        derivation,
        capture,
        note,
        None,
        recorder,
    )
}

/// Registers a model a build of a document made (`built.rs`).
pub(crate) fn register_built(
    store: &Store,
    model_bytes: &[u8],
    derivation: Derivation,
    capture: Capture,
    built: Option<BuildOrigin>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    register(
        store,
        model_bytes,
        derivation,
        capture,
        None,
        built,
        recorder,
    )
}

fn register(
    store: &Store,
    model_bytes: &[u8],
    derivation: Derivation,
    capture: Capture,
    note: Option<String>,
    built: Option<BuildOrigin>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let package = mantra_model::load_model_package(model_bytes)
        .map_err(|e| StoreError::Invalid(format!("model package: {e}")))?
        .package;
    let entry = ModelEntry {
        digest: Digest::of_bytes(model_bytes),
        model_id: package.scientific_model.id.0.clone(),
        semantic_hash: package
            .semantic_hash()
            .map_err(|e| StoreError::Invalid(e.to_string()))?,
        package_hash: package
            .package_hash()
            .map_err(|e| StoreError::Invalid(e.to_string()))?,
        schema_version: package.schema_version.clone(),
    };
    for source in derivation.sources() {
        if !store.manifest_exists(REVISIONS_DIR, source) {
            return Err(StoreError::NotFound {
                kind: "revision",
                id: source.to_string(),
            });
        }
    }
    if let Derivation::InitializedFrom { attempt, .. } = &derivation {
        if !store.manifest_exists(ATTEMPTS_DIR, attempt) {
            return Err(StoreError::NotFound {
                kind: "attempt",
                id: attempt.clone(),
            });
        }
    }
    for digest in derivation.objects() {
        if store.payload_state(digest) != PayloadState::Present {
            return Err(StoreError::Invalid(format!(
                "the derivation names payload {digest}, which is {}; objects are published \
                 before the manifests that name them",
                store.payload_state(digest).word()
            )));
        }
    }
    let revision = ModelRevision {
        schema_version: MODEL_REVISION_SCHEMA.into(),
        revision_id: String::new(),
        model: entry,
        derivation,
        capture,
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
        note,
        built,
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    store.publish_object(model_bytes)?;
    store.record_revision(&revision)?;
    Ok(revision)
}

/// Publishes a payload and records it as a data artifact of `kind`. A canonical event document
/// is validated and summarized; `derived_from` names the three artifacts it was bound from.
pub fn register_data(
    store: &Store,
    bytes: &[u8],
    kind: DataKind,
    derived_from: Option<DataDerivation>,
    recorder: &Recorder,
) -> Result<DataArtifact> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let events = if kind == DataKind::CanonicalEvents {
        Some(summarize_events(bytes)?)
    } else {
        None
    };
    check_derivation(store, derived_from.as_ref())?;
    let payload = store.publish_object(bytes)?;
    record_data_artifact(store, payload, kind, events, derived_from, None, recorder)
}

/// Records the events of a virtual population with the request and report they came with (issue
/// #470). The report is held to both: it names the request's hash and the events' fingerprint.
pub fn register_generated_events(
    store: &Store,
    events: &[u8],
    request: &[u8],
    report: &[u8],
    recorder: &Recorder,
) -> Result<DataArtifact> {
    use mantra_engine::virtual_population::{VirtualPopulationReport, VirtualPopulationRequest};
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let summary = summarize_events(events)?;
    let read_request: VirtualPopulationRequest = serde_json::from_slice(request)
        .map_err(|e| StoreError::Invalid(format!("virtual population request: {e}")))?;
    let read_report: VirtualPopulationReport = serde_json::from_slice(report)
        .map_err(|e| StoreError::Invalid(format!("virtual population report: {e}")))?;
    let request_hash = mantra_data::canonical_hash(&read_request)
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    if read_report.request_hash != request_hash {
        return Err(StoreError::Invalid(
            "the report is of another request: its request_hash is not this one's".into(),
        ));
    }
    if read_report.events_fingerprint != summary.semantic_fingerprint {
        return Err(StoreError::Invalid(
            "the report is of other events: its events_fingerprint is not these events'".into(),
        ));
    }
    let request = register_data(
        store,
        request,
        DataKind::VirtualPopulationRequest,
        None,
        recorder,
    )?;
    let report = register_data(
        store,
        report,
        DataKind::VirtualPopulationReport,
        None,
        recorder,
    )?;
    let generated_from = Some(DataGeneration {
        request: request.data_id,
        report: report.data_id,
    });
    let payload = store.publish_object(events)?;
    record_data_artifact(
        store,
        payload,
        DataKind::CanonicalEvents,
        Some(summary),
        None,
        generated_from,
        recorder,
    )
}

/// `register_data` from a file. A source, binding or report payload is hashed and copied a
/// buffer at a time and never held in memory; a canonical event document is read whole, because
/// its summary (records, subjects, semantic fingerprint) is computed from the parsed document.
pub fn register_data_file(
    store: &Store,
    path: &Path,
    kind: DataKind,
    derived_from: Option<DataDerivation>,
    recorder: &Recorder,
) -> Result<DataArtifact> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    if kind == DataKind::CanonicalEvents {
        let bytes = fs::read(path).map_err(|e| StoreError::Io {
            path: path.to_path_buf(),
            error: e,
        })?;
        return register_data(store, &bytes, kind, derived_from, recorder);
    }
    check_derivation(store, derived_from.as_ref())?;
    let payload = store.publish_file(path, None)?;
    record_data_artifact(store, payload, kind, None, derived_from, None, recorder)
}

fn summarize_events(bytes: &[u8]) -> Result<EventsSummary> {
    let document = mantra_data::load_event_document(bytes)
        .map_err(|e| StoreError::Invalid(format!("event document: {e}")))?
        .document;
    let subjects: std::collections::BTreeSet<&str> = document
        .records
        .iter()
        .map(|r| r.subject.0.as_str())
        .collect();
    Ok(EventsSummary {
        schema_version: document.schema_version.clone(),
        record_count: document.records.len() as u64,
        subject_count: subjects.len() as u64,
        semantic_fingerprint: mantra_data::semantic_fingerprint(&document)
            .map_err(|e| StoreError::Invalid(e.to_string()))?,
    })
}

fn check_derivation(store: &Store, derived_from: Option<&DataDerivation>) -> Result<()> {
    if let Some(derived) = derived_from {
        for (role, id) in [
            ("source", &derived.source),
            ("binding", &derived.binding),
            ("report", &derived.report),
        ] {
            if !store.manifest_exists(DATA_DIR, id) {
                return Err(StoreError::Invalid(format!(
                    "derived_from.{role} names {id}, which is not in the project"
                )));
            }
        }
    }
    Ok(())
}

/// The data manifest of a payload already published.
fn record_data_artifact(
    store: &Store,
    payload: Digest,
    kind: DataKind,
    events: Option<EventsSummary>,
    derived_from: Option<DataDerivation>,
    generated_from: Option<DataGeneration>,
    recorder: &Recorder,
) -> Result<DataArtifact> {
    let artifact = DataArtifact {
        schema_version: DATA_ARTIFACT_SCHEMA.into(),
        data_id: String::new(),
        kind,
        payload,
        events,
        derived_from,
        generated_from,
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    store.record_data(&artifact)?;
    Ok(artifact)
}

/// Records the view that is the whole of a canonical events artifact.
pub fn register_whole_view(store: &Store, source: &DataArtifact) -> Result<DataView> {
    let summary = source.events.as_ref().ok_or_else(|| {
        StoreError::Invalid(format!(
            "data {} is {:?}, not canonical events; a view selects from events",
            source.data_id, source.kind
        ))
    })?;
    let view = DataView {
        schema_version: DATA_VIEW_SCHEMA.into(),
        view_id: String::new(),
        source: source.data_id.clone(),
        selection: Selection::Whole,
        effective: EffectiveData {
            digest: source.payload.clone(),
            record_count: summary.record_count,
            subject_count: summary.subject_count,
        },
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    store.record_view(&view)?;
    Ok(view)
}

/// What an analysis is resolved from.
#[derive(Debug, Clone)]
pub struct AnalysisInputs<'a> {
    pub command: String,
    pub revision: &'a ModelRevision,
    pub view: &'a DataView,
    /// Request documents by role (the flag that passes them, `held_request`), as bytes.
    pub requests: BTreeMap<String, Vec<u8>>,
    /// The runtime policy document the command resolves from these arguments.
    pub runtime_policy: Vec<u8>,
    /// The command's flags as given, `--name value` pairs and bare flags.
    pub arguments: Vec<String>,
    pub engine_version: String,
    pub events_schema_version: String,
}

/// Flags as a map: `--max-iterations 30` is `max_iterations: 30`, `--flag` is `true`, a
/// repeated flag is an array, a number is a number. The positionals are not here: the model
/// and the view are pinned by id.
pub fn arguments_of_flags(flags: &[String]) -> BTreeMap<String, serde_json::Value> {
    let mut map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut insert = |key: &str, value: serde_json::Value| {
        let key = key.replace('-', "_");
        match map.get_mut(&key) {
            Some(serde_json::Value::Array(items)) => items.push(value),
            Some(existing) => {
                let first = existing.take();
                *existing = serde_json::Value::Array(vec![first, value]);
            }
            None => {
                map.insert(key, value);
            }
        }
    };
    let typed = |text: &str| -> serde_json::Value {
        if let Ok(n) = text.parse::<u64>() {
            serde_json::Value::from(n)
        } else if let Ok(x) = text.parse::<f64>() {
            serde_json::Value::from(x)
        } else {
            serde_json::Value::from(text)
        }
    };
    let mut index = 0;
    while index < flags.len() {
        let flag = &flags[index];
        if let Some(name) = flag.strip_prefix("--") {
            if let Some((name, value)) = name.split_once('=') {
                insert(name, typed(value));
            } else if index + 1 < flags.len() && !flags[index + 1].starts_with("--") {
                insert(name, typed(&flags[index + 1]));
                index += 1;
            } else {
                insert(name, serde_json::Value::Bool(true));
            }
        }
        index += 1;
    }
    map
}

/// What an analysis is resolved from before anything is recorded: the model by the identities of
/// its bytes rather than by a revision, so an analysis of a model that was never registered can be
/// fingerprinted (issue #176: a tuning dry run fingerprints candidates it records nothing for).
#[derive(Debug, Clone, Copy)]
pub struct AnalysisResolution<'a> {
    pub command: &'a str,
    pub model: &'a ModelEntry,
    pub view: &'a DataView,
    /// Request documents by role, as bytes.
    pub requests: &'a BTreeMap<String, Vec<u8>>,
    /// The runtime policy document the command resolves from these arguments.
    pub runtime_policy: &'a [u8],
    /// The command's flags as given.
    pub arguments: &'a [String],
    pub engine_version: &'a str,
    pub events_schema_version: &'a str,
}

/// An analysis resolved in memory: its fingerprinted inputs, its fingerprint and the digests its
/// requests and runtime policy would be published under.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAnalysisInputs {
    pub resolved: ResolvedAnalysis,
    /// `afp1:<64 hex>`.
    pub fingerprint: String,
    pub requests: BTreeMap<String, RequestRef>,
    pub runtime_policy: Digest,
}

/// Resolves an analysis without writing anything: every digest is computed from the bytes in
/// memory, exactly as publishing them would compute it, so the fingerprint is the one
/// `record_analysis` records for the same inputs.
pub fn resolve_analysis(inputs: &AnalysisResolution<'_>) -> Result<ResolvedAnalysisInputs> {
    let mut requests = BTreeMap::new();
    for (role, bytes) in inputs.requests {
        let schema_version = serde_json::from_slice::<serde_json::Value>(bytes)
            .ok()
            .and_then(|v| {
                v.get("schema_version")
                    .and_then(|s| s.as_str())
                    .map(String::from)
            })
            .unwrap_or_else(|| "unversioned".to_string());
        requests.insert(
            role.clone(),
            RequestRef {
                digest: Digest::of_bytes(bytes),
                schema_version,
            },
        );
    }
    let policy_value: serde_json::Value = serde_json::from_slice(inputs.runtime_policy)
        .map_err(|e| StoreError::Invalid(format!("runtime policy is not JSON: {e}")))?;
    let resolved = ResolvedAnalysis {
        command: inputs.command.to_string(),
        model_digest: inputs.model.digest.clone(),
        model_semantic_hash: inputs.model.semantic_hash.clone(),
        view_id: inputs.view.view_id.clone(),
        effective_events_digest: inputs.view.effective.digest.clone(),
        requests: requests.clone(),
        runtime_policy: policy_value,
        arguments: arguments_of_flags(inputs.arguments),
        engine_version: inputs.engine_version.to_string(),
        schema_versions: BTreeMap::from([
            ("model".to_string(), inputs.model.schema_version.clone()),
            (
                "events".to_string(),
                inputs.events_schema_version.to_string(),
            ),
        ]),
    }
    .normalized();
    let fingerprint = analysis_fingerprint(&resolved).map_err(StoreError::Invalid)?;
    Ok(ResolvedAnalysisInputs {
        resolved,
        fingerprint,
        requests,
        runtime_policy: Digest::of_bytes(inputs.runtime_policy),
    })
}

/// Publishes the request and policy documents, computes the fingerprint and records the
/// analysis. Recording the same inputs again finds the same id.
pub fn record_analysis(store: &Store, inputs: &AnalysisInputs<'_>) -> Result<Analysis> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let resolution = resolve_analysis(&AnalysisResolution {
        command: &inputs.command,
        model: &inputs.revision.model,
        view: inputs.view,
        requests: &inputs.requests,
        runtime_policy: &inputs.runtime_policy,
        arguments: &inputs.arguments,
        engine_version: &inputs.engine_version,
        events_schema_version: &inputs.events_schema_version,
    })?;
    for bytes in inputs.requests.values() {
        store.publish_object(bytes)?;
    }
    store.publish_object(&inputs.runtime_policy)?;
    let analysis = Analysis {
        schema_version: ANALYSIS_SCHEMA.into(),
        analysis_id: String::new(),
        command: inputs.command.clone(),
        model: inputs.revision.revision_id.clone(),
        data: inputs.view.view_id.clone(),
        requests: resolution.requests,
        runtime_policy: resolution.runtime_policy,
        arguments: resolution.resolved.arguments.clone(),
        fingerprint: resolution.fingerprint,
        engine_version: inputs.engine_version.clone(),
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    store.record_analysis(&analysis)?;
    Ok(analysis)
}

/// The payloads a run record is published from: the builder's bytes, hashed in memory.
pub struct RunPublication {
    pub record: RunRecord,
    pub manifest: RunBundleManifest,
}

/// Publishes a bundle's payloads as objects and its manifest as a run record under
/// `attempt_id`, which becomes the bundle id, so `run_id` is `run-<attempt id>`. The events
/// bytes already in memory are hashed; a dataset already in the store is not written again.
pub fn publish_run(
    store: &Store,
    builder: &RunBundleBuilder,
    attempt_id: &JobId,
    created_at: String,
) -> Result<RunPublication> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    // The bundle id is copied into the manifest and enters none of its digests, so the
    // builder is not cloned (with its events) to change it.
    let mut manifest = builder
        .manifest(created_at)
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    manifest.bundle_id = attempt_id.as_str().to_string();
    // The manifest has just hashed these bytes; a dataset is not hashed a second time.
    store.publish_object_as(
        &builder.model_bytes,
        &Digest::sha256(&manifest.model.sha256, manifest.model.size_bytes),
    )?;
    // A filtered view's dataset is derived from its source, never stored: a run over one
    // publishes no events object, and its record names the digest the view pins.
    let events = Digest::sha256(&manifest.events.sha256, manifest.events.size_bytes);
    if store.object_path(&events).exists() || store.deriving_view(&events).is_none() {
        store.publish_object_as(&builder.events_bytes, &events)?;
    }
    store.publish_object_as(
        &builder.runtime_policy_bytes,
        &Digest::sha256(
            &manifest.runtime_policy.sha256,
            manifest.runtime_policy.size_bytes,
        ),
    )?;
    for (artifact, entry) in builder.artifacts.iter().zip(&manifest.artifacts) {
        store.publish_object_as(
            &artifact.bytes,
            &Digest::sha256(&entry.sha256, entry.size_bytes),
        )?;
    }
    let record = RunRecord::from_bundle_manifest(&manifest, attempt_id.as_str());
    store.record_run(&record)?;
    Ok(RunPublication { record, manifest })
}

/// What ingesting a standalone bundle recorded.
#[derive(Debug, Clone)]
pub struct Ingested {
    pub revision: ModelRevision,
    pub data: DataArtifact,
    pub view: DataView,
    pub analysis: Analysis,
    pub run: RunRecord,
    pub attempt: Attempt,
}

/// The adapter name an ingested bundle's revision is `imported_from`.
pub const BUNDLE_ADAPTER: &str = mantra_interop::bundle::RUN_BUNDLE_SCHEMA;

/// The earliest recorded events with these bytes, ties in time by id, so that one document is one data artifact
/// whenever its runs are ingested. A second registration would differ only by when it was made, and
/// would make a second analysis of the same inputs.
fn earliest_events_of(store: &Store, digest: &Digest) -> Result<Option<DataArtifact>> {
    let mut found: Option<DataArtifact> = None;
    for id in store.list_ids(DATA_DIR)? {
        let held = store.data(&id)?;
        let same = held.kind == DataKind::CanonicalEvents && held.payload == *digest;
        let earlier = |f: &DataArtifact| held.recorded_at < f.recorded_at;
        if same && found.as_ref().is_none_or(earlier) {
            found = Some(held);
        }
    }
    Ok(found)
}

/// The first recorded revision whose model is exactly these bytes, ties in time by id.
fn earliest_revision_of(store: &Store, model: &Digest) -> Result<Option<ModelRevision>> {
    let mut earliest: Option<ModelRevision> = None;
    for id in store.list_ids(REVISIONS_DIR)? {
        let revision = store.revision(&id)?;
        if revision.model.digest == *model
            && earliest
                .as_ref()
                .is_none_or(|held| revision.recorded_at < held.recorded_at)
        {
            earliest = Some(revision);
        }
    }
    Ok(earliest)
}

/// The role of an imported bundle's artifact as a request of its command, by the flag that passes
/// one (`held_request`), as a step names it: none for a result. A prior and a held request kept
/// under a hyphenated name are the same roles.
fn request_role(name: &str, kind: &str) -> Option<String> {
    let request = kind.ends_with("configuration")
        || kind.ends_with("request")
        || matches!(kind, "population_prior" | "fit_stage_request_source");
    request.then(|| name.replace('-', "_"))
}

/// Flags that say where a run goes and where it is from, and nothing of what it computes: no part
/// of an imported run's analysis.
const PLACES: &[&str] = &[
    "bundle",
    "output",
    "overwrite",
    "record_run",
    "attempt",
    "status_snapshot",
    "model_source",
    "build_record",
    "keep_source",
];

/// The flags of an imported run that say what it computes: not where its result went, and not the
/// path of a request whose bytes the bundle has.
fn imported_flags(argv: &[String], requests: &BTreeMap<String, Vec<u8>>) -> Vec<String> {
    let kept = |flag: &str| {
        let name = flag.trim_start_matches("--");
        let name = name.split('=').next().unwrap_or(name).replace('-', "_");
        // A repeated request is kept as `output-trace-request`, `output-trace-request-2`.
        !PLACES.contains(&name.as_str()) && !requests.contains_key(&name)
    };
    let mut flags = Vec::new();
    let mut keep = true;
    for word in argv.iter().skip_while(|word| !word.starts_with("--")) {
        if word.starts_with("--") {
            keep = kept(word);
        }
        if keep {
            flags.push(word.clone());
        }
    }
    flags
}

/// The build of a document an imported bundle keeps (`mantra fit --build-record`), by the files it
/// lists; none where the bundle keeps none, or one of before a build said how its model was made.
fn kept_build(artifacts: &[(&BundleArtifactEntry, Vec<u8>)]) -> Option<BuildFiles> {
    let named = |name: &str| artifacts.iter().find(|(entry, _)| entry.name == name);
    let (_, manifest) = named(KEPT_BUILD)?;
    let said: serde_json::Value = serde_json::from_slice(manifest).ok()?;
    said.get("derivation")?;
    let files = artifacts.iter().filter_map(|(entry, bytes)| {
        let path = entry.name.strip_prefix(KEPT_BUILD_FILE)?;
        Some((path.to_string(), bytes.clone()))
    });
    Some(BuildFiles {
        manifest: manifest.clone(),
        files: files.collect(),
        document: named(KEPT_DOCUMENT).map(|(_, bytes)| bytes.clone()),
    })
}

/// The names a run bundle keeps a document's build under (`mantra fit --build-record`): the
/// manifest, each file it lists by its path there, and the document itself (`--keep-source`).
pub const KEPT_BUILD: &str = "model-text-build";
pub const KEPT_BUILD_FILE: &str = "model-text-build:";
pub const KEPT_DOCUMENT: &str = "model-text-source";

/// Verifies a standalone bundle with the standalone verifier and splits it into objects, a
/// revision, a data artifact and view, an analysis, a run record and a completed attempt whose id
/// is `import-...` (or the job id a submitter gives). The revision is that of the document's build
/// where the bundle keeps one (issue #503), else the earliest the project holds of the same model
/// bytes (issue #477), else one `imported_from` the bundle, history unknown. An invalid bundle is
/// refused with the verifier's own errors.
pub fn ingest_bundle(
    store: &Store,
    bundle_dir: &Path,
    attempt_id: &JobId,
    recorder: &Recorder,
) -> Result<Ingested> {
    ingest_bundle_of(store, bundle_dir, attempt_id, None, recorder)
}

/// [`ingest_bundle`] for a run of the revision `revision`, which must hold the bundle's model.
pub fn ingest_bundle_of(
    store: &Store,
    bundle_dir: &Path,
    attempt_id: &JobId,
    revision: Option<&str>,
    recorder: &Recorder,
) -> Result<Ingested> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let report = verify_run_bundle(bundle_dir).map_err(|e| StoreError::Invalid(e.to_string()))?;
    if !report.valid {
        return Err(StoreError::Invalid(format!(
            "bundle {} does not verify: {}",
            bundle_dir.display(),
            report.errors.join("; ")
        )));
    }
    let manifest_bytes =
        fs::read(bundle_dir.join("manifest.json")).map_err(|e| StoreError::Io {
            path: bundle_dir.join("manifest.json"),
            error: e,
        })?;
    let manifest: RunBundleManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| StoreError::Parse {
            path: bundle_dir.join("manifest.json"),
            error: e.to_string(),
        })?;
    let read = |relative: &str| -> Result<Vec<u8>> {
        let path = bundle_dir.join(relative);
        fs::read(&path).map_err(|e| StoreError::Io { path, error: e })
    };
    let model_bytes = read(&manifest.model.path)?;
    let events_bytes = read(&manifest.events.path)?;
    let policy_bytes = read(&manifest.runtime_policy.path)?;
    let mut artifacts = Vec::new();
    for artifact in &manifest.artifacts {
        artifacts.push((artifact, read(&artifact.path)?));
    }

    let model_digest = Digest::of_bytes(&model_bytes);
    let named = match (revision, kept_build(&artifacts)) {
        (Some(id), _) => Some(store.revision(id)?),
        (None, Some(build)) => {
            let found = WrittenModel::Found;
            Some(register_build(store, &build, found, recorder)?.0)
        }
        (None, None) => None,
    };
    if let Some(named) = &named {
        if named.model.digest != model_digest {
            return Err(StoreError::Invalid(format!(
                "the bundle's model is not the one revision {} holds",
                named.revision_id
            )));
        }
    }
    let held = match named {
        Some(named) => Some(named),
        None => earliest_revision_of(store, &model_digest)?,
    };
    let revision = match held {
        Some(held) => {
            // Its object may have been withheld or never brought along; the bundle has it.
            store.publish_object(&model_bytes)?;
            held
        }
        None => register_model(
            store,
            &model_bytes,
            Derivation::ImportedFrom {
                source_digest: Digest::of_bytes(&manifest_bytes).hex,
                adapter: BUNDLE_ADAPTER.into(),
                certificate_digest: None,
                retained: Vec::new(),
            },
            Capture::Unknown,
            Some(format!("ingested from bundle {}", manifest.bundle_id)),
            recorder,
        )?,
    };
    let data = match earliest_events_of(store, &Digest::of_bytes(&events_bytes))? {
        Some(held) => {
            store.publish_object(&events_bytes)?;
            held
        }
        None => {
            let kind = DataKind::CanonicalEvents;
            register_data(store, &events_bytes, kind, None, recorder)?
        }
    };
    let view = register_whole_view(store, &data)?;
    let events_schema_version = data
        .events
        .as_ref()
        .map(|e| e.schema_version.clone())
        .unwrap_or_default();
    // A request document is an artifact the command read: its configuration and requests, by the
    // flag that passes each; the results are not requests.
    let requests: BTreeMap<String, Vec<u8>> = artifacts
        .iter()
        .filter_map(|(entry, bytes)| {
            request_role(&entry.name, &entry.kind).map(|role| (role, bytes.clone()))
        })
        .collect();
    let flags = imported_flags(&manifest.environment.cli_args, &requests);
    let analysis = record_analysis(
        store,
        &AnalysisInputs {
            command: manifest.command.clone(),
            revision: &revision,
            view: &view,
            requests,
            runtime_policy: policy_bytes.clone(),
            arguments: flags,
            engine_version: manifest.engine_version.clone(),
            events_schema_version,
        },
    )?;
    for (_, bytes) in &artifacts {
        store.publish_object(bytes)?;
    }
    let run = RunRecord::from_bundle_manifest(&manifest, attempt_id.as_str());
    store.record_run(&run)?;
    let state = match manifest.status {
        RunBundleStatus::Success => JobState::Completed,
        RunBundleStatus::Partial => JobState::Partial,
        RunBundleStatus::Failed => JobState::Failed,
    };
    let attempt = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: attempt_id.as_str().to_string(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state,
            started_at: Some(manifest.created_at.clone()),
            ended_at: Some(manifest.created_at.clone()),
            exit: None,
        },
        environment: manifest.environment.clone(),
        runtime: runtime_of_flags(&manifest.environment.cli_args),
        scientific_status: Some(manifest.status),
        warnings_count: manifest.warnings_count as u64,
        failures_count: manifest.failures_count as u64,
        run_id: Some(run.run_id.clone()),
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    store.record_attempt(&attempt)?;
    Ok(Ingested {
        revision,
        data,
        view,
        analysis,
        run,
        attempt,
    })
}

/// `--threads N` and `--lanes N` from an argv, for the attempt's runtime record.
pub fn runtime_of_flags(argv: &[String]) -> RuntimeRecord {
    let arguments = arguments_of_flags(argv);
    RuntimeRecord {
        num_threads: arguments.get("threads").and_then(|v| v.as_u64()),
        lanes: arguments.get("lanes").and_then(|v| v.as_u64()),
    }
}

/// Writes a run record back as a standalone bundle at `target_dir`: every payload at the path
/// the record kept, and `manifest.json` as the bundle writer wrote it, so the standalone
/// verifier passes. A payload that is not present is the error, by state.
pub fn materialize_run(
    store: &Store,
    run_id: &str,
    target_dir: &Path,
) -> Result<RunBundleManifest> {
    // Holds off a collection while the objects this copies are read.
    let _guard = store.publication_guard()?;
    let record = store.run(run_id)?;
    // A record that reached the store unchecked (an archive's manifest) names no path outside
    // the bundle before anything is written.
    record.validate().map_err(|why| {
        StoreError::Invalid(format!("run {run_id} cannot be materialized: {why}"))
    })?;
    if target_dir.exists() {
        return Err(StoreError::Invalid(format!(
            "{} exists; materialize into a new directory",
            target_dir.display()
        )));
    }
    let manifest = record.to_bundle_manifest();
    let mut files: Vec<(&str, &Digest)> = vec![
        (&record.model.path, &record.model.digest),
        (&record.events.path, &record.events.digest),
        (&record.runtime_policy.path, &record.runtime_policy.digest),
    ];
    files.extend(
        record
            .artifacts
            .iter()
            .map(|a| (a.path.as_str(), &a.digest)),
    );
    for (_, digest) in &files {
        let state = store.payload_state(digest);
        if !matches!(
            state,
            PayloadState::Present | PayloadState::Derivable { .. }
        ) {
            return Err(StoreError::Invalid(format!(
                "run {run_id} cannot be materialized: payload {digest} is {}",
                state.word()
            )));
        }
    }
    let parent = target_dir.parent().unwrap_or_else(|| Path::new("."));
    let staging = parent.join(format!(
        "{}.staging.{}",
        target_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bundle"),
        std::process::id()
    ));
    let result = (|| -> Result<()> {
        for (relative, digest) in &files {
            store.copy_object_to(digest, &staging.join(relative))?;
        }
        let manifest_path = staging.join("manifest.json");
        let bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| StoreError::Parse {
            path: manifest_path.clone(),
            error: e.to_string(),
        })?;
        fs::write(&manifest_path, bytes).map_err(|e| StoreError::Io {
            path: manifest_path,
            error: e,
        })?;
        fs::rename(&staging, target_dir).map_err(|e| StoreError::Io {
            path: target_dir.to_path_buf(),
            error: e,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result?;
    Ok(manifest)
}

/// The registrar (section 10): turns a job directory whose command has ended into an attempt
/// manifest. Idempotent, because the attempt id is the job id and the run id is `run-<job id>`.
/// A job still running is refused by name; an `unknown` one is recorded as unknown and may be
/// replaced once it is reconciled. `environment` is what the registrar records when the job
/// left no run record (a failed or cancelled attempt), with the request's argv.
pub fn record_attempt_from_job(
    store: &Store,
    job_dir: &Path,
    jobs_root: JobsRootKind,
    environment: BundleEnvironment,
) -> Result<Attempt> {
    let files = JobFiles::read(job_dir);
    if let Some((name, error)) = files.unreadable.first() {
        return Err(StoreError::Invalid(format!(
            "{}: {name} does not parse: {error}",
            job_dir.display()
        )));
    }
    let request = files.request.clone().ok_or_else(|| {
        StoreError::Invalid(format!("{} holds no request.json", job_dir.display()))
    })?;
    let binding = request.project.clone().ok_or_else(|| {
        StoreError::Invalid(format!(
            "job {} was submitted without a project; `record-attempt --bundle` ingests a one-off result",
            request.job_id
        ))
    })?;
    let analysis = store.analysis(&binding.analysis_id)?;
    let state = job_state(&files);
    if matches!(
        state,
        JobState::Submitted | JobState::Running | JobState::Cancelling
    ) {
        return Err(StoreError::Invalid(format!(
            "job {} is {}; an attempt is recorded when its command has ended",
            request.job_id,
            state.word()
        )));
    }
    let run = match &request.result {
        JobResult::RunRecord { run_id, .. } if store.manifest_exists(RUNS_DIR, run_id) => {
            Some(store.run(run_id)?)
        }
        _ => None,
    };
    let mut env = environment;
    env.cli_args = request.argv.clone();
    let attempt = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: request.job_id.as_str().to_string(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: Some(AttemptJob {
            job_id: request.job_id.as_str().to_string(),
            jobs_root,
        }),
        execution: ExecutionRecord {
            state,
            started_at: files.supervisor.as_ref().map(|s| s.started_at.clone()),
            ended_at: files
                .exit
                .as_ref()
                .map(|e| e.ended_at.clone())
                .or_else(|| (state == JobState::Unknown).then(|| request.created_at.clone())),
            exit: files.exit.as_ref().map(|e| e.outcome.clone()),
        },
        environment: run.as_ref().map(|r| r.environment.clone()).unwrap_or(env),
        runtime: runtime_of_flags(&request.argv),
        scientific_status: run.as_ref().map(|r| r.status),
        warnings_count: run.as_ref().map(|r| r.warnings_count).unwrap_or(0),
        failures_count: run.as_ref().map(|r| r.failures_count).unwrap_or(0),
        run_id: run.as_ref().map(|r| r.run_id.clone()),
        reused_from: None,
        failure: failure_message(job_dir),
        external: request.external.clone(),
        activity: binding.activity.clone(),
    };
    if let Some(run) = &run {
        // The record the command wrote must be the analysis it was submitted as.
        let declared = &analysis.runtime_policy;
        if run.runtime_policy.digest != *declared {
            return Err(StoreError::Invalid(format!(
                "job {} recorded runtime policy {} but its analysis {} declared {declared}; the policy a command resolves from its arguments must be the one the submitter derived",
                request.job_id, run.runtime_policy.digest, analysis.analysis_id
            )));
        }
        // The engine is part of the analysis's fingerprint (section 6): a run another engine
        // wrote is not a run of this analysis (issue #176: an engine change never passes as a
        // resume of a frozen sweep).
        if run.engine_version != analysis.engine_version {
            return Err(StoreError::Invalid(format!(
                "engine_mismatch: job {} was run by engine {} but its analysis {} declared engine {}; the analysis is not what ran",
                request.job_id, run.engine_version, analysis.analysis_id, analysis.engine_version
            )));
        }
    }
    match store.record_attempt(&attempt)? {
        ManifestWrite::Written | ManifestWrite::Identical => Ok(attempt),
    }
}

/// The attempt a project job that has ended left: the one already recorded, or the one the
/// registrar records now (`docs/project-contract.md` section 10). Every reader that finds an
/// exit record calls this, never `record_attempt_from_job` directly: the supervisor registers
/// first, and a reader that comes after it, or races it, takes the attempt the supervisor wrote.
/// That matters where the job left no run record (failed, cancelled), since the attempt then
/// carries the environment of whoever registered it and a second registration's bytes differ
/// (issue #358). An attempt recorded `unknown` is still reconciled by its one replacement.
pub fn attempt_of_ended_job(
    store: &Store,
    job_dir: &Path,
    jobs_root: JobsRootKind,
    environment: BundleEnvironment,
) -> Result<Attempt> {
    let id = JobFiles::read(job_dir)
        .request
        .map(|request| request.job_id.as_str().to_string());
    let recorded = || id.as_deref().and_then(|id| store.attempt(id).ok());
    if let Some(attempt) = recorded().filter(|a| a.execution.state != JobState::Unknown) {
        return Ok(attempt);
    }
    match record_attempt_from_job(store, job_dir, jobs_root, environment) {
        Err(StoreError::Conflict { path }) => recorded().ok_or(StoreError::Conflict { path }),
        other => other,
    }
}

/// Which jobs root a job directory is in: the project's own `jobs/`, or another (a user's).
pub fn jobs_root_kind(store: &Store, job_dir: &Path) -> JobsRootKind {
    let project_jobs = store.root().join(JOBS_DIR);
    let job_dir = if job_dir.is_absolute() {
        job_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(job_dir))
            .unwrap_or_else(|_| job_dir.to_path_buf())
    };
    let under_project = job_dir
        .parent()
        .and_then(|parent| parent.canonicalize().ok())
        .zip(project_jobs.canonicalize().ok())
        .is_some_and(|(a, b)| a == b);
    if under_project {
        JobsRootKind::Project
    } else {
        JobsRootKind::User
    }
}

/// Reads a manifest-shaped JSON file beside a store, for callers that take paths.
pub fn read_json_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    read_json(path)
}
