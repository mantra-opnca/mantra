//! The Stage 1 store against the acceptance rows of issue #274's validation table
//! (`docs/project-contract.md` sections 8 to 10, 12).

use mantra_interop::bundle::verify_run_bundle;
use mantra_jobs::{JobId, JobState};
use mantra_project::fixtures::{
    EVENTS_INPUT, EXPLORE_BUNDLE, GOLDEN_BUNDLE, GOLDEN_BUNDLE_B, GOLDEN_BUNDLE_C, MODEL_INPUT,
};
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::steps::STEP_ANALYSIS_SCHEMA;
use mantra_project::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The golden bundle's own id, read from its manifest: `just validation` rewrites the bundle, and its
/// id with it, whenever its study moves.
fn golden_bundle_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle/manifest.json")).unwrap(),
    )
    .unwrap();
    manifest["bundle_id"].as_str().unwrap().to_string()
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-store-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: None,
        },
        recorded_at: "2026-10-18T09:00:00Z".into(),
    }
}

fn project(id: &str) -> Project {
    Project {
        schema_version: PROJECT_SCHEMA.into(),
        project_id: id.into(),
        name: "store-test".into(),
        created_at: "2026-10-18T09:00:00Z".into(),
        layout_version: layout::LAYOUT_VERSION,
        store: StoreDeclaration::Local,
    }
}

fn init(dir: &Path) -> Store {
    Store::init(dir, project("proj-20261018-090000-0001")).unwrap()
}

fn model_bytes() -> Vec<u8> {
    fs::read(root().join(MODEL_INPUT)).unwrap()
}

fn events_bytes() -> Vec<u8> {
    fs::read(root().join(EVENTS_INPUT)).unwrap()
}

fn default_policy() -> Vec<u8> {
    serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default()).unwrap()
}

/// A store with a root revision, a canonical events artifact, its whole view and a fit analysis.
fn populated(dir: &Path) -> (Store, ModelRevision, DataView, Analysis) {
    let store = init(dir);
    let revision = register_model(
        &store,
        &model_bytes(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let data = register_data(
        &store,
        &events_bytes(),
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap();
    let view = register_whole_view(&store, &data).unwrap();
    let analysis = record_analysis(
        &store,
        &AnalysisInputs {
            command: "fit".into(),
            revision: &revision,
            view: &view,
            requests: BTreeMap::new(),
            runtime_policy: default_policy(),
            arguments: vec!["--max-iterations".into(), "2".into()],
            engine_version: "0.1.0".into(),
            events_schema_version: data.events.as_ref().unwrap().schema_version.clone(),
        },
    )
    .unwrap();
    (store, revision, view, analysis)
}

fn set_writable(path: &Path, writable: bool) {
    let mut permissions = fs::metadata(path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(!writable);
    fs::set_permissions(path, permissions).unwrap();
}

#[test]
fn two_independent_derivations_of_identical_bytes_share_one_object_and_keep_distinct_provenance() {
    let dir = scratch("dedupe");
    let store = init(&dir);
    let bytes = model_bytes();
    let first = register_model(
        &store,
        &bytes,
        Derivation::Created,
        Capture::Recorded,
        Some("recorded as it happened".into()),
        &recorder(),
    )
    .unwrap();
    let second = register_model(
        &store,
        &bytes,
        Derivation::Created,
        Capture::Asserted,
        Some("an independent discovery".into()),
        &recorder(),
    )
    .unwrap();
    assert_ne!(first.revision_id, second.revision_id);
    assert_eq!(first.model.digest, second.model.digest);
    let objects: Vec<_> = tree(&dir.join("objects/sha256"));
    assert_eq!(
        objects.len(),
        1,
        "one object for two revisions: {objects:?}"
    );
    assert_eq!(store.list_ids(layout::REVISIONS_DIR).unwrap().len(), 2);
    // A third registration of the first's exact manifest is discarded, not conflicting.
    assert_eq!(
        store.record_revision(&first).unwrap(),
        ManifestWrite::Identical
    );
    // The object is read-only once published.
    assert!(fs::metadata(store.object_path(&first.model.digest))
        .unwrap()
        .permissions()
        .readonly());
    let _ = fs::remove_dir_all(&dir);
}

fn tree(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                out.extend(tree(&entry.path()));
            } else {
                out.push(entry.path());
            }
        }
    }
    out
}

#[test]
fn a_revision_opens_without_its_ancestors_in_the_store() {
    let dir = scratch("ancestors");
    let (store, root_revision, _, _) = populated(&dir);
    let mut edited: serde_json::Value = serde_json::from_slice(&model_bytes()).unwrap();
    edited["scientific_model"]["parameters"][0]["value"] = serde_json::json!(4.5);
    let edited_bytes = serde_json::to_vec_pretty(&edited).unwrap();
    let child = register_model(
        &store,
        &edited_bytes,
        Derivation::TransformedFrom {
            source: root_revision.revision_id.clone(),
            operations: Vec::new(),
            diff: None,
        },
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    // The ancestor's manifest and object go away; the child still opens whole.
    fs::remove_file(dir.join(layout::manifest_path(
        layout::REVISIONS_DIR,
        &root_revision.revision_id,
    )))
    .unwrap();
    let ancestor_object = store.object_path(&root_revision.model.digest);
    set_writable(&ancestor_object, true);
    fs::remove_file(&ancestor_object).unwrap();
    let reopened = Store::open(&dir).unwrap();
    let found = reopened.revision(&child.revision_id).unwrap();
    assert_eq!(found, child);
    assert_eq!(
        reopened.read_object(&found.model.digest).unwrap(),
        edited_bytes
    );
    // Availability of the ancestor is a separate report, not an error of the child.
    assert_eq!(
        reopened.payload_state(&root_revision.model.digest),
        PayloadState::Missing
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn relocation_and_alias_changes_preserve_pinned_inputs() {
    let dir = scratch("relocate");
    let (store, revision, view, analysis) = populated(&dir);
    store
        .set_ref(
            "base",
            RefTarget {
                kind: RefKind::Revision,
                id: revision.revision_id.clone(),
            },
        )
        .unwrap();
    let moved = dir.with_file_name(format!(
        "{}-moved",
        dir.file_name().unwrap().to_string_lossy()
    ));
    let _ = fs::remove_dir_all(&moved);
    fs::rename(&dir, &moved).unwrap();
    let store = Store::open(&moved).unwrap();
    assert_eq!(store.project().project_id, "proj-20261018-090000-0001");
    assert_eq!(store.revision(&revision.revision_id).unwrap(), revision);
    assert_eq!(store.view(&view.view_id).unwrap(), view);
    assert_eq!(store.analysis(&analysis.analysis_id).unwrap(), analysis);
    assert_eq!(store.resolve("base").unwrap(), revision.revision_id);
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:?}");

    // The alias moves to another revision; the analysis still names the first by id.
    let mut edited: serde_json::Value = serde_json::from_slice(&model_bytes()).unwrap();
    edited["scientific_model"]["parameters"][0]["value"] = serde_json::json!(5.0);
    let other = register_model(
        &store,
        &serde_json::to_vec_pretty(&edited).unwrap(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    store
        .set_ref(
            "base",
            RefTarget {
                kind: RefKind::Revision,
                id: other.revision_id.clone(),
            },
        )
        .unwrap();
    assert_eq!(store.resolve("base").unwrap(), other.revision_id);
    assert_eq!(
        store.analysis(&analysis.analysis_id).unwrap().model,
        revision.revision_id
    );
    assert_eq!(store.refs().unwrap().generation, 2);
    let _ = fs::remove_dir_all(&moved);
}

/// Issue #477: bundles of one model file are runs of one revision, the earliest the project holds;
/// each keeps its own provenance on its run, and a bundle of another file is another revision.
#[test]
fn bundles_of_one_model_file_are_runs_of_one_revision() {
    let dir = scratch("one-model");
    let store = init(&dir);
    let ingest = |bundle: &str, n: usize, at: &str| {
        ingest_bundle(
            &store,
            &root().join(bundle),
            &JobId::parse(&format!("import-20261018-090000-000{n}")).unwrap(),
            &Recorder {
                recorded_at: at.into(),
                ..recorder()
            },
        )
        .unwrap()
    };
    let golden = ingest(GOLDEN_BUNDLE, 1, "2026-10-18T09:00:00Z");
    let b = ingest(GOLDEN_BUNDLE_B, 2, "2026-10-18T09:01:00Z");
    let other = ingest(GOLDEN_BUNDLE_C, 3, "2026-10-18T09:02:00Z");
    assert_eq!(golden.revision, b.revision);
    assert_ne!(golden.revision.model.digest, other.revision.model.digest);
    assert_eq!(store.list_ids(layout::REVISIONS_DIR).unwrap().len(), 2);
    assert_ne!(golden.run.bundle_id, b.run.bundle_id);
    assert_eq!(golden.run.model, b.run.model);
    // Their events too: one data artifact and view for each document, not one for each ingestion.
    let events: std::collections::BTreeSet<&str> = [&golden, &b, &other]
        .map(|one| one.run.events.digest.hex.as_str())
        .into();
    assert!(events.len() < 3, "two of the bundles share their events");
    assert_eq!(
        store.list_ids(layout::DATA_DIR).unwrap().len(),
        events.len()
    );
    assert_eq!(
        store.list_ids(layout::VIEWS_DIR).unwrap().len(),
        events.len()
    );

    // A revision recorded before them is the one used, whatever it was derived by; one recorded
    // by another command afterwards stays its own.
    let bytes = fs::read(root().join(GOLDEN_BUNDLE).join("model/package.json")).unwrap();
    let register = |at: &str| {
        register_model(
            &store,
            &bytes,
            Derivation::Created,
            Capture::Recorded,
            None,
            &Recorder {
                recorded_at: at.into(),
                ..recorder()
            },
        )
        .unwrap()
    };
    let later = register("2026-10-18T10:00:00Z");
    assert_ne!(later.revision_id, golden.revision.revision_id);
    let earlier = register("2026-10-17T08:00:00Z");
    let explore = ingest(EXPLORE_BUNDLE, 4, "2026-10-18T10:01:00Z");
    assert_eq!(explore.revision, earlier);
    assert!(store.verify().unwrap().valid);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn one_byte_tampering_fails_integrity_and_a_materialized_bundle_verifies_before_it() {
    let dir = scratch("tamper");
    let store = init(&dir);
    let attempt = JobId::parse("import-20261018-090000-0001").unwrap();
    let ingested =
        ingest_bundle(&store, &root().join(GOLDEN_BUNDLE), &attempt, &recorder()).unwrap();
    assert_eq!(ingested.attempt.execution.state, JobState::Completed);
    // An ingested bundle keeps its own bundle id, so it materializes byte for byte; the
    // attempt is the import.
    assert_eq!(ingested.run.bundle_id, golden_bundle_id());
    assert_eq!(ingested.run.run_id, format!("run-{}", golden_bundle_id()));
    assert_eq!(ingested.run.attempt_id, attempt.as_str());
    assert_eq!(
        ingested.attempt.run_id.as_deref(),
        Some(format!("run-{}", golden_bundle_id()).as_str())
    );
    let out = dir.join("materialized");
    let manifest = materialize_run(&store, &ingested.run.run_id, &out).unwrap();
    assert_eq!(manifest, ingested.run.to_bundle_manifest());
    let report = verify_run_bundle(&out).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    // Byte for byte what the committed bundle holds.
    for entry in [
        "manifest.json",
        "events.json",
        "estimates.json",
        "model/package.json",
    ] {
        assert_eq!(
            fs::read(out.join(entry)).unwrap(),
            fs::read(root().join(GOLDEN_BUNDLE).join(entry)).unwrap(),
            "{entry}"
        );
    }

    let object = store.object_path(&ingested.run.events.digest);
    set_writable(&object, true);
    let mut bytes = fs::read(&object).unwrap();
    bytes[10] ^= 0x01;
    fs::write(&object, &bytes).unwrap();
    assert!(matches!(
        store.payload_state(&ingested.run.events.digest),
        PayloadState::Altered { .. }
    ));
    let verification = store.verify().unwrap();
    assert!(!verification.valid);
    assert_eq!(verification.counts["payloads_altered"], 1);
    let error = materialize_run(&store, &ingested.run.run_id, &dir.join("again")).unwrap_err();
    assert!(error.to_string().contains("altered"), "{error}");
    assert!(!dir.join("again").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_altered_inaccessible_withheld_and_external_payloads_are_five_distinct_reports() {
    let dir = scratch("five-states");
    let store = init(&dir);
    let mut digests = Vec::new();
    for (index, kind) in [
        DataKind::SourceCsv,
        DataKind::BindingProfile,
        DataKind::BindingReport,
        DataKind::SourceCsv,
        DataKind::BindingReport,
    ]
    .into_iter()
    .enumerate()
    {
        let bytes = format!("payload {index}\n").into_bytes();
        let artifact = register_data(&store, &bytes, kind, None, &recorder()).unwrap();
        digests.push(artifact.payload);
    }
    // 0: missing
    let missing = store.object_path(&digests[0]);
    set_writable(&missing, true);
    fs::remove_file(&missing).unwrap();
    // 1: altered
    let altered = store.object_path(&digests[1]);
    set_writable(&altered, true);
    fs::write(&altered, b"payload 1!\n").unwrap();
    // 2: inaccessible
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            store.object_path(&digests[2]),
            fs::Permissions::from_mode(0o000),
        )
        .unwrap();
    }
    // On Windows an object another process holds open with no sharing cannot be read.
    #[cfg(windows)]
    let _held = {
        use std::os::windows::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(store.object_path(&digests[2]))
            .unwrap()
    };
    // 3: withheld
    store
        .withhold(
            &digests[3],
            "clinical payload not exported",
            "2026-10-18T09:30:00Z",
        )
        .unwrap();

    // 4: external, kept at a declared locator and not read here
    store
        .withhold_external(
            &digests[4],
            "https://data.example.org/trial/binding-report.json",
            "shared data store",
            "2026-10-18T09:30:00Z",
        )
        .unwrap();

    let states: Vec<&str> = digests
        .iter()
        .map(|d| store.payload_state(d).word())
        .collect();
    assert_eq!(
        states,
        ["missing", "altered", "inaccessible", "withheld", "external"]
    );
    assert!(matches!(
        store.payload_state(&digests[3]),
        PayloadState::Withheld { ref reason } if reason == "clinical payload not exported"
    ));
    assert_eq!(
        store.payload_state(&digests[4]),
        PayloadState::External {
            locator: "https://data.example.org/trial/binding-report.json".into(),
            reason: "shared data store".into()
        }
    );
    assert!(!store.object_path(&digests[4]).exists());
    let error = store.read_object(&digests[4]).unwrap_err().to_string();
    assert!(error.contains("is external"), "{error}");
    let verification = store.verify().unwrap();
    assert!(!verification.valid);
    assert_eq!(verification.counts["payloads_missing"], 1);
    assert_eq!(verification.counts["payloads_altered"], 1);
    assert_eq!(verification.counts["payloads_withheld"], 1);
    assert_eq!(verification.counts["payloads_external"], 1);
    assert_eq!(verification.counts["payloads_inaccessible"], 1);
    // Every manifest still parses: integrity of the record is apart from availability of the bytes.
    assert!(verification.manifests.iter().all(|m| m.errors.is_empty()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(
            store.object_path(&digests[2]),
            fs::Permissions::from_mode(0o644),
        );
    }
    #[cfg(windows)]
    drop(_held);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_interrupted_publication_leaves_no_completed_record_naming_incomplete_content() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("interrupted");
    let store = init(&dir);
    let generation_before = store.refs().unwrap().generation;

    // The object cannot be published: no manifest names it.
    let objects = dir.join("objects/sha256");
    fs::set_permissions(&objects, fs::Permissions::from_mode(0o500)).unwrap();
    let tmp = dir.join("objects/tmp");
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o500)).unwrap();
    let error = register_model(
        &store,
        &model_bytes(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(store.list_ids(layout::REVISIONS_DIR).unwrap().is_empty());
    fs::set_permissions(&objects, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).unwrap();

    // The manifest cannot be written: the object is there, nothing names it, no ref moved.
    let revisions = dir.join(layout::REVISIONS_DIR);
    fs::set_permissions(&revisions, fs::Permissions::from_mode(0o500)).unwrap();
    let error = register_model(
        &store,
        &model_bytes(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    fs::set_permissions(&revisions, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(store.list_ids(layout::REVISIONS_DIR).unwrap().is_empty());
    assert_eq!(
        store.payload_state(&Digest::of_bytes(&model_bytes())),
        PayloadState::Present
    );
    assert_eq!(store.refs().unwrap().generation, generation_before);
    let verification = store.verify().unwrap();
    assert!(verification.valid);
    assert!(
        verification.payloads.is_empty(),
        "an unreferenced object is no one's payload"
    );

    // A leftover temporary file from a crash is not an object.
    fs::write(dir.join("objects/tmp/abc.123.0"), b"half").unwrap();
    assert_eq!(
        store.payload_state(&Digest::of_bytes(b"half")),
        PayloadState::Missing
    );
    // A run record is refused while a payload it names is not published.
    let (_, run) = {
        let manifest_bytes = fs::read(root().join(GOLDEN_BUNDLE).join("manifest.json")).unwrap();
        let manifest: mantra_interop::bundle::RunBundleManifest =
            serde_json::from_slice(&manifest_bytes).unwrap();
        (
            manifest.clone(),
            RunRecord::from_bundle_manifest(&manifest, "import-20261018-090000-0002"),
        )
    };
    let error = store.record_run(&run).unwrap_err();
    assert!(
        error.to_string().contains("objects are published before"),
        "{error}"
    );
    assert!(!store.manifest_exists(layout::RUNS_DIR, &run.run_id));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_refs_swap_is_a_compare_and_swap_under_the_writer_lock() {
    let dir = scratch("cas");
    let (store, revision, view, _) = populated(&dir);
    let other = Store::open(&dir).unwrap();
    let target = RefTarget {
        kind: RefKind::Revision,
        id: revision.revision_id.clone(),
    };
    let generation = store.refs().unwrap().generation;
    let written = store
        .update_refs(Some(generation), |refs| {
            refs.insert("base".into(), target.clone());
        })
        .unwrap();
    assert_eq!(written.generation, generation + 1);
    // A writer that read the old generation is refused by name, and loses nothing silently.
    let error = other
        .update_refs(Some(generation), |refs| {
            refs.insert(
                "base".into(),
                RefTarget {
                    kind: RefKind::View,
                    id: view.view_id.clone(),
                },
            );
        })
        .unwrap_err();
    assert!(
        matches!(error, StoreError::RefsMoved { expected, found } if expected == generation && found == generation + 1),
        "{error}"
    );
    assert_eq!(store.refs().unwrap().refs["base"], target);
    // A name that points at nothing is refused.
    let error = store
        .set_ref(
            "ghost",
            RefTarget {
                kind: RefKind::Attempt,
                id: "fit-20261018-090000-0000".into(),
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("ghost"), "{error}");
    // While another writer holds the lock, a write is refused rather than waited for.
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(layout::LOCK_FILE))
        .unwrap();
    lock.lock().unwrap();
    let error = other.set_ref("base", target.clone()).unwrap_err();
    assert!(matches!(error, StoreError::Locked { .. }), "{error}");
    lock.unlock().unwrap();
    assert!(other.set_ref("base", target).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_manifest_is_written_once_and_only_an_unknown_attempt_is_replaced() {
    let dir = scratch("once");
    let (store, _, _, analysis) = populated(&dir);
    let attempt = |state: JobState, ended: Option<&str>| Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: "fit-20261018-090100-0a0a".into(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: Some(AttemptJob {
            job_id: "fit-20261018-090100-0a0a".into(),
            jobs_root: JobsRootKind::Project,
        }),
        execution: ExecutionRecord {
            state,
            started_at: Some("2026-10-18T09:01:00Z".into()),
            ended_at: ended.map(String::from),
            exit: None,
        },
        environment: mantra_interop::bundle::BundleEnvironment::capture(vec!["mantra".into()]),
        runtime: RuntimeRecord::default(),
        scientific_status: None,
        warnings_count: 0,
        failures_count: 0,
        run_id: None,
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    let unknown = attempt(JobState::Unknown, Some("2026-10-18T09:01:00Z"));
    assert_eq!(
        store.record_attempt(&unknown).unwrap(),
        ManifestWrite::Written
    );
    assert_eq!(
        store.record_attempt(&unknown).unwrap(),
        ManifestWrite::Identical
    );
    let failed = attempt(JobState::Failed, Some("2026-10-18T09:02:00Z"));
    assert_eq!(
        store.record_attempt(&failed).unwrap(),
        ManifestWrite::Written
    );
    assert_eq!(store.attempt(&failed.attempt_id).unwrap(), failed);
    let completed = attempt(JobState::Completed, Some("2026-10-18T09:03:00Z"));
    let error = store.record_attempt(&completed).unwrap_err();
    assert!(matches!(error, StoreError::Conflict { .. }), "{error}");
    // Content-addressed manifests cannot conflict with themselves: the same analysis again is
    // the same id and is discarded.
    assert_eq!(
        store.record_analysis(&analysis).unwrap(),
        ManifestWrite::Identical
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_step_copy_resolves_through_its_relative_locator_and_a_stray_copy_names_the_three_ways_out() {
    let dir = scratch("step");
    let (store, revision, view, _) = populated(&dir);
    let step_dir = create_step(
        &store,
        &NewStep {
            name: "step-001".into(),
            revision: &revision,
            view: &view,
            analysis: StepAnalysis {
                schema_version: STEP_ANALYSIS_SCHEMA.into(),
                command: "fit".into(),
                arguments: vec!["--max-iterations".into(), "2".into()],
                requests: BTreeMap::new(),
            },
            request_bytes: BTreeMap::new(),
            runtime_policy: default_policy(),
            external: None,
            parent: None,
            resolver: None,
        },
    )
    .unwrap();
    let source = step_dir.join("source");
    for name in [
        "step.json",
        "model.json",
        "analysis.json",
        "runtime-policy.json",
        "run",
    ] {
        assert!(source.join(name).is_file(), "{name}");
    }
    // The copy boundary holds no attempt identity, token or result.
    let descriptor_text = fs::read_to_string(source.join("step.json")).unwrap();
    assert!(!descriptor_text.contains("attempt_id"));
    assert!(!descriptor_text.contains("token"));
    let env = |_: &str| None;
    let resolved = resolve_step(&source, None, &env).unwrap();
    assert_eq!(
        resolved.store.project().project_id,
        store.project().project_id
    );

    // A sibling copy under steps/ still resolves.
    let sibling = dir.join("steps/step-002");
    copy_dir(&step_dir, &sibling);
    assert!(resolve_step(&sibling.join("source"), None, &env).is_ok());

    // A copy taken out of the project does not, and the three ways out are named.
    let stray = scratch("step-stray");
    copy_dir(&step_dir, &stray.join("step-001"));
    let error = resolve_step(&stray.join("step-001/source"), None, &env).unwrap_err();
    let text = error.to_string();
    for word in [
        "rebind",
        "fetch",
        "materialize",
        &store.project().project_id,
    ] {
        assert!(text.contains(word), "{text}");
    }
    // Rebound to its project by the caller, the stray copy resolves.
    assert!(resolve_step(&stray.join("step-001/source"), Some(&dir), &env).is_ok());
    // Rebound to another project, it is refused by project id: a directory is never bound to a
    // store by its name alone.
    let other_dir = scratch("step-other");
    Store::init(&other_dir, project("proj-20261018-090000-0002")).unwrap();
    let error = resolve_step(&stray.join("step-001/source"), Some(&other_dir), &env).unwrap_err();
    assert!(
        error.to_string().contains("not the step's project"),
        "{error}"
    );
    for d in [&dir, &stray, &other_dir] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn a_submission_reuses_the_origin_for_equal_bytes_and_records_an_unknown_transform_for_edited_ones()
{
    let dir = scratch("submit");
    let (store, revision, view, _) = populated(&dir);
    let step_dir = create_step(
        &store,
        &NewStep {
            name: "step-001".into(),
            revision: &revision,
            view: &view,
            analysis: StepAnalysis {
                schema_version: STEP_ANALYSIS_SCHEMA.into(),
                command: "fit".into(),
                arguments: vec!["--max-iterations".into(), "2".into()],
                requests: BTreeMap::new(),
            },
            request_bytes: BTreeMap::new(),
            runtime_policy: default_policy(),
            external: None,
            parent: None,
            resolver: None,
        },
    )
    .unwrap();
    let source = step_dir.join("source");
    let env = |_: &str| None;
    let resolved = resolve_step(&source, None, &env).unwrap();
    let first = prepare_submission(&resolved, &default_policy(), "0.1.0", &recorder()).unwrap();
    assert_eq!(first.disposition, StepInputDisposition::ReusedOrigin);
    assert_eq!(first.revision.revision_id, revision.revision_id);

    // An edit nobody recorded: the submission records a transform of unknown capture.
    let mut edited: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("model.json")).unwrap()).unwrap();
    edited["scientific_model"]["parameters"][0]["value"] = serde_json::json!(3.5);
    fs::write(
        source.join("model.json"),
        serde_json::to_vec_pretty(&edited).unwrap(),
    )
    .unwrap();
    let second = prepare_submission(&resolved, &default_policy(), "0.1.0", &recorder()).unwrap();
    assert_eq!(second.disposition, StepInputDisposition::NewRevision);
    assert_eq!(second.revision.capture, Capture::Unknown);
    assert_eq!(
        second.revision.derivation,
        Derivation::TransformedFrom {
            source: revision.revision_id.clone(),
            operations: Vec::new(),
            diff: None
        }
    );
    assert_ne!(second.analysis.analysis_id, first.analysis.analysis_id);
    // The origin refreshes to what was submitted, so the next copy chains from it.
    let refreshed = refresh_origin(&resolved, &second).unwrap();
    assert_eq!(refreshed.origin.revision_id, second.revision.revision_id);
    assert_eq!(
        refreshed.origin.analysis_id.as_deref(),
        Some(second.analysis.analysis_id.as_str())
    );
    assert!(refreshed.origin.attempt_id.is_none());

    // A hand-edited policy document is refused: it is derived from the arguments.
    fs::write(
        source.join("runtime-policy.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"eta_tolerance": 1e-3})).unwrap(),
    )
    .unwrap();
    let error = prepare_submission(&resolved, &default_policy(), "0.1.0", &recorder()).unwrap_err();
    assert!(error.to_string().contains("derived"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// Bytes whose digest a buffer boundary could get wrong: a pattern with no period of a buffer.
fn patterned(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 131 + i / 7) as u8).collect()
}

#[test]
fn a_streamed_digest_is_the_in_memory_digest_on_either_side_of_a_buffer_boundary() {
    let buffer = mantra_project::identity::COPY_BUFFER_BYTES;
    for len in [0, 1, buffer - 1, buffer, buffer + 1, 3 * buffer + 17] {
        let bytes = patterned(len);
        let streamed = Digest::of_reader(bytes.as_slice()).unwrap();
        assert_eq!(streamed, Digest::of_bytes(&bytes), "{len} bytes");
        let mut copy = Vec::new();
        let copied = Digest::copy_hashing(bytes.as_slice(), &mut copy).unwrap();
        assert_eq!(copied, streamed, "{len} bytes copied");
        assert_eq!(copy, bytes, "{len} bytes copied");
    }
}

#[test]
fn a_file_is_published_as_the_same_object_its_bytes_are_and_a_changed_file_is_refused() {
    let dir = scratch("publish-file");
    let store = init(&dir.join("project"));
    let bytes = patterned(mantra_project::identity::COPY_BUFFER_BYTES + 5);
    let file = dir.join("payload.bin");
    fs::write(&file, &bytes).unwrap();
    let digest = store.publish_file(&file, None).unwrap();
    assert_eq!(digest, Digest::of_bytes(&bytes));
    assert_eq!(fs::read(store.object_path(&digest)).unwrap(), bytes);
    assert_eq!(store.payload_state(&digest), PayloadState::Present);
    // The same bytes from memory are the same object, left as it is.
    assert_eq!(store.publish_object(&bytes).unwrap(), digest);

    // A file whose bytes are not the digest it is published under is refused, and nothing is
    // left under that digest or in the temporary directory.
    let claimed = Digest::of_bytes(b"something else");
    let error = store.publish_file(&file, Some(&claimed)).unwrap_err();
    assert!(error.to_string().contains("is altered"), "{error}");
    assert_eq!(store.payload_state(&claimed), PayloadState::Missing);
    let leftovers: Vec<_> = fs::read_dir(dir.join("project/objects/tmp"))
        .map(|d| d.flatten().collect())
        .unwrap_or_default();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_object_copy_is_hashed_as_it_is_made_and_an_altered_object_is_not_copied() {
    let dir = scratch("copy-object");
    let store = init(&dir.join("project"));
    let bytes = patterned(2 * mantra_project::identity::COPY_BUFFER_BYTES + 3);
    let digest = store.publish_object(&bytes).unwrap();
    let target = dir.join("out/copy.bin");
    store.copy_object_to(&digest, &target).unwrap();
    assert_eq!(fs::read(&target).unwrap(), bytes);

    let object = store.object_path(&digest);
    set_writable(&object, true);
    let mut altered = bytes.clone();
    altered[mantra_project::identity::COPY_BUFFER_BYTES + 1] ^= 1;
    fs::write(&object, &altered).unwrap();
    // Streaming verification sees the one changed byte past the first buffer.
    assert!(matches!(
        store.payload_state(&digest),
        PayloadState::Altered { .. }
    ));
    let again = dir.join("out/again.bin");
    let error = store.copy_object_to(&digest, &again).unwrap_err();
    assert!(error.to_string().contains("altered"), "{error}");
    assert!(!again.exists());
    fs::remove_file(&object).unwrap();
    let error = store.copy_object_to(&digest, &again).unwrap_err();
    assert!(error.to_string().contains("missing"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_data_file_registers_the_artifact_its_bytes_register() {
    let dir = scratch("data-file");
    let store = init(&dir.join("project"));
    let csv = root().join("fixtures/one_compartment_oral.csv");
    let from_file =
        register_data_file(&store, &csv, DataKind::SourceCsv, None, &recorder()).unwrap();
    let from_bytes = register_data(
        &store,
        &fs::read(&csv).unwrap(),
        DataKind::SourceCsv,
        None,
        &recorder(),
    )
    .unwrap();
    assert_eq!(from_file, from_bytes);
    let events = root().join(EVENTS_INPUT);
    let canonical = register_data_file(
        &store,
        &events,
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap();
    assert_eq!(
        canonical,
        register_data(
            &store,
            &events_bytes(),
            DataKind::CanonicalEvents,
            None,
            &recorder()
        )
        .unwrap()
    );
    assert!(canonical.events.is_some());
    let _ = fs::remove_dir_all(&dir);
}

fn step_analysis() -> StepAnalysis {
    StepAnalysis {
        schema_version: STEP_ANALYSIS_SCHEMA.into(),
        command: "fit".into(),
        arguments: vec!["--max-iterations".into(), "2".into()],
        requests: BTreeMap::new(),
    }
}

#[test]
fn a_step_outside_the_project_is_located_relatively_or_by_a_variable_and_never_by_configuration() {
    let dir = scratch("step-locators");
    let (store, revision, view, _) = populated(&dir);
    let parent = scratch("step-locators-parent");
    let new_step = |name: &str, parent: Option<PathBuf>, resolver: Option<Resolver>| NewStep {
        name: name.into(),
        revision: &revision,
        view: &view,
        analysis: step_analysis(),
        request_bytes: BTreeMap::new(),
        runtime_policy: default_policy(),
        external: None,
        parent,
        resolver,
    };
    let descriptor_of = |step_dir: &Path| -> StepDescriptor {
        mantra_project::register::read_json_file(&step_dir.join("source/step.json")).unwrap()
    };
    let env = |_: &str| None;

    // In an external manager's folder: the locator climbs out of it and down into the project,
    // and the copy resolves from where it sits.
    let external = create_step(&store, &new_step("ext-001", Some(parent.clone()), None)).unwrap();
    assert_eq!(external, parent.join("ext-001"));
    let Resolver::Relative { path } = descriptor_of(&external).resolver else {
        panic!("{:?}", descriptor_of(&external).resolver);
    };
    assert!(path.starts_with("../../"), "{path}");
    assert!(
        path.ends_with(dir.file_name().unwrap().to_str().unwrap()),
        "{path}"
    );
    let resolved = resolve_step(&external.join("source"), None, &env).unwrap();
    assert_eq!(
        resolved.store.project().project_id,
        store.project().project_id
    );
    // Moved to another depth, the climb lands somewhere else, and the step is a stray copy.
    let stray = scratch("step-locators-stray");
    copy_dir(&external, &stray.join("deeper/ext-001"));
    let error = resolve_step(&stray.join("deeper/ext-001/source"), None, &env).unwrap_err();
    assert!(matches!(error, StepResolveError::Missing(_)), "{error}");

    // An env resolver is written as asked and read back from the variable.
    let by_variable = create_step(
        &store,
        &new_step(
            "env-001",
            Some(parent.clone()),
            Some(Resolver::Env {
                var: "MANTRA_STORE_TEST_PROJECT".into(),
            }),
        ),
    )
    .unwrap();
    assert_eq!(
        descriptor_of(&by_variable).resolver,
        Resolver::Env {
            var: "MANTRA_STORE_TEST_PROJECT".into()
        }
    );
    let root_text = dir.display().to_string();
    let set = |name: &str| (name == "MANTRA_STORE_TEST_PROJECT").then(|| root_text.clone());
    assert!(resolve_step(&by_variable.join("source"), None, &set).is_ok());
    let error = resolve_step(&by_variable.join("source"), None, &env).unwrap_err();
    assert!(error.to_string().contains("(unset)"), "{error}");

    // A configured resolver is refused at creation: nothing reads one yet.
    let error = create_step(
        &store,
        &new_step(
            "cfg-001",
            Some(parent.clone()),
            Some(Resolver::Configured {
                name: "cluster".into(),
            }),
        ),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("a configured resolver is read by no version yet"),
        "{error}"
    );
    assert!(!parent.join("cfg-001").exists(), "nothing was written");

    // A directory that already exists is a copy's business, not new-step's.
    let error = create_step(&store, &new_step("ext-001", Some(parent.clone()), None)).unwrap_err();
    assert!(error.to_string().contains("exists"), "{error}");
    assert!(error.to_string().contains("ext-001"), "{error}");
    // A parent that is a file cannot hold a step.
    let file = parent.join("not-a-folder");
    fs::write(&file, b"").unwrap();
    let error = create_step(&store, &new_step("in-file", Some(file.clone()), None)).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error.to_string().contains("in-file"),
        "the refused path is named: {error}"
    );
    for d in [&dir, &parent, &stray] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn a_submission_refuses_an_edited_model_that_does_not_load_and_a_policy_that_is_not_json() {
    let dir = scratch("submit-refusals");
    let (store, revision, view, _) = populated(&dir);
    let step_dir = create_step(
        &store,
        &NewStep {
            name: "step-001".into(),
            revision: &revision,
            view: &view,
            analysis: step_analysis(),
            request_bytes: BTreeMap::new(),
            runtime_policy: default_policy(),
            external: None,
            parent: None,
            resolver: None,
        },
    )
    .unwrap();
    let source = step_dir.join("source");
    let env = |_: &str| None;
    let resolved = resolve_step(&source, None, &env).unwrap();
    let revisions_before = store.list_ids(layout::REVISIONS_DIR).unwrap().len();

    // Edited bytes that are no model package: the new revision is refused by the loader, and
    // no revision is recorded for them.
    let original = fs::read(source.join("model.json")).unwrap();
    fs::write(
        source.join("model.json"),
        b"{\"schema_version\": \"nope\"}\n",
    )
    .unwrap();
    let error = prepare_submission(&resolved, &default_policy(), "0.1.0", &recorder()).unwrap_err();
    assert!(error.to_string().contains("model package"), "{error}");
    assert_eq!(
        store.list_ids(layout::REVISIONS_DIR).unwrap().len(),
        revisions_before
    );
    fs::write(source.join("model.json"), &original).unwrap();
    assert!(prepare_submission(&resolved, &default_policy(), "0.1.0", &recorder()).is_ok());

    // A policy that is not JSON is refused by name on either side, never compared as equal
    // because neither parses.
    let error = prepare_submission(&resolved, b"not json\n", "0.1.0", &recorder()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("the resolved runtime policy is not JSON"),
        "{error}"
    );
    fs::write(source.join("runtime-policy.json"), b"not json\n").unwrap();
    let error = prepare_submission(&resolved, b"not json\n", "0.1.0", &recorder()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("runtime-policy.json is not JSON"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_receipt_is_written_beside_the_step_and_refused_where_its_output_cannot_be() {
    let dir = scratch("receipt");
    let (store, revision, view, _) = populated(&dir);
    let step_dir = create_step(
        &store,
        &NewStep {
            name: "step-001".into(),
            revision: &revision,
            view: &view,
            analysis: step_analysis(),
            request_bytes: BTreeMap::new(),
            runtime_policy: default_policy(),
            external: None,
            parent: None,
            resolver: None,
        },
    )
    .unwrap();
    let env = |_: &str| None;
    let resolved = resolve_step(&step_dir.join("source"), None, &env).unwrap();
    let receipt = StepReceipt {
        schema_version: STEP_RECEIPT_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        attempt_id: "fit-20261018-090000-0001".into(),
        analysis_id: "an-".to_string() + &"0".repeat(64),
        revision_id: revision.revision_id.clone(),
        disposition: StepInputDisposition::ReusedOrigin,
        submitted_at: "2026-10-18T09:00:00Z".into(),
        job_dir: dir
            .join("jobs/fit-20261018-090000-0001")
            .display()
            .to_string(),
        external: None,
    };
    let output = step_dir.join("output");
    // The output directory is a file: it cannot be made.
    fs::remove_dir_all(&output).unwrap();
    fs::write(&output, b"").unwrap();
    let error = write_receipt(&resolved, &receipt).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(error.to_string().contains("output"), "{error}");
    // The receipt's own path is a directory: it cannot be written over.
    fs::remove_file(&output).unwrap();
    fs::create_dir_all(output.join("receipt-fit-20261018-090000-0001.json/held")).unwrap();
    let error = write_receipt(&resolved, &receipt).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("receipt-fit-20261018-090000-0001.json"),
        "{error}"
    );
    // Cleared, the receipt lands in output/, outside the copy boundary.
    fs::remove_dir_all(output.join("receipt-fit-20261018-090000-0001.json")).unwrap();
    let path = write_receipt(&resolved, &receipt).unwrap();
    assert_eq!(path, output.join("receipt-fit-20261018-090000-0001.json"));
    let read: StepReceipt = mantra_project::register::read_json_file(&path).unwrap();
    assert_eq!(read, receipt);
    assert!(!step_dir
        .join("source")
        .join("receipt-fit-20261018-090000-0001.json")
        .exists());
    let _ = fs::remove_dir_all(&dir);
}

// ---- rare branches of the store: refusals, interrupted writes, verification findings ------

/// A copy of the committed store (`validation/project/fixtures/store`) under a scratch root.
fn committed_copy(label: &str) -> (PathBuf, Store) {
    let dir = scratch(label).join("store");
    copy_dir(&root().join(mantra_project::fixtures::STORE_FIXTURE), &dir);
    let store = Store::open(&dir).unwrap();
    (dir, store)
}

#[test]
fn a_ref_of_every_kind_is_checked_against_its_own_directory() {
    let (_dir, store) = committed_copy("ref-kinds");
    let data_id = store.list_ids(layout::DATA_DIR).unwrap()[0].clone();
    let correction_id = store.list_ids(layout::CORRECTIONS_DIR).unwrap()[0].clone();
    let revision_id = store.resolve("base").unwrap();
    let view_id = store.resolve("trial").unwrap();
    // A data ref and a correction ref name manifests that are there: accepted and resolved.
    store
        .set_ref(
            "events",
            RefTarget {
                kind: RefKind::Data,
                id: data_id.clone(),
            },
        )
        .unwrap();
    store
        .set_ref(
            "fix",
            RefTarget {
                kind: RefKind::Correction,
                id: correction_id.clone(),
            },
        )
        .unwrap();
    assert_eq!(store.resolve("events").unwrap(), data_id);
    assert_eq!(store.resolve("fix").unwrap(), correction_id);
    // The same kinds pointed at an id that exists only in another directory are refused: the
    // target is looked for where its kind lives, not anywhere in the project.
    for (kind, id) in [
        (RefKind::Data, revision_id.clone()),
        (RefKind::Correction, view_id.clone()),
    ] {
        let error = store
            .set_ref(
                "wrong",
                RefTarget {
                    kind,
                    id: id.clone(),
                },
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("is not in the project"), "{error}");
        assert!(error.contains(&id), "{error}");
    }
    assert!(store.resolve("wrong").is_err());
    assert!(store.verify().unwrap().dangling_refs.is_empty());
}

#[cfg(unix)]
#[test]
fn an_object_that_cannot_be_installed_is_an_error_naming_it_and_leaves_no_temporary_file() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("install-failure");
    let store = init(&dir.join("project"));
    let tmp = dir.join("project").join(layout::OBJECTS_TMP_DIR);
    let leftovers = || -> Vec<PathBuf> {
        fs::read_dir(&tmp)
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    };

    // The object's prefix directory cannot be created: a file stands where it must go.
    let blocked = b"an object whose prefix directory is a file".to_vec();
    let blocked_digest = Digest::of_bytes(&blocked);
    let prefix = store.object_path(&blocked_digest);
    let prefix = prefix.parent().unwrap();
    fs::write(prefix, b"in the way").unwrap();
    let error = store.publish_object(&blocked).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&store.object_path(&blocked_digest).display().to_string()),
        "{error}"
    );
    // The state says what stands in the way, by the system's own words.
    assert!(
        matches!(
            store.payload_state(&blocked_digest),
            PayloadState::Inaccessible { .. }
        ),
        "{:?}",
        store.payload_state(&blocked_digest)
    );
    assert!(leftovers().is_empty(), "{:?}", leftovers());
    fs::remove_file(prefix).unwrap();
    assert_eq!(store.payload_state(&blocked_digest), PayloadState::Missing);

    // The prefix directory exists but the rename into it is refused.
    let refused = b"an object whose prefix directory is read-only".to_vec();
    let refused_digest = Digest::of_bytes(&refused);
    let prefix = store.object_path(&refused_digest);
    let prefix = prefix.parent().unwrap();
    fs::create_dir_all(prefix).unwrap();
    fs::set_permissions(prefix, fs::Permissions::from_mode(0o555)).unwrap();
    let error = store.publish_object(&refused).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert_eq!(store.payload_state(&refused_digest), PayloadState::Missing);
    assert!(leftovers().is_empty(), "{:?}", leftovers());
    fs::set_permissions(prefix, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(store.publish_object(&refused).unwrap(), refused_digest);
    assert_eq!(store.payload_state(&refused_digest), PayloadState::Present);

    // A file published under a digest the caller computed, which cannot be opened: the error
    // is the file's, not a claim that it was altered.
    let claimed = Digest::of_bytes(b"a file that is not there");
    let error = store
        .publish_file(&dir.join("not-there.bin"), Some(&claimed))
        .unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(!error.to_string().contains("altered"), "{error}");
    assert_eq!(store.payload_state(&claimed), PayloadState::Missing);
    assert!(leftovers().is_empty(), "{:?}", leftovers());

    // A copy whose target directory cannot be made: a file stands where it must go.
    fs::write(dir.join("file"), b"not a directory").unwrap();
    let error = store
        .copy_object_to(&refused_digest, &dir.join("file/out.bin"))
        .unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&dir.join("file").display().to_string()),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_collected_marker_that_cannot_be_removed_fails_the_publication_by_name() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("marker-stuck");
    let store = init(&dir.join("project"));
    let bytes = b"bytes a collection removed".to_vec();
    let digest = Digest::of_bytes(&bytes);
    let collected = dir.join("project").join(layout::COLLECTED_DIR);
    fs::create_dir_all(&collected).unwrap();
    mantra_jobs::write_json_atomically(
        &collected.join(format!("{}.json", digest.hex)),
        &CollectedMarker {
            digest: digest.clone(),
            runs: vec!["run-x".into()],
            recorded_at: "2026-10-18T09:00:00Z".into(),
        },
    )
    .unwrap();
    assert!(matches!(
        store.payload_state(&digest),
        PayloadState::Collected { .. }
    ));
    fs::set_permissions(&collected, fs::Permissions::from_mode(0o555)).unwrap();
    // The marker cannot go: the publication reports it rather than leaving a present object
    // beside a marker that says it was collected.
    let error = store.publish_object(&bytes).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&store.object_path(&digest).display().to_string()),
        "{error}"
    );
    fs::set_permissions(&collected, fs::Permissions::from_mode(0o755)).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_derived_dataset_that_cannot_be_cached_is_an_error_naming_the_cache() {
    use std::os::unix::fs::PermissionsExt;
    let (dir, store) = committed_copy("cache-readonly");
    let excluded = store
        .view(&store.resolve("trial-excluded").unwrap())
        .unwrap();
    let cache = dir.join(layout::DERIVED_CACHE_DIR);
    fs::create_dir_all(&cache).unwrap();
    fs::set_permissions(&cache, fs::Permissions::from_mode(0o555)).unwrap();
    let error = store.payload_path(&excluded.effective.digest).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(
        error.to_string().contains(layout::DERIVED_CACHE_DIR),
        "{error}"
    );
    assert!(
        fs::read_dir(&cache).unwrap().next().is_none(),
        "nothing was left in the cache"
    );
    fs::set_permissions(&cache, fs::Permissions::from_mode(0o755)).unwrap();
    let derived = store.payload_path(&excluded.effective.digest).unwrap();
    assert_eq!(
        Digest::of_bytes(&fs::read(&derived).unwrap()),
        excluded.effective.digest
    );
}

#[test]
fn a_manifest_that_cannot_be_serialized_is_not_written() {
    let dir = scratch("unserializable");
    let store = init(&dir);
    // serde_json refuses a map whose keys are not strings.
    let value: BTreeMap<(u8, u8), u8> = BTreeMap::from([((1, 2), 3)]);
    let path = dir.join(layout::manifest_path(layout::REVISIONS_DIR, "rev:bad"));
    let error = store
        .write_manifest(layout::REVISIONS_DIR, "rev:bad", &value)
        .unwrap_err();
    assert!(
        matches!(&error, StoreError::Parse { path: p, .. } if *p == path),
        "{error}"
    );
    assert!(!path.exists());
    let error = store
        .replace_manifest(layout::REVISIONS_DIR, "rev:bad", &value)
        .unwrap_err();
    assert!(
        matches!(&error, StoreError::Parse { path: p, .. } if *p == path),
        "{error}"
    );
    assert!(!path.exists());
    assert!(store.list_ids(layout::REVISIONS_DIR).unwrap().is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn listing_a_manifest_directory_that_is_a_file_is_an_error_not_an_empty_listing() {
    let dir = scratch("list-file");
    let store = init(&dir);
    let error = store.list_ids(layout::PROJECT_FILE).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    assert!(error.to_string().contains(layout::PROJECT_FILE), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_comparison_whose_candidate_has_no_run_is_recorded_with_that_standing() {
    let dir = scratch("runless-candidate");
    let (store, _, _, analysis) = populated(&dir);
    let golden = ingest_bundle(
        &store,
        &root().join(GOLDEN_BUNDLE),
        &JobId::parse("import-20261018-090000-0001").unwrap(),
        &recorder(),
    )
    .unwrap();
    // An attempt that ended without writing a result: nothing to compare, no run to check.
    let failed = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: "fit-20261018-090000-0002".into(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state: JobState::Completed,
            started_at: Some("2026-10-18T09:00:00Z".into()),
            ended_at: Some("2026-10-18T09:01:00Z".into()),
            exit: None,
        },
        environment: golden.run.environment.clone(),
        runtime: RuntimeRecord::default(),
        scientific_status: None,
        warnings_count: 0,
        failures_count: 0,
        run_id: None,
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    store.record_attempt(&failed).unwrap();
    let comparison = compare(
        &store,
        &golden.attempt.attempt_id,
        std::slice::from_ref(&failed.attempt_id),
        None,
        &recorder(),
    )
    .unwrap();
    assert!(matches!(
        &comparison.candidate(&failed.attempt_id).unwrap().standing,
        comparison::Standing::Indeterminate { reason } if reason == "no result was recorded"
    ));
    // The candidate has no run whose outputs a collection could have taken: nothing to check.
    assert_eq!(
        store.record_comparison(&comparison).unwrap(),
        ManifestWrite::Written
    );
    assert_eq!(
        store.comparison(&comparison.comparison_id).unwrap(),
        comparison
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_correction_naming_a_view_the_project_lacks_is_refused_and_found_by_verify() {
    let (_dir, store) = committed_copy("correction-view");
    let absent = format!("view:{}", "0".repeat(64));
    let correction = DataCorrection {
        schema_version: DATA_CORRECTION_SCHEMA.into(),
        correction_id: String::new(),
        supersedes: store.resolve("trial").unwrap(),
        by: absent.clone(),
        reason: "the corrected view was never registered".into(),
        recorded_at: "2026-10-18T09:00:00Z".into(),
        agent: recorder().agent,
    }
    .with_id()
    .unwrap();
    let error = store.record_correction(&correction).unwrap_err();
    assert!(
        matches!(&error, StoreError::NotFound { kind: "view", id } if *id == absent),
        "{error}"
    );
    assert_eq!(
        error.to_string(),
        format!("no view {absent} in the project")
    );
    assert!(!store.manifest_exists(layout::CORRECTIONS_DIR, &correction.correction_id));
    // The same manifest placed by hand: verification names the view it cannot find.
    store
        .write_manifest(
            layout::CORRECTIONS_DIR,
            &correction.correction_id,
            &correction,
        )
        .unwrap();
    let verification = store.verify().unwrap();
    assert!(!verification.valid);
    let check = verification
        .manifests
        .iter()
        .find(|m| m.id == correction.correction_id)
        .unwrap();
    assert_eq!(check.kind, "correction");
    assert_eq!(
        check.errors,
        vec![format!("view {absent} is not in the project")]
    );
}

#[test]
fn verify_names_a_view_without_its_source_a_whole_view_off_its_payload_and_a_stray_file() {
    let (dir, store) = committed_copy("view-findings");
    let data_id = store
        .list_ids(layout::DATA_DIR)
        .unwrap()
        .into_iter()
        .find(|id| store.data(id).unwrap().kind == DataKind::CanonicalEvents)
        .unwrap();
    let data = store.data(&data_id).unwrap();
    let summary = data.events.as_ref().unwrap();

    // A whole view that pins a digest other than its source's payload.
    let off = DataView {
        schema_version: DATA_VIEW_SCHEMA.into(),
        view_id: String::new(),
        source: data_id.clone(),
        selection: Selection::Whole,
        effective: EffectiveData {
            digest: Digest::of_bytes(b"not the source's payload"),
            record_count: summary.record_count,
            subject_count: summary.subject_count,
        },
    }
    .with_id()
    .unwrap();
    assert_eq!(store.record_view(&off).unwrap(), ManifestWrite::Written);

    // A view whose source is not in the project: refused by the recorder, and found when it
    // is placed by hand.
    let orphan_source = format!("data:{}", "0".repeat(64));
    let sourceless = DataView {
        schema_version: DATA_VIEW_SCHEMA.into(),
        view_id: String::new(),
        source: orphan_source.clone(),
        selection: Selection::Whole,
        effective: EffectiveData {
            digest: data.payload.clone(),
            record_count: summary.record_count,
            subject_count: summary.subject_count,
        },
    }
    .with_id()
    .unwrap();
    let error = store.record_view(&sourceless).unwrap_err();
    assert!(
        matches!(&error, StoreError::NotFound { kind: "data", id } if *id == orphan_source),
        "{error}"
    );
    store
        .write_manifest(layout::VIEWS_DIR, &sourceless.view_id, &sourceless)
        .unwrap();

    // A file in the views directory that is not a manifest of that id form.
    fs::write(dir.join(layout::VIEWS_DIR).join("stray.json"), b"{").unwrap();
    assert!(store
        .list_ids(layout::VIEWS_DIR)
        .unwrap()
        .contains(&"stray".to_string()));
    assert_eq!(
        store::id_from_file_stem(layout::VIEWS_DIR, "stray"),
        "stray"
    );

    for verification in [store.verify().unwrap(), store.verify_rederiving().unwrap()] {
        assert!(!verification.valid);
        let errors = |id: &str| -> Vec<String> {
            verification
                .manifests
                .iter()
                .find(|m| m.kind == "view" && m.id == id)
                .unwrap_or_else(|| panic!("no check for {id}"))
                .errors
                .clone()
        };
        assert_eq!(
            errors(&off.view_id),
            vec![format!(
                "a whole view of {data_id} pins {}, not its payload {}",
                off.effective.digest, data.payload
            )]
        );
        assert_eq!(
            errors(&sourceless.view_id),
            vec![format!("source {orphan_source} is not in the project")]
        );
        let stray = errors("stray");
        assert_eq!(stray.len(), 1, "{stray:?}");
        assert!(stray[0].contains("stray.json"), "{stray:?}");
        // Every other view still verifies: a finding is the manifest's own.
        assert!(verification
            .manifests
            .iter()
            .filter(|m| m.kind == "view")
            .filter(
                |m| ![off.view_id.as_str(), sourceless.view_id.as_str(), "stray"]
                    .contains(&m.id.as_str())
            )
            .all(|m| m.errors.is_empty()));
    }
}

#[test]
fn a_filtered_view_whose_source_object_is_gone_does_not_rederive() {
    let (_dir, store) = committed_copy("rederive-missing");
    let excluded_id = store.resolve("trial-excluded").unwrap();
    let excluded = store.view(&excluded_id).unwrap();
    let source = store.data(&excluded.source).unwrap();
    let object = store.object_path(&source.payload);
    set_writable(&object, true);
    fs::remove_file(&object).unwrap();
    // The ordinary verification parses the view and reports the payload; only the
    // re-deriving one re-resolves the selection, and says why it cannot.
    let plain = store.verify().unwrap();
    assert!(plain
        .manifests
        .iter()
        .find(|m| m.id == excluded_id)
        .unwrap()
        .errors
        .is_empty());
    // Missing: the source's payload, and with it the dataset derived from it.
    let missing: std::collections::BTreeSet<&str> = plain
        .payloads
        .iter()
        .filter(|p| p.state == PayloadState::Missing)
        .map(|p| p.digest.hex.as_str())
        .collect();
    assert_eq!(
        missing,
        [
            source.payload.hex.as_str(),
            excluded.effective.digest.hex.as_str()
        ]
        .into_iter()
        .collect()
    );
    let rederived = store.verify_rederiving().unwrap();
    let check = rederived
        .manifests
        .iter()
        .find(|m| m.id == excluded_id)
        .unwrap();
    assert_eq!(check.errors.len(), 1, "{:?}", check.errors);
    assert!(
        check.errors[0].starts_with("its selection does not resolve: "),
        "{:?}",
        check.errors
    );
    assert!(
        check.errors[0].contains(&format!("payload {} is missing", source.payload)),
        "{:?}",
        check.errors
    );
    assert!(!rederived.valid);
}

/// Issue #467: the projects under a directory, with a store's own directories and archives never
/// taken for projects, and one that does not open listed with the reason.
#[test]
fn projects_are_found_under_a_directory_and_what_is_not_one_is_not() {
    let dir = scratch("find");
    let outer = dir.join("trials/outer");
    let (store, ..) = populated(&outer);
    // Nested in a project, outside its own directories.
    init(&outer.join("analyses/nested"));
    // Copies of a `project.json` where a store keeps its own files, and in an archive.
    let stray = fs::read(outer.join("project.json")).unwrap();
    for own in [
        "objects/x",
        "jobs/job-1/project",
        "steps/s/input",
        "cache/derived/d",
        "index/i",
        "manifests/x",
    ] {
        fs::create_dir_all(outer.join(own)).unwrap();
        fs::write(outer.join(own).join("project.json"), &stray).unwrap();
    }
    export_archive(
        &store,
        &dir.join("trials/archived"),
        &ExportOptions::default(),
        &recorder(),
    )
    .unwrap();
    assert!(dir.join("trials/archived/project.json").is_file());
    // Outside a project those names are ordinary directories.
    init(&dir.join("jobs/plain"));
    // A later layout, with a field this version does not know, and a file that is not JSON.
    let later = dir.join("later");
    fs::create_dir_all(&later).unwrap();
    fs::write(
        later.join("project.json"),
        serde_json::json!({
            "schema_version": "mantra.project/v1alpha1", "project_id": "proj-x", "name": "later",
            "layout_version": 99, "new_field": true
        })
        .to_string(),
    )
    .unwrap();
    let broken = dir.join("broken");
    fs::create_dir_all(&broken).unwrap();
    fs::write(broken.join("project.json"), "{").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outer, dir.join("link")).unwrap();

    let found = find_projects(&dir, None).unwrap();
    assert_eq!(found.schema_version, PROJECT_FIND_SCHEMA);
    let paths: Vec<_> = found
        .projects
        .iter()
        .map(|p| p.path.strip_prefix(&dir).unwrap().to_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        [
            "broken",
            "jobs/plain",
            "later",
            "trials/outer",
            "trials/outer/analyses/nested"
        ]
    );
    assert!(found.unread.is_empty());

    let first = &found.projects[3];
    assert!(first.opens && first.reason.is_none());
    assert_eq!(first.name.as_deref(), Some("store-test"));
    assert_eq!(first.layout_version, Some(1));
    assert_eq!(
        first.refs_generation,
        Some(store.refs().unwrap().generation)
    );
    let counts = first.manifests.as_ref().unwrap();
    // Every kind `project ls` lists, with its count, none left out where it is zero.
    for (_, listing, kind_dir) in store::manifest_kinds() {
        assert_eq!(counts[listing], store.list_ids(kind_dir).unwrap().len());
    }
    assert_eq!(counts.len(), store::manifest_kinds().count());
    assert_eq!((counts["revisions"], counts["figures"]), (1, 0));
    // The generation is the names' own: a change of a name raises it.
    store
        .update_refs(None, |refs| {
            refs.clear();
        })
        .unwrap();
    let again = find_projects(&outer, Some(0)).unwrap();
    assert_eq!(again.projects.len(), 1);
    assert_eq!(
        again.projects[0].refs_generation,
        first.refs_generation.map(|g| g + 1)
    );

    let later = &found.projects[2];
    assert_eq!((later.opens, later.layout_version), (false, Some(99)));
    assert_eq!(later.project_id.as_deref(), Some("proj-x"));
    assert!(later.reason.as_ref().unwrap().contains("layout version 99"));
    // Unknown is null, never a count of zero.
    assert!(later.manifests.is_none() && later.refs_generation.is_none());
    assert!(!found.projects[0].opens && found.projects[0].name.is_none());

    // The depth counts directories below the one given.
    let shallow = |depth| find_projects(&dir, Some(depth)).unwrap().projects.len();
    assert_eq!((shallow(0), shallow(1), shallow(2)), (0, 2, 4));
    assert!(find_projects(&dir.join("absent"), None)
        .unwrap_err()
        .to_string()
        .contains("absent"));
    let _ = fs::remove_dir_all(&dir);
}
