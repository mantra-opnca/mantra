//! The Stage 1 store against the acceptance rows of issue #274's validation table
//! (`docs/project-contract.md` sections 8 to 10, 12).

use mantra_interop::bundle::verify_run_bundle;
use mantra_jobs::{JobId, JobState};
use mantra_project::fixtures::{EVENTS_INPUT, GOLDEN_BUNDLE, MODEL_INPUT};
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::steps::STEP_ANALYSIS_SCHEMA;
use mantra_project::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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
    assert_eq!(ingested.run.bundle_id, "run-20261016045547");
    assert_eq!(ingested.run.run_id, "run-run-20261016045547");
    assert_eq!(ingested.run.attempt_id, attempt.as_str());
    assert_eq!(
        ingested.attempt.run_id.as_deref(),
        Some("run-run-20261016045547")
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
