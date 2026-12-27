use mantra_project::fingerprint::{analysis_fingerprint, ResolvedAnalysis};
use mantra_project::fixtures::{
    fixture_bytes, stage0_fixtures, stage2_fixtures, store_fixture, tree_files, FIXTURES_DIR,
    GOLDEN_MANIFEST, STORE_FIXTURE,
};
use mantra_project::identity::Digest;
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> serde_json::Value {
    let bytes = std::fs::read(root().join(FIXTURES_DIR).join(name))
        .unwrap_or_else(|e| panic!("read fixture {name}: {e}"));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse fixture {name}: {e}"))
}

fn read<T: serde::de::DeserializeOwned>(name: &str) -> T {
    serde_json::from_value(fixture(name)).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
}

#[test]
fn every_project_fixture_parses_and_reserializes_byte_identically() {
    let generated = stage0_fixtures(&root()).unwrap();
    assert_eq!(generated.len(), 23);
    for (name, value) in &generated {
        let path = root().join(FIXTURES_DIR).join(name);
        let committed = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{name}: {e}; run `just project-fixtures`"));
        assert_eq!(
            committed,
            fixture_bytes(value),
            "{name} differs from what the generator writes; run `just project-fixtures`"
        );
    }
    // Each typed manifest round-trips through its type with no field lost or defaulted.
    macro_rules! round_trip {
        ($name:expr, $ty:ty) => {{
            let value = fixture($name);
            let typed: $ty = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(&typed).unwrap(), value, "{}", $name);
            typed
        }};
    }
    round_trip!("project.json", Project);
    round_trip!("refs.json", ProjectRefs);
    for name in [
        "revision_root.json",
        "revision_transformed.json",
        "revision_second_root.json",
        "revision_composed.json",
        "revision_imported.json",
    ] {
        let revision = round_trip!(name, ModelRevision);
        revision
            .validate()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    for name in [
        "data_source.json",
        "data_binding.json",
        "data_binding_report.json",
        "data_events.json",
    ] {
        let artifact = round_trip!(name, DataArtifact);
        artifact
            .validate()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    round_trip!("view_whole.json", DataView).validate().unwrap();
    round_trip!("analysis_fit.json", Analysis)
        .validate()
        .unwrap();
    for name in [
        "attempt_completed.json",
        "attempt_failed.json",
        "attempt_cancelled.json",
    ] {
        let attempt = round_trip!(name, Attempt);
        attempt.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    round_trip!("run_record_from_golden_bundle.json", RunRecord)
        .validate()
        .unwrap();
    round_trip!("step.json", StepDescriptor).validate().unwrap();
    round_trip!("step_receipt.json", StepReceipt);
    round_trip!("jobs/request.json", mantra_jobs::JobRequest);
    round_trip!("jobs/supervisor.json", mantra_jobs::JobSupervisorRecord);
    round_trip!("jobs/exit.json", mantra_jobs::JobExit);
    round_trip!("job_status.json", mantra_jobs::JobStatus);
    // The Stage 2 fixtures (issue #290) are read from the committed store.
    let stage2 = stage2_fixtures(&root().join(STORE_FIXTURE)).unwrap();
    assert_eq!(stage2.len(), 11);
    for (name, value) in &stage2 {
        let committed = std::fs::read(root().join(FIXTURES_DIR).join(name))
            .unwrap_or_else(|e| panic!("{name}: {e}; run `just project-fixtures`"));
        assert_eq!(
            committed,
            fixture_bytes(value),
            "{name} differs from what the generator writes; run `just project-fixtures`"
        );
    }
    let comparison = round_trip!("comparison.json", Comparison);
    comparison.validate().unwrap();
    assert_eq!(comparison.counts.candidates, 4);
    assert_eq!(comparison.counts.compared, 3);
    assert_eq!(comparison.counts.indeterminate, 1);
    let decision = round_trip!("decision.json", Decision);
    decision.validate().unwrap();
    assert_eq!(decision.comparison, comparison.comparison_id);
    round_trip!("run_table.json", RunTable);
    round_trip!("project_archive.json", ArchiveManifest)
        .validate()
        .unwrap();
    // The worked example's records (issue #274), read from the same store.
    let typed = round_trip!("revision_transformed_typed.json", ModelRevision);
    typed.validate().unwrap();
    match &typed.derivation {
        Derivation::TransformedFrom {
            operations, diff, ..
        } => {
            assert_eq!(operations.len(), 1);
            assert_eq!(operations[0].word(), "add_peripheral");
            assert!(diff.as_ref().is_some_and(|d| !d.changes.is_empty()));
        }
        other => panic!("a typed transform, not {}", other.kind()),
    }
    assert_eq!(typed.capture, Capture::Recorded);
    let warm = round_trip!("revision_initialized.json", ModelRevision);
    warm.validate().unwrap();
    match &warm.derivation {
        Derivation::InitializedFrom { base, transfer, .. } => {
            assert_eq!(
                base, &typed.revision_id,
                "the structure kept is the transform's"
            );
            assert_eq!(
                transfer.kept_declared,
                vec!["Q".to_string(), "VP".to_string()]
            );
            assert!(transfer.parameters.contains_key("omega(ETA_CL,ETA_V)"));
            let status = transfer.source_status.as_ref().unwrap();
            assert!(status.converged && !status.accepted_unconverged);
            assert_eq!(status.objective, "LaplaceContinuous");
        }
        other => panic!("a transfer, not {}", other.kind()),
    }
    round_trip!("correction.json", DataCorrection)
        .validate()
        .unwrap();
    // A dry run over the committed store: the comparison, the decision and the golden ref reach
    // every run, and the attempt a revision was initialized from is named as such.
    let collection = round_trip!("project_gc.json", GcReport);
    assert!(!collection.applied && collection.unreached_runs.is_empty());
    assert!(collection.run_outputs.is_empty() && collection.bytes.total == 0);
    assert!(collection
        .retained_runs
        .iter()
        .any(|r| r.because.iter().any(|b| b.contains("initialized from it"))));
    let staleness = round_trip!("staleness_report.json", StalenessReport);
    assert_eq!(staleness.counts["requires_recomputation"], 1);
    let lineage = round_trip!("lineage.json", Lineage);
    assert_eq!(
        lineage
            .descendants
            .iter()
            .map(|e| e.relation.as_str())
            .collect::<Vec<_>>(),
        ["transformed_from", "initialized_from_base"]
    );
}

#[test]
fn identical_model_bytes_with_different_derivations_are_different_revisions() {
    let root: ModelRevision = read("revision_root.json");
    let transformed: ModelRevision = read("revision_transformed.json");
    let second: ModelRevision = read("revision_second_root.json");
    assert_eq!(root.model, transformed.model, "one object");
    assert_eq!(root.model, second.model, "one object");
    assert_ne!(root.revision_id, transformed.revision_id);
    assert_ne!(root.revision_id, second.revision_id);
    assert_eq!(root.derivation, Derivation::Created);
    assert_eq!(second.derivation, Derivation::Created);
    assert_eq!(second.capture, Capture::Asserted);
    assert_eq!(
        transformed.derivation.sources(),
        vec![root.revision_id.as_str()]
    );
    // A note is content: changing it changes the id, as a name (a ref) would not.
    let mut renamed = root.clone();
    renamed.note = Some("another note".into());
    assert_ne!(renamed.computed_id().unwrap(), root.revision_id);
    assert!(renamed.validate().is_err(), "a stale id is refused");
}

#[test]
fn a_transform_whose_source_is_its_own_digest_is_refused() {
    let root: ModelRevision = read("revision_root.json");
    let mut own = root.clone();
    own.derivation = Derivation::TransformedFrom {
        source: String::new(),
        operations: Vec::new(),
        diff: None,
    };
    // Fix the point: the id depends on the derivation, so a self-reference must be found at
    // validation of the recorded manifest, not by construction.
    let id = own.clone().with_id().unwrap().revision_id;
    own.derivation = Derivation::TransformedFrom {
        source: id.clone(),
        operations: Vec::new(),
        diff: None,
    };
    own.revision_id = own.computed_id().unwrap();
    // The id moved with the derivation, so the manifest cannot name itself and be consistent;
    // the graph check catches a forced one.
    let forced = Derivation::TransformedFrom {
        source: "rev:self".into(),
        operations: Vec::new(),
        diff: None,
    };
    assert_eq!(
        validate_acyclic([("rev:self", &forced)]).unwrap_err(),
        ProvenanceError::SelfReference {
            revision: "rev:self".into()
        }
    );
    let composed: ModelRevision = read("revision_composed.json");
    let second: ModelRevision = read("revision_second_root.json");
    let all = [&root, &second, &composed];
    assert!(validate_acyclic(all.iter().map(|r| (r.revision_id.as_str(), &r.derivation))).is_ok());
    let empty = ModelRevision {
        derivation: Derivation::ComposedFrom {
            sources: vec![],
            composition: None,
        },
        ..root.clone()
    }
    .with_id()
    .unwrap();
    assert!(empty
        .validate()
        .unwrap_err()
        .contains("at least one source"));
}

#[test]
fn a_revision_opens_without_its_ancestors() {
    let composed: ModelRevision = read("revision_composed.json");
    // The manifest carries the whole model by digest; no field of it is a delta, and the type
    // has no ancestor-walking API. Opening is resolving one digest.
    let model_bytes = std::fs::read(root().join(mantra_project::fixtures::MODEL_INPUT)).unwrap();
    assert_eq!(composed.model.digest, Digest::of_bytes(&model_bytes));
    let package = mantra_model::load_model_package(&model_bytes)
        .unwrap()
        .package;
    assert_eq!(
        composed.model.semantic_hash,
        package.semantic_hash().unwrap()
    );
    assert_eq!(composed.model.package_hash, package.package_hash().unwrap());
    assert_eq!(composed.derivation.sources().len(), 2);
}

fn base_resolved() -> ResolvedAnalysis {
    ResolvedAnalysis {
        command: "fit".into(),
        model_digest: Digest::of_bytes(b"model"),
        model_semantic_hash: "abc".into(),
        view_id: "view:0".into(),
        effective_events_digest: Digest::of_bytes(b"events"),
        requests: BTreeMap::new(),
        runtime_policy: serde_json::json!({"eta_tolerance": 1e-5, "num_threads": 4, "lanes": 2, "execution": {"numerical_mode": "strict"}}),
        arguments: BTreeMap::from([
            ("optimizer".to_string(), serde_json::json!("rtr")),
            ("seed".to_string(), serde_json::json!(7)),
            ("agq_nodes".to_string(), serde_json::json!(1)),
            ("verbosity".to_string(), serde_json::json!("verbose")),
        ]),
        engine_version: "0.1.0".into(),
        schema_versions: BTreeMap::new(),
    }
}

#[test]
fn the_analysis_fingerprint_moves_with_each_effective_input() {
    let base = analysis_fingerprint(&base_resolved()).unwrap();
    assert!(base.starts_with("afp1:"));
    let mut moved: Vec<(&str, ResolvedAnalysis)> = Vec::new();
    let mut a = base_resolved();
    a.model_digest = Digest::of_bytes(b"model2");
    moved.push(("model bytes", a));
    let mut a = base_resolved();
    a.effective_events_digest = Digest::of_bytes(b"events2");
    moved.push(("events digest", a));
    let mut a = base_resolved();
    a.requests.insert(
        "held".into(),
        RequestRef {
            digest: Digest::of_bytes(b"held"),
            schema_version: "mantra.held-parameter-request/v1alpha1".into(),
        },
    );
    moved.push(("held request", a));
    let mut a = base_resolved();
    a.arguments.insert("seed".into(), serde_json::json!(8));
    moved.push(("seed", a));
    let mut a = base_resolved();
    a.arguments.insert("agq_nodes".into(), serde_json::json!(3));
    moved.push(("objective/grid", a));
    let mut a = base_resolved();
    a.runtime_policy["eta_tolerance"] = serde_json::json!(1e-6);
    moved.push(("tolerance", a));
    let mut a = base_resolved();
    a.runtime_policy["execution"]["numerical_mode"] = serde_json::json!("relaxed");
    moved.push(("numerical mode", a));
    let mut a = base_resolved();
    a.engine_version = "0.2.0".into();
    moved.push(("engine version", a));
    let mut a = base_resolved();
    a.command = "fit-pipeline".into();
    moved.push(("command", a));
    for (what, analysis) in moved {
        assert_ne!(
            analysis_fingerprint(&analysis).unwrap(),
            base,
            "{what} must move the fingerprint"
        );
    }
}

#[test]
fn the_analysis_fingerprint_ignores_threads_lanes_progress_flags_and_names() {
    let base = analysis_fingerprint(&base_resolved()).unwrap();
    let mut a = base_resolved();
    a.runtime_policy["num_threads"] = serde_json::json!(1);
    a.runtime_policy["lanes"] = serde_json::json!(8);
    assert_eq!(analysis_fingerprint(&a).unwrap(), base, "threads and lanes");
    let mut a = base_resolved();
    a.runtime_policy
        .as_object_mut()
        .unwrap()
        .remove("num_threads");
    a.runtime_policy.as_object_mut().unwrap().remove("lanes");
    assert_eq!(
        analysis_fingerprint(&a).unwrap(),
        base,
        "absent threads and lanes"
    );
    // The `--threads` and `--lanes` arguments are runtime too (issue #288).
    let mut a = base_resolved();
    a.arguments.insert("threads".into(), serde_json::json!(16));
    a.arguments.insert("lanes".into(), serde_json::json!(4));
    assert_eq!(
        analysis_fingerprint(&a).unwrap(),
        base,
        "thread and lane arguments"
    );
    let mut a = base_resolved();
    a.arguments
        .insert("verbosity".into(), serde_json::json!("quiet"));
    a.arguments
        .insert("progress_file".into(), serde_json::json!("/tmp/p.jsonl"));
    a.arguments
        .insert("color".into(), serde_json::json!("never"));
    a.arguments
        .insert("solver_telemetry".into(), serde_json::json!("/tmp/t.json"));
    assert_eq!(
        analysis_fingerprint(&a).unwrap(),
        base,
        "presentation flags"
    );
    // Names are refs: the analysis manifest pins ids, so a rename touches nothing here.
    let analysis: Analysis = read("analysis_fit.json");
    let refs: ProjectRefs = read("refs.json");
    assert!(refs.refs.values().any(|t| t.id == analysis.model));
    assert!(!serde_json::to_string(&analysis)
        .unwrap()
        .contains("\"base\""));
}

#[test]
fn a_run_record_round_trips_the_golden_bundle_manifest() {
    let bytes = std::fs::read(root().join(GOLDEN_MANIFEST)).unwrap();
    let manifest: mantra_interop::bundle::RunBundleManifest =
        serde_json::from_slice(&bytes).unwrap();
    let record: RunRecord = read("run_record_from_golden_bundle.json");
    assert_eq!(
        record,
        RunRecord::from_bundle_manifest(&manifest, &record.attempt_id)
    );
    let back = record.to_bundle_manifest();
    assert_eq!(back, manifest);
    assert_eq!(
        serde_json::to_vec_pretty(&back).unwrap(),
        serde_json::to_vec_pretty(&manifest).unwrap(),
        "materializes to the manifest's bytes"
    );
    assert_eq!(record.digests().len(), 3 + manifest.artifacts.len());
    assert_eq!(record.events.digest.hex, manifest.events.sha256);
}

#[test]
fn a_step_source_carries_no_attempt_identity_or_token() {
    let value = fixture("step.json");
    let text = serde_json::to_string(&value).unwrap();
    // The origin names the attempt it was refreshed from; nothing names an attempt of this copy.
    let step: StepDescriptor = serde_json::from_value(value.clone()).unwrap();
    step.validate().unwrap();
    for forbidden in [
        "token",
        "submission",
        "result",
        "completed",
        "job_id",
        "receipt",
    ] {
        assert!(
            !text.contains(forbidden),
            "step.json must not carry `{forbidden}`"
        );
    }
    assert!(step.origin.attempt_id.is_some(), "the origin is pinned");
    let receipt: StepReceipt = read("step_receipt.json");
    assert_ne!(Some(&receipt.attempt_id), step.origin.attempt_id.as_ref());
    assert!(receipt.job_dir.starts_with("jobs/"));
    let mut bad = step.clone();
    bad.inputs.model = "../model.json".into();
    assert!(bad.validate().is_err());
}

#[test]
fn the_committed_store_fixture_is_what_the_generator_builds_and_verifies() {
    let committed = tree_files(&root().join(STORE_FIXTURE))
        .unwrap_or_else(|e| panic!("{e}; run `just project-fixtures`"));
    let scratch = std::env::temp_dir().join(format!("mantra-store-fixture-{}", std::process::id()));
    store_fixture(&root(), &scratch).unwrap();
    let generated = tree_files(&scratch).unwrap();
    let _ = std::fs::remove_dir_all(&scratch);
    assert_eq!(
        committed.keys().collect::<Vec<_>>(),
        generated.keys().collect::<Vec<_>>(),
        "the store fixture's files differ from what the generator writes; run `just project-fixtures`"
    );
    for (name, bytes) in &generated {
        assert_eq!(
            committed[name], *bytes,
            "{name} differs from what the generator writes; run `just project-fixtures`"
        );
    }
    let store = Store::open(&root().join(STORE_FIXTURE)).unwrap();
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:?}");
    // One revision per model file, however many bundles brought it (issue #477).
    assert_eq!(verification.counts["revisions"], 5);
    assert_eq!(verification.counts["corrections"], 1);
    assert_eq!(verification.counts["attempts"], 4);
    assert_eq!(verification.counts["runs"], 4);
    assert_eq!(verification.counts["comparisons"], 1);
    assert_eq!(verification.counts["decisions"], 1);
    // Every payload the store fixture names is present, or derived from one that is (the
    // filtered view's dataset), so a relocation of the checkout is nothing to it.
    let excluded = store
        .view(&store.resolve("trial-excluded").unwrap())
        .unwrap();
    for payload in &verification.payloads {
        if payload.digest == excluded.effective.digest {
            assert_eq!(
                payload.state,
                PayloadState::Derivable {
                    view: excluded.view_id.clone()
                }
            );
        } else {
            assert_eq!(payload.state, PayloadState::Present, "{}", payload.digest);
        }
    }
    assert!(store.verify_rederiving().unwrap().valid);
}
