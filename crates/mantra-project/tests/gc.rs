//! Garbage collection against issue #274's retention and crash/concurrency rows
//! (`docs/project-contract.md` section 18), on copies of the committed store.

use mantra_jobs::JobId;
use mantra_jobs::JobState;
use mantra_project::archive::{export_archive, import_archive, ExportOptions, PayloadDisposition};
use mantra_project::fixtures::{rewrite_bundle, tree_files, GOLDEN_BUNDLE, STORE_FIXTURE};
use mantra_project::layout::*;
use mantra_project::*;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

const RECORDED_AT: &str = "2026-10-19T12:00:00Z";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-gc-{label}-{}", std::process::id()));
    if dir.exists() {
        make_writable(&dir);
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_writable(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            make_writable(&path);
        } else {
            let mut permissions = fs::metadata(&path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            fs::set_permissions(&path, permissions).unwrap();
        }
    }
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::write(&target, fs::read(entry.path()).unwrap()).unwrap();
        }
    }
}

/// The attempt no root reaches in `committed_copy`.
const UNNAMED_ATTEMPT: &str = "import-20261019-120000-0009";

/// A copy of the committed store, whose comparison, decision and refs reach every run it holds,
/// plus one more attempt of the golden fit with a different objective under its own runtime
/// policy, ingested and left unnamed: a run no root reaches, whose policy is an input only it and
/// its analysis name.
fn committed_copy(label: &str) -> (PathBuf, Store) {
    let dir = scratch(label).join("store");
    copy_dir(&root().join(STORE_FIXTURE), &dir);
    let store = Store::open(&dir).unwrap();
    let bundle = dir.parent().unwrap().join("unnamed-bundle");
    let shift = |estimates: &mut serde_json::Value| {
        estimates["objective"] = serde_json::json!(estimates["objective"].as_f64().unwrap() + 0.5);
    };
    let loosen = |policy: &mut serde_json::Value| {
        policy["eta_max_iterations"] = serde_json::json!(300);
    };
    rewrite_bundle(
        &root().join(GOLDEN_BUNDLE),
        &bundle,
        "run-20261019120000",
        &[("estimates.json", &shift), ("runtime-policy.json", &loosen)],
    )
    .unwrap();
    ingest_bundle(
        &store,
        &bundle,
        &JobId::parse(UNNAMED_ATTEMPT).unwrap(),
        &recorder(),
    )
    .unwrap();
    (dir, store)
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: None,
        },
        recorded_at: RECORDED_AT.into(),
    }
}

fn dry() -> GcOptions {
    GcOptions::default()
}

fn apply() -> GcOptions {
    GcOptions {
        apply: true,
        evict_jobs: false,
        recorded_at: RECORDED_AT.into(),
    }
}

/// Every run's id with the attempts that record it.
fn attempt_of(store: &Store, run_id: &str) -> String {
    store
        .list_ids(ATTEMPTS_DIR)
        .unwrap()
        .into_iter()
        .find(|id| store.attempt(id).unwrap().run_id.as_deref() == Some(run_id))
        .unwrap()
}

/// The digests every revision, data, view and analysis manifest names: inputs.
fn input_digests(store: &Store) -> BTreeSet<String> {
    let mut inputs = BTreeSet::new();
    for id in store.list_ids(REVISIONS_DIR).unwrap() {
        inputs.insert(store.revision(&id).unwrap().model.digest.hex);
    }
    for id in store.list_ids(DATA_DIR).unwrap() {
        inputs.insert(store.data(&id).unwrap().payload.hex);
    }
    for id in store.list_ids(ANALYSES_DIR).unwrap() {
        let analysis = store.analysis(&id).unwrap();
        inputs.insert(analysis.runtime_policy.hex);
        inputs.extend(analysis.requests.values().map(|r| r.digest.hex.clone()));
    }
    inputs
}

#[test]
fn a_dry_run_writes_nothing_and_names_every_root_that_keeps_a_run() {
    let (dir, store) = committed_copy("dry");
    let before = tree_files(&dir).unwrap();
    let report = collect(&store, &dry()).unwrap();
    assert_eq!(tree_files(&dir).unwrap(), before, "a dry run wrote");
    assert!(!report.applied);
    assert!(report.recorded_at.is_none());

    // The golden attempt is named; the comparison and the decision cite their candidates.
    let golden_run = store
        .attempt(&store.resolve("golden").unwrap())
        .unwrap()
        .run_id
        .unwrap();
    let retained = |run: &str| {
        report
            .retained_runs
            .iter()
            .find(|r| r.run_id == run)
            .map(|r| r.because.clone())
    };
    let because = retained(&golden_run).expect("the named run is retained");
    assert!(because.contains(&"ref golden".to_string()), "{because:?}");
    let comparison = store
        .comparison(&store.resolve("compared").unwrap())
        .unwrap();
    for candidate in &comparison.candidates {
        let run = store
            .attempt(&candidate.attempt_id)
            .unwrap()
            .run_id
            .unwrap();
        let because = retained(&run).expect("a comparison candidate is retained");
        assert!(
            because
                .iter()
                .any(|b| b == &format!("comparison {}", comparison.comparison_id)),
            "{because:?}"
        );
    }
    // Every run is either retained or unreached, never both.
    let all: BTreeSet<String> = store.list_ids(RUNS_DIR).unwrap().into_iter().collect();
    let kept: BTreeSet<String> = report
        .retained_runs
        .iter()
        .map(|r| r.run_id.clone())
        .collect();
    let unreached: BTreeSet<String> = report.unreached_runs.iter().cloned().collect();
    assert!(kept.is_disjoint(&unreached));
    assert_eq!(&kept | &unreached, all);
    assert!(
        !unreached.is_empty(),
        "the committed store holds a run no root reaches"
    );
    // No input is ever a candidate, and every candidate is named only by unreached runs.
    let inputs = input_digests(&store);
    for output in &report.run_outputs {
        assert!(!inputs.contains(&output.digest.hex), "{}", output.digest);
        assert!(output.runs.iter().all(|r| unreached.contains(r)));
    }
    let unnamed_run = store
        .run(&store.attempt(UNNAMED_ATTEMPT).unwrap().run_id.unwrap())
        .unwrap();
    assert!(inputs.contains(&unnamed_run.runtime_policy.digest.hex));
    assert!(report
        .run_outputs
        .iter()
        .all(|o| o.digest != unnamed_run.runtime_policy.digest));
    // The shifted estimates are the run's own output; every other artifact is shared with the
    // golden run, which a ref keeps.
    let estimates: Vec<&Digest> = unnamed_run
        .artifacts
        .iter()
        .filter(|a| a.path == "estimates.json")
        .map(|a| &a.digest)
        .collect();
    assert_eq!(
        report
            .run_outputs
            .iter()
            .map(|o| &o.digest)
            .collect::<Vec<_>>(),
        estimates
    );
    assert_eq!(
        report.bytes.run_outputs,
        report
            .run_outputs
            .iter()
            .map(|o| o.digest.size_bytes)
            .sum::<u64>()
    );
}

#[test]
fn an_applied_collection_keeps_every_manifest_and_input_and_reports_explicit_removal() {
    let (dir, store) = committed_copy("apply");
    let manifests_before = tree_files(&dir.join(MANIFESTS_DIR)).unwrap();
    let refs_before = fs::read(dir.join(REFS_FILE)).unwrap();
    let plan = collect(&store, &dry()).unwrap();
    let report = collect(&store, &apply()).unwrap();
    assert!(report.applied);
    assert_eq!(report.recorded_at.as_deref(), Some(RECORDED_AT));
    assert_eq!(report.run_outputs, plan.run_outputs);

    // Durable records: every manifest (failed and partial attempts included) and the refs.
    assert_eq!(
        tree_files(&dir.join(MANIFESTS_DIR)).unwrap(),
        manifests_before
    );
    assert_eq!(fs::read(dir.join(REFS_FILE)).unwrap(), refs_before);
    for input in input_digests(&store) {
        let digest = store
            .verify()
            .unwrap()
            .payloads
            .into_iter()
            .find(|p| p.digest.hex == input)
            .unwrap();
        assert!(
            matches!(
                digest.state,
                PayloadState::Present | PayloadState::Derivable { .. }
            ),
            "input {} is {}",
            input,
            digest.state.word()
        );
    }

    // Explicit removal, never missing: the project still verifies, and says what went.
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:#?}");
    assert_eq!(
        verification.counts.get("payloads_collected").copied(),
        Some(report.run_outputs.len() as u64)
    );
    assert_eq!(verification.counts.get("payloads_missing"), None);
    for output in &report.run_outputs {
        match store.payload_state(&output.digest) {
            PayloadState::Collected { recorded_at, runs } => {
                assert_eq!(recorded_at, RECORDED_AT);
                assert_eq!(runs, output.runs);
            }
            other => panic!("{} is {}", output.digest, other.word()),
        }
    }

    // An unreached run no longer materializes, by name; a retained one does.
    let unreached = &report.unreached_runs[0];
    let target = dir.parent().unwrap().join("unreached-bundle");
    let error = materialize_run(&store, unreached, &target)
        .unwrap_err()
        .to_string();
    assert!(error.contains("is collected"), "{error}");
    assert!(!target.exists());
    for retained in &report.retained_runs {
        let target = dir
            .parent()
            .unwrap()
            .join(format!("bundle-{}", retained.run_id));
        materialize_run(&store, &retained.run_id, &target).unwrap();
        assert!(
            mantra_interop::bundle::verify_run_bundle(&target)
                .unwrap()
                .valid
        );
    }

    // A second collection finds nothing more to do.
    let again = collect(&store, &apply()).unwrap();
    assert!(again.run_outputs.is_empty());
    assert_eq!(again.bytes.total, 0);
}

#[test]
fn a_run_no_attempt_records_or_whose_attempt_is_unknown_is_a_lease() {
    let (dir, store) = committed_copy("lease");
    let plan = collect(&store, &dry()).unwrap();
    let first = plan.unreached_runs[0].clone();
    // An in-flight job: its run record is published, its attempt not yet registered.
    let attempt = attempt_of(&store, &first);
    let attempt_path = dir.join(manifest_path(ATTEMPTS_DIR, &attempt));
    let attempt_bytes = fs::read(&attempt_path).unwrap();
    fs::remove_file(&attempt_path).unwrap();
    let report = collect(&store, &dry()).unwrap();
    let lease = report
        .retained_runs
        .iter()
        .find(|r| r.run_id == first)
        .unwrap();
    assert_eq!(
        lease.because,
        vec!["lease: no attempt records it".to_string()]
    );
    assert!(report.run_outputs.iter().all(|o| !o.runs.contains(&first)));

    // A registered attempt whose job was lost (`unknown`) may still be replaced: a lease too.
    let mut unknown: Attempt = serde_json::from_slice(&attempt_bytes).unwrap();
    unknown.execution.state = JobState::Unknown;
    store
        .replace_manifest(ATTEMPTS_DIR, &attempt, &unknown)
        .unwrap();
    let report = collect(&store, &apply()).unwrap();
    let lease = report
        .retained_runs
        .iter()
        .find(|r| r.run_id == first)
        .unwrap();
    assert_eq!(
        lease.because,
        vec![format!("lease: attempt {attempt} is unknown")]
    );
    let target = dir.parent().unwrap().join("leased-bundle");
    materialize_run(&store, &first, &target).unwrap();
}

#[test]
fn naming_a_run_keeps_it_and_unnaming_it_releases_it() {
    let (_dir, store) = committed_copy("refs");
    let plan = collect(&store, &dry()).unwrap();
    let run = plan.unreached_runs[0].clone();
    let attempt = attempt_of(&store, &run);
    let generation = store.refs().unwrap().generation;
    store
        .update_refs(Some(generation), |refs| {
            refs.insert(
                "keep-me".into(),
                RefTarget {
                    kind: RefKind::Attempt,
                    id: attempt.clone(),
                },
            );
        })
        .unwrap();
    let kept = collect(&store, &dry()).unwrap();
    assert!(kept
        .retained_runs
        .iter()
        .any(|r| r.run_id == run && r.because == vec!["ref keep-me".to_string()]));
    // A stale generation is refused: two collaborators cannot both move the names.
    assert!(matches!(
        store.update_refs(Some(generation), |refs| {
            refs.remove("keep-me");
        }),
        Err(StoreError::RefsMoved { .. })
    ));
    store
        .update_refs(Some(generation + 1), |refs| {
            refs.remove("keep-me");
        })
        .unwrap();
    let released = collect(&store, &dry()).unwrap();
    assert!(released.unreached_runs.contains(&run));
}

#[test]
fn leftovers_and_caches_are_removed_and_job_directories_only_on_request() {
    let (dir, store) = committed_copy("leftovers");
    // An interrupted object publication, an interrupted manifest write, an object no manifest
    // names, a derived dataset in the cache, and an index file.
    fs::create_dir_all(dir.join(OBJECTS_TMP_DIR)).unwrap();
    fs::write(dir.join(OBJECTS_TMP_DIR).join("abc.123.0"), b"partial").unwrap();
    let stray = dir.join(RUNS_DIR).join(".run-x.json.123.0.tmp");
    fs::write(&stray, b"{").unwrap();
    let orphan = store.publish_object(b"bytes nothing names").unwrap();
    let excluded = store
        .view(&store.resolve("trial-excluded").unwrap())
        .unwrap();
    let derived = store.payload_path(&excluded.effective.digest).unwrap();
    assert!(derived.starts_with(dir.join(DERIVED_CACHE_DIR)));
    fs::create_dir_all(dir.join(INDEX_DIR)).unwrap();
    fs::write(dir.join(INDEX_DIR).join("runs.idx"), b"index").unwrap();
    // A job registered as ended, and one with no attempt yet (running or unregistered).
    let ended = store.resolve("golden").unwrap();
    fs::create_dir_all(dir.join(JOBS_DIR).join(&ended)).unwrap();
    fs::write(dir.join(JOBS_DIR).join(&ended).join("stderr.log"), b"log").unwrap();
    let running = "fit-20261019-120000-0001";
    fs::create_dir_all(dir.join(JOBS_DIR).join(running)).unwrap();
    fs::write(dir.join(JOBS_DIR).join(running).join("request.json"), b"{}").unwrap();

    let report = collect(&store, &apply()).unwrap();
    let paths = |entries: &[gc::CollectedPath]| -> Vec<String> {
        entries.iter().map(|e| e.path.clone()).collect()
    };
    assert_eq!(
        paths(&report.orphans),
        vec![format!("objects/{}", orphan.object_path())]
    );
    assert_eq!(
        paths(&report.temporary_files),
        vec![
            "objects/tmp/abc.123.0".to_string(),
            "manifests/runs/.run-x.json.123.0.tmp".to_string()
        ]
    );
    assert_eq!(
        paths(&report.caches),
        vec![
            format!("cache/derived/{}", excluded.effective.digest.hex),
            "index/runs.idx".to_string()
        ]
    );
    assert!(report.job_directories.is_empty());
    assert_eq!(store.payload_state(&orphan), PayloadState::Missing);
    assert!(!stray.exists());
    assert!(!derived.exists());
    // A cache miss is only that: the dataset is derived again and checked.
    assert_eq!(
        store.payload_path(&excluded.effective.digest).unwrap(),
        derived
    );
    assert!(dir.join(JOBS_DIR).join(&ended).exists());

    let evicting = collect(
        &store,
        &GcOptions {
            evict_jobs: true,
            ..apply()
        },
    )
    .unwrap();
    assert_eq!(
        paths(&evicting.job_directories),
        vec![format!("jobs/{ended}")]
    );
    assert!(!dir.join(JOBS_DIR).join(&ended).exists());
    assert!(dir.join(JOBS_DIR).join(running).exists());
    // The attempt keeps what its job directory held that the record needs.
    assert!(store.attempt(&ended).is_ok());
}

#[test]
fn a_damaged_output_is_kept_and_still_reported() {
    let (dir, store) = committed_copy("damage");
    let plan = collect(&store, &dry()).unwrap();
    let victim = plan.run_outputs[0].digest.clone();
    let path = store.object_path(&victim);
    make_writable(path.parent().unwrap());
    fs::write(&path, b"tampered").unwrap();
    let report = collect(&store, &apply()).unwrap();
    assert!(report.run_outputs.iter().all(|o| o.digest != victim));
    let kept = report
        .kept_outputs
        .iter()
        .find(|o| o.digest == victim)
        .unwrap();
    assert_eq!(kept.state, "altered");
    assert!(path.exists());
    assert!(matches!(
        store.payload_state(&victim),
        PayloadState::Altered { .. }
    ));
    assert!(!store.verify().unwrap().valid);
    let _ = dir;
}

#[test]
fn a_collection_refuses_while_a_publication_holds_the_lock_and_a_writer_waits_for_it() {
    let (dir, store) = committed_copy("race");
    // A publication in progress: the collection refuses by name, and removes nothing.
    let guard = store.publication_guard().unwrap();
    let before = tree_files(&dir).unwrap();
    assert!(matches!(
        collect(&store, &apply()),
        Err(StoreError::Locked { .. })
    ));
    assert_eq!(tree_files(&dir).unwrap(), before);
    // A dry run reads and needs no lock.
    collect(&store, &dry()).unwrap();
    drop(guard);

    // A collection in progress: a writer waits for it rather than interleaving.
    let lock = store.collection_lock().unwrap();
    let (sent, received) = mpsc::channel();
    let writer_store = store.clone();
    let writer = std::thread::spawn(move || {
        let digest = writer_store
            .publish_object(b"published during a collection")
            .unwrap();
        sent.send(digest).unwrap();
    });
    assert!(
        received.recv_timeout(Duration::from_millis(300)).is_err(),
        "a writer published while the collection lock was held"
    );
    drop(lock);
    let digest = received.recv_timeout(Duration::from_secs(10)).unwrap();
    writer.join().unwrap();
    assert_eq!(store.payload_state(&digest), PayloadState::Present);
}

#[test]
fn a_registration_racing_a_collection_loses_no_leased_or_retained_payload() {
    let (dir, store) = committed_copy("interleave");
    let plan = collect(&store, &dry()).unwrap();
    let run = plan.unreached_runs[0].clone();
    let attempt = attempt_of(&store, &run);
    let attempt_path = dir.join(manifest_path(ATTEMPTS_DIR, &attempt));
    let attempt_bytes = fs::read(&attempt_path).unwrap();
    // The run is published and its attempt not yet registered: in flight.
    fs::remove_file(&attempt_path).unwrap();
    let registrar_store = store.clone();
    let registrar = std::thread::spawn(move || {
        for _ in 0..50 {
            let _ = registrar_store.write_manifest_bytes(ATTEMPTS_DIR, &attempt, &attempt_bytes);
        }
    });
    // Fifty collections race the fifty registrations; each is applied or refused for the lock,
    // never anything else. How many land is the scheduler's — under a loaded machine, none —
    // so the one that must succeed is the one after the registrar is done and the lock is free.
    for _ in 0..50 {
        match collect(&store, &apply()) {
            Ok(_) | Err(StoreError::Locked { .. }) => {}
            Err(other) => panic!("{other}"),
        }
    }
    registrar.join().unwrap();
    collect(&store, &apply()).unwrap();
    // Whatever the interleaving: the attempt is registered, and every payload a manifest names
    // is present, derivable or recorded as collected from an unreached run, never missing.
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:#?}");
    assert_eq!(verification.counts.get("payloads_missing"), None);
    let final_plan = collect(&store, &dry()).unwrap();
    for payload in &verification.payloads {
        if let PayloadState::Collected { runs, .. } = &payload.state {
            assert!(runs.iter().all(|r| final_plan.unreached_runs.contains(r)));
        }
    }
}

#[test]
fn publishing_collected_bytes_again_makes_them_present() {
    let (_dir, store) = committed_copy("republish");
    let plan = collect(&store, &dry()).unwrap();
    let output = plan.run_outputs[0].digest.clone();
    let bytes = store.read_object(&output).unwrap();
    collect(&store, &apply()).unwrap();
    assert!(matches!(
        store.payload_state(&output),
        PayloadState::Collected { .. }
    ));
    assert_eq!(store.publish_object(&bytes).unwrap(), output);
    assert_eq!(store.payload_state(&output), PayloadState::Present);
    assert!(!store.collected_marker_exists(&output));
}

#[test]
fn an_archive_carries_the_collection_record_and_its_import_keeps_it() {
    let (dir, store) = committed_copy("archive");
    let report = collect(&store, &apply()).unwrap();
    let archive = dir.parent().unwrap().join("archive");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    for output in &report.run_outputs {
        let payload = manifest.payload(&output.digest.hex).unwrap();
        assert_eq!(
            payload.disposition,
            PayloadDisposition::Collected {
                recorded_at: RECORDED_AT.into(),
                runs: output.runs.clone(),
            }
        );
        assert!(!archive
            .join(OBJECTS_DIR)
            .join(output.digest.object_path())
            .exists());
    }
    let unreached = &report.unreached_runs[0];
    assert!(manifest.operations_unavailable.iter().any(|o| o
        .starts_with(&format!("materialize run {unreached}:"))
        && o.contains("collected")));
    let (imported, verification) =
        import_archive(&archive, &dir.parent().unwrap().join("imported")).unwrap();
    assert!(verification.valid, "{verification:#?}");
    for output in &report.run_outputs {
        assert!(matches!(
            imported.payload_state(&output.digest),
            PayloadState::Collected { .. }
        ));
    }
}

#[test]
fn a_comparison_computed_before_its_candidates_outputs_were_collected_is_refused() {
    let (_dir, store) = committed_copy("comparison");
    let plan = collect(&store, &dry()).unwrap();
    let golden = store.resolve("golden").unwrap();
    // The unnamed attempt is a fit: compare it with the golden one, then collect before the
    // comparison is recorded.
    assert!(plan
        .unreached_runs
        .contains(&store.attempt(UNNAMED_ATTEMPT).unwrap().run_id.unwrap()));
    let candidate = UNNAMED_ATTEMPT.to_string();
    let comparison = compare(
        &store,
        &golden,
        std::slice::from_ref(&candidate),
        None,
        &recorder(),
    )
    .unwrap();
    collect(&store, &apply()).unwrap();
    let error = store
        .record_comparison(&comparison)
        .unwrap_err()
        .to_string();
    assert!(error.contains("was collected"), "{error}");
    assert!(error.contains(&candidate), "{error}");
}
