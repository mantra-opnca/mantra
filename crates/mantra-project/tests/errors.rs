//! Every refusal names what it refuses: the store's errors, the manifests' validation rules,
//! the derivation vocabulary and the registrar's checks, each exercised by the wrong input it
//! guards against.

// Off Unix the tests that use some of these are compiled out (issue #294).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_jobs::{JobId, JobState};
use mantra_project::fixtures::{EVENTS_INPUT, GOLDEN_BUNDLE, MODEL_INPUT};
use mantra_project::provenance::{ComposedSource, Derivation, ParameterTransfer, ProvenanceError};
use mantra_project::steps::STEP_ANALYSIS_SCHEMA;
use mantra_project::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-errors-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: Some("tester".into()),
        },
        recorded_at: "2026-10-18T10:00:00Z".into(),
    }
}

fn project(id: &str) -> Project {
    Project {
        schema_version: PROJECT_SCHEMA.into(),
        project_id: id.into(),
        name: "errors".into(),
        created_at: "2026-10-18T10:00:00Z".into(),
        layout_version: layout::LAYOUT_VERSION,
        store: StoreDeclaration::Local,
    }
}

fn model_bytes() -> Vec<u8> {
    fs::read(root().join(MODEL_INPUT)).unwrap()
}

fn events_bytes() -> Vec<u8> {
    fs::read(root().join(EVENTS_INPUT)).unwrap()
}

fn policy() -> Vec<u8> {
    serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default()).unwrap()
}

fn populated(dir: &Path) -> (Store, ModelRevision, DataArtifact, DataView, Analysis) {
    let store = Store::init(dir, project("proj-20261018-100000-0001")).unwrap();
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
            requests: BTreeMap::from([(
                "held_request".to_string(),
                b"{\"schema_version\":\"x\"}".to_vec(),
            )]),
            runtime_policy: policy(),
            arguments: vec![
                "--max-iterations=3".into(),
                "--lanes".into(),
                "2".into(),
                "--child".into(),
                "a".into(),
                "--child".into(),
                "b".into(),
                "--capture-failures".into(),
                "--threads".into(),
                "2".into(),
                "--rtol".into(),
                "1e-7".into(),
            ],
            engine_version: "0.1.0".into(),
            events_schema_version: "mantra.events/v1alpha5".into(),
        },
    )
    .unwrap();
    (store, revision, data, view, analysis)
}

#[test]
fn every_store_error_says_what_it_refuses() {
    let messages = [
        StoreError::NotAProject { root: "/p".into() }.to_string(),
        StoreError::AlreadyAProject { root: "/p".into() }.to_string(),
        StoreError::Layout {
            found: 7,
            supported: 1,
        }
        .to_string(),
        StoreError::Io {
            path: "/p/x".into(),
            error: std::io::Error::other("boom"),
        }
        .to_string(),
        StoreError::Parse {
            path: "/p/x".into(),
            error: "bad".into(),
        }
        .to_string(),
        StoreError::Conflict {
            path: "/p/m".into(),
        }
        .to_string(),
        StoreError::RefsMoved {
            expected: 1,
            found: 2,
        }
        .to_string(),
        StoreError::Locked {
            path: "/p/lock".into(),
        }
        .to_string(),
        StoreError::Invalid("why".into()).to_string(),
        StoreError::NotFound {
            kind: "revision",
            id: "rev:0".into(),
        }
        .to_string(),
    ];
    for (message, word) in messages.iter().zip([
        "not a project",
        "already holds",
        "layout version 7",
        "boom",
        "bad",
        "never overwritten",
        "generation 1 to 2",
        "another writer",
        "why",
        "no revision rev:0",
    ]) {
        assert!(message.contains(word), "{message}");
    }
    let dir = scratch("open");
    assert!(matches!(
        Store::open(&dir).unwrap_err(),
        StoreError::NotAProject { .. }
    ));
    let store = Store::init(&dir, project("proj-20261018-100000-0002")).unwrap();
    assert!(matches!(
        Store::init(&dir, project("proj-20261018-100000-0002")).unwrap_err(),
        StoreError::AlreadyAProject { .. }
    ));
    // A wrong project document is refused at init and at open.
    let other = scratch("open-bad");
    let mut bad = project("proj-20261018-100000-0003");
    bad.schema_version = "mantra.project/v9".into();
    assert!(Store::init(&other, bad).is_err());
    let mut nonsense = project("not-an-id");
    nonsense.project_id = "nonsense".into();
    assert!(Store::init(&other, nonsense).is_err());
    let mut future = project("proj-20261018-100000-0004");
    future.layout_version = 99;
    fs::write(
        other.join("project.json"),
        serde_json::to_vec_pretty(&future).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        Store::open(&other).unwrap_err(),
        StoreError::Layout { found: 99, .. }
    ));
    let mut wrong = project("proj-20261018-100000-0005");
    wrong.schema_version = "mantra.project/v9".into();
    fs::write(
        other.join("project.json"),
        serde_json::to_vec_pretty(&wrong).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        Store::open(&other).unwrap_err(),
        StoreError::Parse { .. }
    ));
    // Reading what is not there, by kind.
    assert!(matches!(
        store.revision("rev:0").unwrap_err(),
        StoreError::NotFound {
            kind: "revision",
            ..
        }
    ));
    assert!(matches!(
        store
            .manifest_by_id("fit-20261018-100000-0000")
            .unwrap_err(),
        StoreError::NotFound {
            kind: "attempt",
            ..
        }
    ));
    assert!(matches!(
        store.manifest_by_id("run-x").unwrap_err(),
        StoreError::NotFound { kind: "run", .. }
    ));
    assert_eq!(store.resolve("run-x").unwrap(), "run-x");
    assert!(matches!(
        store.resolve("no-such-name").unwrap_err(),
        StoreError::NotFound { kind: "ref", .. }
    ));
    assert!(store.list_ids("manifests/nowhere").unwrap().is_empty());
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other);
}

#[test]
fn registration_refuses_what_the_store_does_not_hold_and_unknown_payloads() {
    let dir = scratch("register");
    let (store, revision, data, view, analysis) = populated(&dir);
    let r = recorder();
    // Not a model package.
    let error = register_model(
        &store,
        b"{}",
        Derivation::Created,
        Capture::Recorded,
        None,
        &r,
    )
    .unwrap_err();
    assert!(error.to_string().contains("model package"), "{error}");
    // A transform of a revision the store does not hold.
    let error = register_model(
        &store,
        &model_bytes(),
        Derivation::TransformedFrom {
            source: format!("rev:{}", "0".repeat(64)),
            operations: Vec::new(),
            diff: None,
        },
        Capture::Recorded,
        None,
        &r,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            StoreError::NotFound {
                kind: "revision",
                ..
            }
        ),
        "{error}"
    );
    // Events that do not parse, and a derivation naming absent artifacts.
    assert!(register_data(&store, b"nope", DataKind::CanonicalEvents, None, &r).is_err());
    let error = register_data(
        &store,
        &events_bytes(),
        DataKind::CanonicalEvents,
        Some(DataDerivation {
            source: format!("data:{}", "1".repeat(64)),
            binding: data.data_id.clone(),
            report: data.data_id.clone(),
        }),
        &r,
    )
    .unwrap_err();
    assert!(error.to_string().contains("derived_from.source"), "{error}");
    // A view selects from events, not from a CSV.
    let csv = register_data(&store, b"ID,TIME\n", DataKind::SourceCsv, None, &r).unwrap();
    let error = register_whole_view(&store, &csv).unwrap_err();
    assert!(
        error.to_string().contains("not canonical events"),
        "{error}"
    );
    // Manifests that name what is not there.
    let mut orphan_view = view.clone();
    orphan_view.source = format!("data:{}", "2".repeat(64));
    orphan_view = orphan_view.with_id().unwrap();
    assert!(matches!(
        store.record_view(&orphan_view).unwrap_err(),
        StoreError::NotFound { kind: "data", .. }
    ));
    let mut orphan_analysis = analysis.clone();
    orphan_analysis.model = format!("rev:{}", "3".repeat(64));
    orphan_analysis = orphan_analysis.with_id().unwrap();
    assert!(matches!(
        store.record_analysis(&orphan_analysis).unwrap_err(),
        StoreError::NotFound {
            kind: "revision",
            ..
        }
    ));
    let mut orphan_data_analysis = analysis.clone();
    orphan_data_analysis.data = format!("view:{}", "4".repeat(64));
    orphan_data_analysis = orphan_data_analysis.with_id().unwrap();
    assert!(matches!(
        store.record_analysis(&orphan_data_analysis).unwrap_err(),
        StoreError::NotFound { kind: "view", .. }
    ));
    let attempt = |analysis_id: &str, run_id: Option<&str>| Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: "fit-20261018-100100-0a0a".into(),
        analysis_id: analysis_id.into(),
        fingerprint: analysis.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state: JobState::Failed,
            started_at: None,
            ended_at: Some("2026-10-18T10:02:00Z".into()),
            exit: None,
        },
        environment: mantra_interop::bundle::BundleEnvironment::capture(vec![]),
        runtime: RuntimeRecord::default(),
        scientific_status: run_id.map(|_| mantra_interop::bundle::RunBundleStatus::Failed),
        warnings_count: 0,
        failures_count: 0,
        run_id: run_id.map(String::from),
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    assert!(matches!(
        store
            .record_attempt(&attempt(&format!("an:{}", "5".repeat(64)), None))
            .unwrap_err(),
        StoreError::NotFound {
            kind: "analysis",
            ..
        }
    ));
    assert!(matches!(
        store
            .record_attempt(&attempt(&analysis.analysis_id, Some("run-nowhere")))
            .unwrap_err(),
        StoreError::NotFound { kind: "run", .. }
    ));
    // The arguments map read the flags as given: `=`, repeats, bare flags, numbers.
    assert_eq!(analysis.arguments["max_iterations"], 3);
    assert_eq!(analysis.arguments["child"], serde_json::json!(["a", "b"]));
    assert!(!analysis.arguments.contains_key("lanes"), "runtime-only");
    assert_eq!(analysis.arguments["capture_failures"], true);
    assert_eq!(analysis.arguments["rtol"], 1e-7);
    assert!(!analysis.arguments.contains_key("threads"), "runtime-only");
    assert_eq!(analysis.requests["held_request"].schema_version, "x");
    // A payload that is not present cannot be read, and a withheld one says why.
    let gone = Digest::of_bytes(b"never published");
    let error = store.read_object(&gone).unwrap_err();
    assert!(error.to_string().contains("missing"), "{error}");
    store
        .withhold(
            &revision.model.digest,
            "not exported",
            "2026-10-18T10:03:00Z",
        )
        .unwrap();
    let error = store.read_object(&revision.model.digest).unwrap_err();
    assert!(error.to_string().contains("withheld"), "{error}");
    // A ref name with a colon would be mistaken for an id.
    let error = store
        .set_ref(
            "a:b",
            RefTarget {
                kind: RefKind::View,
                id: view.view_id.clone(),
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("colon"), "{error}");
    // Verification names a manifest that does not parse and a ref that dangles.
    fs::write(
        dir.join(layout::manifest_path(
            layout::VIEWS_DIR,
            &orphan_view.view_id,
        )),
        b"not json",
    )
    .unwrap();
    let mut refs = store.refs().unwrap();
    refs.refs.insert(
        "dangling".into(),
        RefTarget {
            kind: RefKind::Run,
            id: "run-nowhere".into(),
        },
    );
    mantra_jobs::write_json_atomically(&dir.join(layout::REFS_FILE), &refs).unwrap();
    let verification = store.verify().unwrap();
    assert!(!verification.valid);
    assert_eq!(verification.dangling_refs, vec!["dangling".to_string()]);
    assert!(verification
        .manifests
        .iter()
        .any(|m| m.kind == "view" && !m.errors.is_empty()));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ingestion_materialization_and_the_registrar_refuse_by_name() {
    let dir = scratch("ingest");
    let (store, _, _, _, analysis) = populated(&dir);
    let r = recorder();
    let attempt = JobId::parse("import-20261018-100000-0001").unwrap();
    // Not a bundle at all, and a bundle whose manifest is not one.
    let error = ingest_bundle(&store, &dir.join("nowhere"), &attempt, &r).unwrap_err();
    assert!(error.to_string().contains("does not verify"), "{error}");
    let ingested = ingest_bundle(&store, &root().join(GOLDEN_BUNDLE), &attempt, &r).unwrap();
    let target = dir.join("out");
    materialize_run(&store, &ingested.run.run_id, &target).unwrap();
    let error = materialize_run(&store, &ingested.run.run_id, &target).unwrap_err();
    assert!(error.to_string().contains("exists"), "{error}");
    assert!(materialize_run(&store, "run-nowhere", &dir.join("x")).is_err());

    // The registrar: no request, no project binding, a job still running, a policy mismatch.
    let job = dir.join("jobs/fit-20261018-100500-0001");
    fs::create_dir_all(&job).unwrap();
    let env = mantra_interop::bundle::BundleEnvironment::capture(vec!["mantra".into()]);
    let error =
        record_attempt_from_job(&store, &job, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("no request.json"), "{error}");
    fs::write(job.join("request.json"), b"{broken").unwrap();
    let error =
        record_attempt_from_job(&store, &job, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("does not parse"), "{error}");
    let mut request = mantra_jobs::JobRequest {
        schema_version: mantra_jobs::JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse("fit-20261018-100500-0001").unwrap(),
        created_at: "2026-10-18T10:05:00Z".into(),
        argv: vec![
            "mantra".into(),
            "fit".into(),
            "--threads".into(),
            "3".into(),
        ],
        cwd: "/".into(),
        result: mantra_jobs::JobResult::RunRecord {
            project: dir.display().to_string(),
            run_id: "run-fit-20261018-100500-0001".into(),
        },
        submitted_by: mantra_jobs::Submitter {
            frontend: "test".into(),
            pid: 1,
            hostname: "h".into(),
        },
        project: None,
        external: None,
    };
    mantra_jobs::write_json_atomically(&job.join("request.json"), &request).unwrap();
    let error =
        record_attempt_from_job(&store, &job, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("without a project"), "{error}");
    request.project = Some(mantra_jobs::ProjectBinding {
        root: dir.display().to_string(),
        analysis_id: analysis.analysis_id.clone(),
        activity: None,
    });
    mantra_jobs::write_json_atomically(&job.join("request.json"), &request).unwrap();
    let error =
        record_attempt_from_job(&store, &job, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("is submitted"), "{error}");
    // A supervisor record from a dead process on this host: unknown, recorded as such.
    let supervisor = mantra_jobs::JobSupervisorRecord {
        schema_version: mantra_jobs::JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: 1,
        child_pid: 1,
        child_pgid: None,
        started_at: "2026-10-18T10:05:01Z".into(),
        hostname: "another-host".into(),
        mantra_version: "0.1.0".into(),
    };
    mantra_jobs::write_json_atomically(&job.join("supervisor.json"), &supervisor).unwrap();
    let unknown = record_attempt_from_job(&store, &job, JobsRootKind::User, env.clone()).unwrap();
    assert_eq!(unknown.execution.state, JobState::Unknown);
    assert_eq!(unknown.runtime.num_threads, Some(3));
    assert_eq!(unknown.job.as_ref().unwrap().jobs_root, JobsRootKind::User);
    // Then the command ends and wrote a record whose policy is not the declared one.
    let mut record = ingested.run.clone();
    record.runtime_policy.digest = store.publish_object(b"{\"eta_tolerance\": 1}").unwrap();
    record.bundle_id = "fit-20261018-100500-0001".into();
    record.run_id = "run-fit-20261018-100500-0001".into();
    record.attempt_id = "fit-20261018-100500-0001".into();
    store.record_run(&record).unwrap();
    let exit = mantra_jobs::JobExit {
        schema_version: mantra_jobs::JOB_EXIT_SCHEMA.into(),
        ended_at: "2026-10-18T10:06:00Z".into(),
        outcome: mantra_jobs::ExitOutcome::Exited { code: 0 },
        cancelled: false,
        result_present: true,
        last_progress: None,
    };
    mantra_jobs::write_json_atomically(&job.join("exit.json"), &exit).unwrap();
    let error =
        record_attempt_from_job(&store, &job, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("declared"), "{error}");

    // Issue #176: a record another engine wrote is not a run of the analysis, and a job that is a
    // member of an activity carries the link onto its attempt.
    let activity = mantra_jobs::ProjectActivity {
        kind: "tuning".into(),
        record: format!("tinv:{}", "a".repeat(64)),
        member: "cand-1".into(),
        role: "full".into(),
        fold: None,
        rerun_of: None,
    };
    let finished_job = |id: &str, engine: &str| {
        let job = dir.join("jobs").join(id);
        fs::create_dir_all(&job).unwrap();
        let mut request = request.clone();
        request.job_id = JobId::parse(id).unwrap();
        request.result = mantra_jobs::JobResult::RunRecord {
            project: dir.display().to_string(),
            run_id: format!("run-{id}"),
        };
        request.project.as_mut().unwrap().activity = Some(activity.clone());
        mantra_jobs::write_json_atomically(&job.join("request.json"), &request).unwrap();
        mantra_jobs::write_json_atomically(&job.join("supervisor.json"), &supervisor).unwrap();
        mantra_jobs::write_json_atomically(&job.join("exit.json"), &exit).unwrap();
        let mut record = ingested.run.clone();
        record.runtime_policy.digest = analysis.runtime_policy.clone();
        record.engine_version = engine.into();
        record.bundle_id = id.into();
        record.run_id = format!("run-{id}");
        record.attempt_id = id.into();
        store.record_run(&record).unwrap();
        job
    };
    let other = finished_job("fit-20261018-100700-0002", "0.0.0-another-engine");
    let error =
        record_attempt_from_job(&store, &other, JobsRootKind::Project, env.clone()).unwrap_err();
    assert!(error.to_string().contains("engine_mismatch"), "{error}");
    assert!(
        error.to_string().contains("0.0.0-another-engine"),
        "{error}"
    );
    let same = finished_job("fit-20261018-100800-0003", &analysis.engine_version);
    let recorded = record_attempt_from_job(&store, &same, JobsRootKind::Project, env).unwrap();
    assert_eq!(recorded.activity.as_ref(), Some(&activity));
    assert_eq!(
        store.attempt(&recorded.attempt_id).unwrap().activity,
        Some(activity)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_creation_and_resolution_refuse_bad_names_requests_and_locators() {
    let dir = scratch("steps");
    let (store, revision, _, view, _) = populated(&dir);
    let analysis = |args: Vec<&str>, requests: BTreeMap<String, String>| StepAnalysis {
        schema_version: STEP_ANALYSIS_SCHEMA.into(),
        command: "fit".into(),
        arguments: args.into_iter().map(String::from).collect(),
        requests,
    };
    // The analysis request's own rules.
    for (args, word) in [
        (vec!["--bundle", "x"], "--bundle"),
        (vec!["--output=x"], "--output"),
        (vec!["--progress", "on"], "presentation"),
        (vec!["-q"], "presentation"),
    ] {
        let error = analysis(args, BTreeMap::new()).validate().unwrap_err();
        assert!(error.contains(word), "{error}");
    }
    let mut wrong = analysis(vec![], BTreeMap::new());
    wrong.schema_version = "nope".into();
    assert!(wrong.validate().is_err());
    let mut unnamed = analysis(vec![], BTreeMap::new());
    unnamed.command = String::new();
    assert!(unnamed.validate().is_err());
    let nested = analysis(
        vec![],
        BTreeMap::from([("held_request".to_string(), "../held.json".to_string())]),
    );
    assert!(nested.validate().unwrap_err().contains("beside"));

    let new_step = |name: &str, analysis: StepAnalysis, bytes: BTreeMap<String, Vec<u8>>| NewStep {
        name: name.into(),
        revision: &revision,
        view: &view,
        analysis,
        request_bytes: bytes,
        runtime_policy: policy(),
        external: Some(ExternalStep {
            manager: "study-tracker".into(),
            project_id: Some("ST-1".into()),
            step_id: None,
            job_id: None,
        }),
        parent: None,
        resolver: None,
    };
    let error = create_step(
        &store,
        &new_step("a/b", analysis(vec![], BTreeMap::new()), BTreeMap::new()),
    )
    .unwrap_err();
    assert!(error.to_string().contains("one path component"), "{error}");
    let with_request = analysis(
        vec![],
        BTreeMap::from([("held_request".to_string(), "held.json".to_string())]),
    );
    let error = create_step(
        &store,
        &new_step("s1", with_request.clone(), BTreeMap::new()),
    )
    .unwrap_err();
    assert!(error.to_string().contains("no bytes"), "{error}");
    let _ = fs::remove_dir_all(dir.join("steps/s1"));
    let created = create_step(
        &store,
        &new_step(
            "s1",
            with_request,
            BTreeMap::from([("held_request".to_string(), b"{}".to_vec())]),
        ),
    )
    .unwrap();
    assert!(created.join("source/held.json").is_file());
    let error = create_step(
        &store,
        &new_step("s1", analysis(vec![], BTreeMap::new()), BTreeMap::new()),
    )
    .unwrap_err();
    assert!(error.to_string().contains("exists"), "{error}");

    // Locators: an environment variable that is set, one that is not, a configured name.
    let source = created.join("source");
    let descriptor: StepDescriptor =
        mantra_project::register::read_json_file(&source.join("step.json")).unwrap();
    let rewrite = |resolver: Resolver| {
        let mut d = descriptor.clone();
        d.resolver = resolver;
        mantra_jobs::write_json_atomically(&source.join("step.json"), &d).unwrap();
    };
    rewrite(Resolver::Env {
        var: "MANTRA_TEST_PROJECT".into(),
    });
    let root_text = dir.display().to_string();
    let env_set = |name: &str| (name == "MANTRA_TEST_PROJECT").then(|| root_text.clone());
    assert!(resolve_step(&source, None, &env_set).is_ok());
    let unset = |_: &str| None;
    let error = resolve_step(&source, None, &unset).unwrap_err();
    assert!(
        error.to_string().contains("MANTRA_TEST_PROJECT (unset)"),
        "{error}"
    );
    assert!(matches!(error, StepResolveError::Missing(_)));
    rewrite(Resolver::Configured {
        name: "cluster".into(),
    });
    let error = resolve_step(&source, None, &unset).unwrap_err();
    assert!(error.to_string().contains("configured resolver"), "{error}");
    // A descriptor that does not parse is a store error.
    fs::write(source.join("step.json"), b"{").unwrap();
    let error = resolve_step(&source, None, &unset).unwrap_err();
    assert!(matches!(error, StepResolveError::Store(_)), "{error}");
    assert!(!error.to_string().is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_manifest_rules_and_the_derivation_vocabulary_are_held_by_name() {
    let dir = scratch("manifests");
    let (_, revision, data, view, analysis) = populated(&dir);
    let _ = fs::remove_dir_all(&dir);
    // Revision: schema, id form, content mismatch, empty composition, self-reference.
    let mut r = revision.clone();
    r.schema_version = "x".into();
    assert!(r.validate().unwrap_err().contains("revision schema"));
    let mut r = revision.clone();
    r.revision_id = "rev:short".into();
    assert!(r.validate().is_err());
    let mut r = revision.clone();
    r.note = Some("changed after the id was taken".into());
    assert!(r.validate().unwrap_err().contains("not its content's id"));
    let mut r = revision.clone();
    r.derivation = Derivation::ComposedFrom {
        sources: vec![],
        composition: None,
    };
    r = r.with_id().unwrap();
    assert!(r.validate().unwrap_err().contains("at least one source"));
    // Data: schema, content, events summary rules.
    let mut d = data.clone();
    d.schema_version = "x".into();
    assert!(d.validate().unwrap_err().contains("data artifact schema"));
    let mut d = data.clone();
    d.recorded_at = "later".into();
    assert!(d.validate().unwrap_err().contains("not its content's id"));
    let mut d = data.clone();
    d.events = None;
    d = d.with_id().unwrap();
    assert!(d
        .validate()
        .unwrap_err()
        .contains("carries its events summary"));
    let mut d = data.clone();
    d.kind = DataKind::SourceCsv;
    d = d.with_id().unwrap();
    assert!(d.validate().unwrap_err().contains("only a canonical"));
    // View and analysis.
    let mut v = view.clone();
    v.schema_version = "x".into();
    assert!(v.validate().unwrap_err().contains("data view schema"));
    let mut v = view.clone();
    v.effective.record_count += 1;
    assert!(v.validate().unwrap_err().contains("not its content's id"));
    let mut a = analysis.clone();
    a.schema_version = "x".into();
    assert!(a.validate().unwrap_err().contains("analysis schema"));
    let mut a = analysis.clone();
    a.engine_version = "9".into();
    assert!(a.validate().unwrap_err().contains("not its content's id"));
    let mut a = analysis.clone();
    a.fingerprint = "sha:0".into();
    a = a.with_id().unwrap();
    assert!(a.validate().unwrap_err().contains("not afp1"));
    // Attempt and run record.
    let mut attempt = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: "fit-20261018-100100-0a0a".into(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state: JobState::Completed,
            started_at: None,
            ended_at: None,
            exit: None,
        },
        environment: mantra_interop::bundle::BundleEnvironment::capture(vec![]),
        runtime: RuntimeRecord::default(),
        scientific_status: None,
        warnings_count: 0,
        failures_count: 0,
        run_id: Some("run-x".into()),
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    assert!(attempt
        .validate()
        .unwrap_err()
        .contains("without an end time"));
    attempt.execution.ended_at = Some("2026-10-18T10:00:00Z".into());
    assert!(attempt
        .validate()
        .unwrap_err()
        .contains("carries the result's status"));
    attempt.schema_version = "x".into();
    assert!(attempt.validate().unwrap_err().contains("attempt schema"));
    let manifest: mantra_interop::bundle::RunBundleManifest = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("manifest.json")).unwrap(),
    )
    .unwrap();
    let mut run = RunRecord::from_bundle_manifest(&manifest, "import-20261018-100000-0001");
    run.run_id = "run-other".into();
    assert!(run.validate().unwrap_err().contains("not run-<bundle id>"));
    run.schema_version = "x".into();
    assert!(run.validate().unwrap_err().contains("run record schema"));
    // Digest and ids.
    assert!(Digest::sha256("0".repeat(64), 1).validate().is_ok());
    let mut md5 = Digest::of_bytes(b"x");
    md5.algorithm = "md5".into();
    assert!(md5.validate().unwrap_err().contains("not sha256"));
    assert!(IdKind::Analysis.validate("an:zz").is_err());
    // The derivation vocabulary: kinds, sources, the error words.
    let transfer = Derivation::InitializedFrom {
        attempt: "fit-20261018-100100-0a0a".into(),
        base: "rev:b".into(),
        transfer: ParameterTransfer {
            derived: BTreeMap::new(),
            parameters: BTreeMap::from([("CL".to_string(), 2.0)]),
            mappings: BTreeMap::new(),
            chart: "declared".into(),
            unmatched: "keep_declared".into(),
            kept_declared: vec![],
            not_transferred: vec![],
            source_status: None,
        },
    };
    let inspired = Derivation::InspiredBy {
        assertion: "Smith 2020".into(),
    };
    let imported = Derivation::ImportedFrom {
        source_digest: "0".repeat(64),
        adapter: "x".into(),
        certificate_digest: Some("1".repeat(64)),
        retained: vec![],
    };
    let composed = Derivation::ComposedFrom {
        sources: vec![ComposedSource {
            source: "rev:a".into(),
            components: vec![],
            mappings: BTreeMap::new(),
        }],
        composition: None,
    };
    // A transfer's base is the revision whose structure it keeps: a dependency edge. Its
    // attempt is not a revision and is not one.
    assert_eq!(transfer.sources(), vec!["rev:b"]);
    assert!(inspired.sources().is_empty() && imported.sources().is_empty());
    assert_eq!(composed.sources(), vec!["rev:a"]);
    assert_eq!(
        [
            Derivation::Created.kind(),
            transfer.kind(),
            inspired.kind(),
            imported.kind(),
            composed.kind()
        ],
        [
            "created",
            "initialized_from",
            "inspired_by",
            "imported_from",
            "composed_from"
        ]
    );
    let cycle = ProvenanceError::Cycle {
        revisions: vec!["a".into(), "b".into()],
    };
    assert!(cycle.to_string().contains("cycle through a, b"));
    assert!(ProvenanceError::SelfReference {
        revision: "a".into()
    }
    .to_string()
    .contains("derived from itself"));
    assert!(ProvenanceError::EmptyComposition {
        revision: "a".into()
    }
    .to_string()
    .contains("no source"));
    assert_eq!(
        mantra_project::PayloadState::Altered {
            actual_hex: "0".into(),
            actual_size: 1
        }
        .word(),
        "altered"
    );
    assert_eq!(
        mantra_project::PayloadState::Inaccessible { error: "e".into() }.word(),
        "inaccessible"
    );
}

// ---- registration branches the rows above do not reach ------------------------------------

#[test]
fn a_derivation_naming_an_absent_attempt_or_an_unpublished_payload_is_refused() {
    let dir = scratch("derivation-refusals");
    let (store, revision, _, _, _) = populated(&dir);
    let bytes = model_bytes();
    // A warm start from an attempt the project does not hold, whose base it does.
    let error = register_model(
        &store,
        &bytes,
        Derivation::InitializedFrom {
            attempt: "fit-20261018-100000-0009".into(),
            base: revision.revision_id.clone(),
            transfer: ParameterTransfer {
                derived: BTreeMap::new(),
                parameters: BTreeMap::new(),
                mappings: BTreeMap::new(),
                chart: "declared".into(),
                unmatched: "keep_declared".into(),
                kept_declared: Vec::new(),
                not_transferred: Vec::new(),
                source_status: None,
            },
        },
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(
        matches!(&error, StoreError::NotFound { kind: "attempt", id } if id == "fit-20261018-100000-0009"),
        "{error}"
    );
    // An import retaining a source artifact that was never published.
    let certificate = Digest::of_bytes(b"a certificate nobody published");
    let error = register_model(
        &store,
        &bytes,
        Derivation::ImportedFrom {
            source_digest: certificate.hex.clone(),
            adapter: "adapter".into(),
            certificate_digest: Some(certificate.hex.clone()),
            retained: vec![certificate.clone()],
        },
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(&format!(
            "the derivation names payload {certificate}, which is missing"
        )),
        "{error}"
    );
    assert_eq!(store.list_ids(layout::REVISIONS_DIR).unwrap().len(), 1);
    // Published first, the same registration is recorded with the object it names.
    store
        .publish_object(b"a certificate nobody published")
        .unwrap();
    let imported = register_model(
        &store,
        &bytes,
        Derivation::ImportedFrom {
            source_digest: certificate.hex.clone(),
            adapter: "adapter".into(),
            certificate_digest: Some(certificate.hex.clone()),
            retained: vec![certificate.clone()],
        },
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    assert_eq!(imported.derivation.objects(), vec![&certificate]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_canonical_events_file_that_cannot_be_read_is_an_io_error_naming_it() {
    let dir = scratch("events-file-missing");
    let store = Store::init(&dir, project("proj-20261018-100000-0006")).unwrap();
    let missing = dir.join("not-there.events.json");
    let error = register_data_file(
        &store,
        &missing,
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == missing),
        "{error}"
    );
    assert!(!error.to_string().contains("event document"), "{error}");
    assert!(store.list_ids(layout::DATA_DIR).unwrap().is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_flag_repeated_more_than_twice_is_one_array_in_order() {
    let arguments = arguments_of_flags(&[
        "--held".into(),
        "a.json".into(),
        "--held".into(),
        "b.json".into(),
        "--held".into(),
        "c.json".into(),
        "--threads=4".into(),
        "--quiet".into(),
    ]);
    assert_eq!(
        arguments["held"],
        serde_json::json!(["a.json", "b.json", "c.json"])
    );
    assert_eq!(arguments["threads"], serde_json::json!(4));
    assert_eq!(arguments["quiet"], serde_json::json!(true));
}

/// The golden bundle copied with one of its JSON files edited and the manifest's entry for it
/// recomputed, so the standalone verifier still accepts it. `edit_manifest` runs last.
type JsonEdit<'a> = &'a dyn Fn(&mut serde_json::Value);

fn rewritten_golden(
    dst: &Path,
    edit_file: Option<(&str, JsonEdit<'_>)>,
    edit_manifest: impl FnOnce(&mut serde_json::Value),
) {
    fn copy_dir(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for entry in fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), target).unwrap();
            }
        }
    }
    copy_dir(&root().join(GOLDEN_BUNDLE), dst);
    let manifest_path = dst.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    if let Some((relative, edit)) = edit_file {
        let path = dst.join(relative);
        let mut value: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        edit(&mut value);
        let bytes = serde_json::to_vec_pretty(&value).unwrap();
        fs::write(&path, &bytes).unwrap();
        let entry = ["model", "events", "runtime_policy"]
            .into_iter()
            .find(|key| manifest[key]["path"] == relative)
            .unwrap();
        manifest[entry]["sha256"] =
            serde_json::json!(mantra_interop::bundle::compute_sha256(&bytes));
        manifest[entry]["size_bytes"] = serde_json::json!(bytes.len());
    }
    edit_manifest(&mut manifest);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let report = mantra_interop::bundle::verify_run_bundle(dst).unwrap();
    assert!(
        report.valid,
        "the rewritten bundle verifies: {:?}",
        report.errors
    );
}

#[cfg(unix)]
#[test]
fn a_bundle_whose_objects_cannot_be_published_is_refused_and_a_failed_bundle_is_a_failed_attempt() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("ingest-contents");
    let store = Store::init(&dir.join("project"), project("proj-20261018-100000-0007")).unwrap();
    let r = recorder();
    let bundle = root().join(GOLDEN_BUNDLE);
    let model = Digest::of_bytes(&fs::read(bundle.join("model/package.json")).unwrap());
    let events = Digest::of_bytes(&fs::read(bundle.join("events.json")).unwrap());
    let prefix_of = |digest: &Digest| store.object_path(digest).parent().unwrap().to_path_buf();
    assert_ne!(prefix_of(&model), prefix_of(&events));
    let locked = |prefix: &Path, on: bool| {
        fs::create_dir_all(prefix).unwrap();
        fs::set_permissions(
            prefix,
            fs::Permissions::from_mode(if on { 0o555 } else { 0o755 }),
        )
        .unwrap();
    };

    // The bundle verifies, but its model cannot be published: nothing is recorded.
    locked(&prefix_of(&model), true);
    let error = ingest_bundle(
        &store,
        &bundle,
        &JobId::parse("import-20261018-100000-0001").unwrap(),
        &r,
    )
    .unwrap_err();
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == store.object_path(&model)),
        "{error}"
    );
    assert!(store.list_ids(layout::REVISIONS_DIR).unwrap().is_empty());
    assert!(store.list_ids(layout::ATTEMPTS_DIR).unwrap().is_empty());
    // The same bytes published from a builder (the bundle-writing site): the same refusal, and
    // no run record names what was not published.
    let builder = mantra_interop::bundle::RunBundleBuilder::new(
        "placeholder",
        "fit",
        mantra_interop::bundle::RunBundleStatus::Success,
        mantra_interop::bundle::BundleEnvironment::capture(vec!["mantra".into()]),
        fs::read(bundle.join("model/package.json")).unwrap(),
        fs::read(bundle.join("events.json")).unwrap(),
        fs::read(bundle.join("runtime-policy.json")).unwrap(),
    );
    let error = match publish_run(
        &store,
        &builder,
        &JobId::parse("fit-20261018-100000-0005").unwrap(),
        "2026-10-18T10:00:00Z".into(),
    ) {
        Ok(published) => panic!("published {}", published.record.run_id),
        Err(error) => error,
    };
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == store.object_path(&model)),
        "{error}"
    );
    assert!(store.list_ids(layout::RUNS_DIR).unwrap().is_empty());
    locked(&prefix_of(&model), false);

    // Its events cannot be published: the revision is recorded, no data, view or attempt is.
    locked(&prefix_of(&events), true);
    let error = ingest_bundle(
        &store,
        &bundle,
        &JobId::parse("import-20261018-100000-0002").unwrap(),
        &r,
    )
    .unwrap_err();
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == store.object_path(&events)),
        "{error}"
    );
    assert_eq!(store.list_ids(layout::REVISIONS_DIR).unwrap().len(), 1);
    assert!(store.list_ids(layout::DATA_DIR).unwrap().is_empty());
    assert!(store.list_ids(layout::VIEWS_DIR).unwrap().is_empty());
    assert!(store.list_ids(layout::ATTEMPTS_DIR).unwrap().is_empty());
    locked(&prefix_of(&events), false);

    // Its runtime policy cannot be published: the analysis is not recorded, nor the attempt.
    let policy = Digest::of_bytes(&fs::read(bundle.join("runtime-policy.json")).unwrap());
    assert_ne!(prefix_of(&policy), prefix_of(&model));
    assert_ne!(prefix_of(&policy), prefix_of(&events));
    locked(&prefix_of(&policy), true);
    let error = ingest_bundle(
        &store,
        &bundle,
        &JobId::parse("import-20261018-100000-0004").unwrap(),
        &r,
    )
    .unwrap_err();
    assert!(matches!(&error, StoreError::Io { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&prefix_of(&policy).display().to_string()),
        "{error}"
    );
    assert_eq!(store.list_ids(layout::DATA_DIR).unwrap().len(), 1);
    assert!(store.list_ids(layout::ANALYSES_DIR).unwrap().is_empty());
    assert!(store.list_ids(layout::RUNS_DIR).unwrap().is_empty());
    assert!(store.list_ids(layout::ATTEMPTS_DIR).unwrap().is_empty());
    locked(&prefix_of(&policy), false);

    // A bundle whose own status is failed is ingested as a failed attempt with that status.
    let failed = dir.join("failed");
    rewritten_golden(&failed, None, |m| {
        m["bundle_id"] = serde_json::json!("run-failed");
        m["status"] = serde_json::json!("failed");
    });
    let ingested = ingest_bundle(
        &store,
        &failed,
        &JobId::parse("import-20261018-100000-0003").unwrap(),
        &r,
    )
    .unwrap();
    assert_eq!(ingested.attempt.execution.state, JobState::Failed);
    assert_eq!(
        ingested.attempt.scientific_status,
        Some(mantra_interop::bundle::RunBundleStatus::Failed)
    );
    assert_eq!(
        ingested.run.status,
        mantra_interop::bundle::RunBundleStatus::Failed
    );
    assert_eq!(
        store
            .attempt(&ingested.attempt.attempt_id)
            .unwrap()
            .execution
            .state,
        JobState::Failed
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_materialization_whose_target_cannot_be_renamed_into_place_leaves_no_staging() {
    let dir = scratch("materialize-rename");
    let (store, _, _, _, _) = populated(&dir);
    let ingested = ingest_bundle(
        &store,
        &root().join(GOLDEN_BUNDLE),
        &JobId::parse("import-20261018-100000-0004").unwrap(),
        &recorder(),
    )
    .unwrap();
    // A dangling link where the bundle must go: not a directory, so the staged bundle cannot
    // take its place; and it does not "exist", so the refusal is the rename's, not the check's.
    fs::create_dir_all(dir.join("out")).unwrap();
    let target = dir.join("out/bundle");
    std::os::unix::fs::symlink(dir.join("out/nowhere"), &target).unwrap();
    assert!(!target.exists());
    let staging = dir.join(format!("out/bundle.staging.{}", std::process::id()));
    let error = materialize_run(&store, &ingested.run.run_id, &target).unwrap_err();
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == target),
        "{error}"
    );
    assert!(!staging.exists(), "the staging directory was removed");
    assert!(fs::symlink_metadata(&target)
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(
        fs::read_dir(dir.join("out")).unwrap().count(),
        1,
        "nothing beside the link"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_analysis_resolved_in_memory_is_the_one_recorded_and_writes_nothing() {
    // Issue #176: a tuning dry run fingerprints candidates without recording them, so the
    // in-memory resolution must give the fingerprint, request digests and policy digest that
    // recording gives, and publish nothing.
    let dir = scratch("resolve");
    let (store, revision, _, view, _) = populated(&dir);
    let requests = BTreeMap::from([(
        "stage_request".to_string(),
        b"{\"schema_version\":\"mantra.fit-stage-request/v1alpha1\",\"tuned\":1}".to_vec(),
    )]);
    let arguments = vec!["--threads".to_string(), "4".to_string()];
    let resolution = resolve_analysis(&AnalysisResolution {
        command: "fit",
        model: &revision.model,
        view: &view,
        requests: &requests,
        runtime_policy: &policy(),
        arguments: &arguments,
        engine_version: "0.1.0",
        events_schema_version: "mantra.events/v1alpha5",
    })
    .unwrap();
    let request_digest = &resolution.requests["stage_request"].digest;
    assert_eq!(
        resolution.requests["stage_request"].schema_version,
        "mantra.fit-stage-request/v1alpha1"
    );
    assert_eq!(
        store.payload_state(request_digest),
        PayloadState::Missing,
        "resolving publishes nothing"
    );
    let recorded = record_analysis(
        &store,
        &AnalysisInputs {
            command: "fit".into(),
            revision: &revision,
            view: &view,
            requests: requests.clone(),
            runtime_policy: policy(),
            arguments: arguments.clone(),
            engine_version: "0.1.0".into(),
            events_schema_version: "mantra.events/v1alpha5".into(),
        },
    )
    .unwrap();
    assert_eq!(recorded.fingerprint, resolution.fingerprint);
    assert_eq!(recorded.requests, resolution.requests);
    assert_eq!(recorded.runtime_policy, resolution.runtime_policy);
    assert_eq!(recorded.arguments, resolution.resolved.arguments);
    assert!(
        !recorded.arguments.contains_key("threads"),
        "threads are runtime"
    );
    assert_eq!(store.payload_state(request_digest), PayloadState::Present);
    // Another engine is another fingerprint, never the same analysis.
    let other_engine = resolve_analysis(&AnalysisResolution {
        engine_version: "0.2.0",
        ..AnalysisResolution {
            command: "fit",
            model: &revision.model,
            view: &view,
            requests: &requests,
            runtime_policy: &policy(),
            arguments: &arguments,
            engine_version: "0.1.0",
            events_schema_version: "mantra.events/v1alpha5",
        }
    })
    .unwrap();
    assert_ne!(other_engine.fingerprint, resolution.fingerprint);
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #358: every reader that finds an exit record registers through `attempt_of_ended_job`,
/// which takes the attempt already recorded rather than refusing a second registration whose
/// bytes differ. A failed job leaves no run record, so its attempt carries the environment of
/// whoever registered first (the supervisor); a reader with another environment gets that one.
#[test]
fn a_reader_registering_after_the_supervisor_takes_the_attempt_it_recorded() {
    let dir = scratch("reader-registers");
    let (store, _, _, _, analysis) = populated(&dir);
    let id = "fit-20261018-100900-0001";
    let job = dir.join(layout::JOBS_DIR).join(id);
    fs::create_dir_all(&job).unwrap();
    let request = mantra_jobs::JobRequest {
        schema_version: mantra_jobs::JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse(id).unwrap(),
        created_at: "2026-10-18T10:09:00Z".into(),
        argv: vec!["mantra".into(), "fit".into()],
        cwd: "/".into(),
        result: mantra_jobs::JobResult::RunRecord {
            project: dir.display().to_string(),
            run_id: format!("run-{id}"),
        },
        submitted_by: mantra_jobs::Submitter {
            frontend: "test".into(),
            pid: 1,
            hostname: "h".into(),
        },
        project: Some(mantra_jobs::ProjectBinding {
            root: dir.display().to_string(),
            analysis_id: analysis.analysis_id.clone(),
            activity: None,
        }),
        external: None,
    };
    mantra_jobs::write_json_atomically(&job.join("request.json"), &request).unwrap();
    let supervisor = mantra_jobs::JobSupervisorRecord {
        schema_version: mantra_jobs::JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: 1,
        child_pid: 1,
        child_pgid: None,
        started_at: "2026-10-18T10:09:01Z".into(),
        hostname: "another-host".into(),
        mantra_version: "0.1.0".into(),
    };
    mantra_jobs::write_json_atomically(&job.join("supervisor.json"), &supervisor).unwrap();
    assert_eq!(jobs_root_kind(&store, &job), JobsRootKind::Project);
    assert_eq!(
        jobs_root_kind(&store, &dir.join("elsewhere/x")),
        JobsRootKind::User
    );

    let supervisor_env = mantra_interop::bundle::BundleEnvironment::capture(vec!["mantra".into()]);
    let mut reader_env = supervisor_env.clone();
    reader_env.frontend = Some(mantra_interop::bundle::BundleFrontend {
        name: "mantra-ui".into(),
        version: "0".into(),
        call: "record-attempt".into(),
    });

    // Its supervisor gone with no exit record: a reader records it unknown, as the registrar does.
    let unknown =
        attempt_of_ended_job(&store, &job, JobsRootKind::Project, supervisor_env.clone()).unwrap();
    assert_eq!(unknown.execution.state, JobState::Unknown);
    // Asked again while still unknown, with another environment: the record kept, not refused.
    let again =
        attempt_of_ended_job(&store, &job, JobsRootKind::Project, reader_env.clone()).unwrap();
    assert_eq!(again, unknown);

    // The exit record lands (a failure, no run record): the unknown record is reconciled once.
    let exit = mantra_jobs::JobExit {
        schema_version: mantra_jobs::JOB_EXIT_SCHEMA.into(),
        ended_at: "2026-10-18T10:10:00Z".into(),
        outcome: mantra_jobs::ExitOutcome::Exited { code: 1 },
        cancelled: false,
        result_present: false,
        last_progress: None,
    };
    mantra_jobs::write_json_atomically(&job.join("exit.json"), &exit).unwrap();
    let failed =
        attempt_of_ended_job(&store, &job, JobsRootKind::Project, supervisor_env.clone()).unwrap();
    assert_eq!(failed.execution.state, JobState::Failed);
    assert_eq!(failed.environment.frontend, None);
    assert_eq!(store.attempt(id).unwrap(), failed);

    // The registrar alone refuses a reader's second registration, whose bytes differ...
    let error = record_attempt_from_job(&store, &job, JobsRootKind::Project, reader_env.clone())
        .unwrap_err();
    assert!(matches!(error, StoreError::Conflict { .. }), "{error}");
    // ...and a reader takes the supervisor's record, with nothing written.
    let manifest = dir.join(layout::manifest_path(layout::ATTEMPTS_DIR, id));
    let before = fs::read(&manifest).unwrap();
    let taken = attempt_of_ended_job(&store, &job, JobsRootKind::Project, reader_env).unwrap();
    assert_eq!(taken, failed);
    assert_eq!(fs::read(&manifest).unwrap(), before);

    // An attempt missing behind an exit record (the supervisor's registrar not yet run) is
    // recorded by the reader.
    fs::remove_file(&manifest).unwrap();
    let recorded =
        attempt_of_ended_job(&store, &job, JobsRootKind::Project, supervisor_env).unwrap();
    assert_eq!(recorded, failed);
    assert!(manifest.is_file());
    let _ = fs::remove_dir_all(&dir);
}
