//! Every refusal names what it refuses: the store's errors, the manifests' validation rules,
//! the derivation vocabulary and the registrar's checks, each exercised by the wrong input it
//! guards against.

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
    let error = record_attempt_from_job(&store, &job, JobsRootKind::Project, env).unwrap_err();
    assert!(error.to_string().contains("declared"), "{error}");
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
