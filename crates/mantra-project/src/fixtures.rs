//! The Stage 0 contract fixtures (`validation/project/fixtures/`), built from the repository's
//! committed inputs so every id and digest in them is real. `examples/write_fixtures.rs` writes
//! them and `tests/contract.rs` holds the committed files to what this produces.

use crate::fingerprint::{analysis_fingerprint, ResolvedAnalysis};
use crate::identity::Digest;
use crate::manifests::*;
use crate::provenance::{Capture, ComposedSource, Derivation};
use crate::run_record::RunRecord;
use crate::step::*;
use crate::transform::{NewParameter, TransformOperation};
use mantra_interop::bundle::{BundleEnvironment, RunBundleManifest, RunBundleStatus};
use mantra_jobs::progress_event::{EventKind, Status};
use mantra_jobs::{
    ExitOutcome, JobExit, JobId, JobRequest, JobResult, JobState, JobStatus, JobSupervisorRecord,
    LastProgress, ProgressSummary, ProjectBinding, Submitter, JOB_EXIT_SCHEMA, JOB_REQUEST_SCHEMA,
    JOB_STATUS_SCHEMA, JOB_SUPERVISOR_SCHEMA,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

/// The committed inputs the fixtures are built from, relative to the repository root.
pub const MODEL_INPUT: &str = "fixtures/one_compartment_oral.model.json";
pub const EVENTS_INPUT: &str = "fixtures/one_compartment_oral.events.json";
pub const GOLDEN_MANIFEST: &str = "validation/run-bundle/golden_bundle/manifest.json";
/// Where the fixtures live.
pub const FIXTURES_DIR: &str = "validation/project/fixtures";
/// The committed store (`store_fixture`): a project the CLI, R and the tests open.
pub const STORE_FIXTURE: &str = "validation/project/fixtures/store";
/// The golden bundle the store fixture ingests.
pub const GOLDEN_BUNDLE: &str = "validation/run-bundle/golden_bundle";
/// The same fit stopped at five iterations (issue #290): a second attempt on the same data cut
/// that did not converge and whose uncertainty report is not qualified.
pub const GOLDEN_BUNDLE_B: &str = "validation/run-bundle/golden_bundle_b";
/// The same fit started at the truth values of `simple_truth.model.json` (issue #290): a
/// second converged attempt on the same data cut, a different model revision, the same
/// optimum to within `1e-7` relative on every estimate.
pub const GOLDEN_BUNDLE_C: &str = "validation/run-bundle/golden_bundle_c";
/// A surface exploration on the same model and data: an attempt that is not a fit, so a
/// comparison lists it as indeterminate and counts it.
pub const EXPLORE_BUNDLE: &str = "validation/explore/reports/cl_profile.bundle";
/// The attempt id the store fixture's ingested bundle takes.
pub const STORE_IMPORT_ATTEMPT: &str = "import-20261017-120000-0001";
/// The attempt ids of the second fit and the exploration.
pub const STORE_IMPORT_ATTEMPT_B: &str = "import-20261017-120000-0002";
pub const STORE_IMPORT_ATTEMPT_EXPLORE: &str = "import-20261017-120000-0003";
/// The attempt id of the fit started at the truth values.
pub const STORE_IMPORT_ATTEMPT_C: &str = "import-20261017-120000-0004";
/// The project id of the store fixture.
pub const STORE_PROJECT_ID: &str = "proj-20261017-120000-1a2b";

const RECORDED_AT: &str = "2026-10-17T12:00:00Z";
const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

fn agent() -> Agent {
    Agent {
        frontend: "mantra".into(),
        user: None,
    }
}

fn environment() -> BundleEnvironment {
    BundleEnvironment {
        os: "macos".into(),
        arch: "aarch64".into(),
        rustc_version: "rustc 1.98.0".into(),
        cli_args: vec![
            "mantra".into(),
            "fit".into(),
            "/project/objects/sha256/ab/abcd.json".into(),
        ],
        git_commit: None,
        frontend: None,
    }
}

fn value<T: Serialize>(v: &T) -> serde_json::Value {
    serde_json::to_value(v).expect("fixture serializes")
}

/// Every fixture, by file name under `FIXTURES_DIR`, in a stable order. `root` is the
/// repository root the inputs are read from.
pub fn stage0_fixtures(root: &Path) -> Result<Vec<(String, serde_json::Value)>, String> {
    let model_bytes = std::fs::read(root.join(MODEL_INPUT)).map_err(|e| e.to_string())?;
    let events_bytes = std::fs::read(root.join(EVENTS_INPUT)).map_err(|e| e.to_string())?;
    let manifest_bytes = std::fs::read(root.join(GOLDEN_MANIFEST)).map_err(|e| e.to_string())?;
    let package = mantra_model::load_model_package(&model_bytes)
        .map_err(|e| e.to_string())?
        .package;
    let events = mantra_data::load_event_document(&events_bytes)
        .map_err(|e| e.to_string())?
        .document;
    let manifest: RunBundleManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| e.to_string())?;

    let model_entry = ModelEntry {
        digest: Digest::of_bytes(&model_bytes),
        model_id: package.scientific_model.id.0.clone(),
        semantic_hash: package.semantic_hash().map_err(|e| e.to_string())?,
        package_hash: package.package_hash().map_err(|e| e.to_string())?,
        schema_version: package.schema_version.clone(),
    };
    let revision =
        |derivation: Derivation, capture: Capture, note: &str| -> Result<ModelRevision, String> {
            ModelRevision {
                schema_version: MODEL_REVISION_SCHEMA.into(),
                revision_id: String::new(),
                model: model_entry.clone(),
                derivation,
                capture,
                recorded_at: RECORDED_AT.into(),
                agent: agent(),
                note: Some(note.into()),
                built: None,
            }
            .with_id()
        };
    let root_revision = revision(
        Derivation::Created,
        Capture::Recorded,
        "a one-compartment oral root",
    )?;
    let transformed = revision(
        Derivation::TransformedFrom {
            source: root_revision.revision_id.clone(),
            operations: Vec::new(),
            diff: None,
        },
        Capture::Asserted,
        "the same bytes recorded again as a transform: another revision, one object",
    )?;
    let second_root = revision(
        Derivation::Created,
        Capture::Asserted,
        "an independent discovery of the same model bytes: its own root, no merged history",
    )?;
    let composed = revision(
        Derivation::ComposedFrom {
            sources: vec![
                ComposedSource {
                    source: root_revision.revision_id.clone(),
                    components: vec!["central".into()],
                    mappings: BTreeMap::new(),
                },
                ComposedSource {
                    source: second_root.revision_id.clone(),
                    components: vec!["absorption".into()],
                    mappings: BTreeMap::from([("ka".to_string(), "ka_oral".to_string())]),
                },
            ],
            composition: None,
        },
        Capture::Recorded,
        "composed from two revisions with explicit component mappings; no single parent is invented",
    )?;
    let imported = revision(
        Derivation::ImportedFrom {
            source_digest: Digest::of_bytes(b"run1.mod").hex,
            adapter: "mantra-pharmpy".into(),
            certificate_digest: None,
            retained: Vec::new(),
        },
        Capture::Unknown,
        "imported from an external source with unknown ancestry",
    )?;

    let source_csv = DataArtifact {
        schema_version: DATA_ARTIFACT_SCHEMA.into(),
        data_id: String::new(),
        kind: DataKind::SourceCsv,
        payload: Digest::of_bytes(b"ID,TIME,DV\n1,0,.\n"),
        events: None,
        derived_from: None,
        generated_from: None,
        recorded_at: RECORDED_AT.into(),
        agent: agent(),
    }
    .with_id()?;
    let binding = DataArtifact {
        schema_version: DATA_ARTIFACT_SCHEMA.into(),
        data_id: String::new(),
        kind: DataKind::BindingProfile,
        payload: Digest::of_bytes(b"{\"schema_version\": \"mantra.data-binding/v1alpha2\"}"),
        events: None,
        derived_from: None,
        generated_from: None,
        recorded_at: RECORDED_AT.into(),
        agent: agent(),
    }
    .with_id()?;
    let report = DataArtifact {
        schema_version: DATA_ARTIFACT_SCHEMA.into(),
        data_id: String::new(),
        kind: DataKind::BindingReport,
        payload: Digest::of_bytes(b"{\"schema_version\": \"mantra.data-binding-report/v1alpha2\"}"),
        events: None,
        derived_from: None,
        generated_from: None,
        recorded_at: RECORDED_AT.into(),
        agent: agent(),
    }
    .with_id()?;
    let subjects: std::collections::BTreeSet<&str> = events
        .records
        .iter()
        .map(|r| r.subject.0.as_str())
        .collect();
    let canonical = DataArtifact {
        schema_version: DATA_ARTIFACT_SCHEMA.into(),
        data_id: String::new(),
        kind: DataKind::CanonicalEvents,
        payload: Digest::of_bytes(&events_bytes),
        events: Some(EventsSummary {
            schema_version: events.schema_version.clone(),
            record_count: events.records.len() as u64,
            subject_count: subjects.len() as u64,
            semantic_fingerprint: mantra_data::semantic_fingerprint(&events)
                .map_err(|e| e.to_string())?,
        }),
        derived_from: Some(DataDerivation {
            source: source_csv.data_id.clone(),
            binding: binding.data_id.clone(),
            report: report.data_id.clone(),
        }),
        generated_from: None,
        recorded_at: RECORDED_AT.into(),
        agent: agent(),
    }
    .with_id()?;
    let view = DataView {
        schema_version: DATA_VIEW_SCHEMA.into(),
        view_id: String::new(),
        source: canonical.data_id.clone(),
        selection: Selection::Whole,
        effective: EffectiveData {
            digest: canonical.payload.clone(),
            record_count: events.records.len() as u64,
            subject_count: subjects.len() as u64,
        },
    }
    .with_id()?;

    let policy_bytes = b"{\"eta_tolerance\": 1e-5, \"num_threads\": 4}".to_vec();
    let policy_digest = Digest::of_bytes(&policy_bytes);
    let resolved = ResolvedAnalysis {
        command: "fit".into(),
        model_digest: model_entry.digest.clone(),
        model_semantic_hash: model_entry.semantic_hash.clone(),
        view_id: view.view_id.clone(),
        effective_events_digest: canonical.payload.clone(),
        requests: BTreeMap::new(),
        runtime_policy: serde_json::from_slice(&policy_bytes).map_err(|e| e.to_string())?,
        arguments: BTreeMap::from([
            ("optimizer".to_string(), serde_json::json!("rtr")),
            ("max_iterations".to_string(), serde_json::json!(30)),
            ("verbosity".to_string(), serde_json::json!("verbose")),
        ]),
        engine_version: ENGINE_VERSION.into(),
        schema_versions: BTreeMap::from([
            ("model".to_string(), package.schema_version.clone()),
            ("events".to_string(), events.schema_version.clone()),
        ]),
    }
    .normalized();
    let analysis = Analysis {
        schema_version: ANALYSIS_SCHEMA.into(),
        analysis_id: String::new(),
        command: "fit".into(),
        model: root_revision.revision_id.clone(),
        data: view.view_id.clone(),
        requests: BTreeMap::new(),
        runtime_policy: policy_digest.clone(),
        arguments: resolved.arguments.clone(),
        fingerprint: analysis_fingerprint(&resolved)?,
        engine_version: ENGINE_VERSION.into(),
    }
    .with_id()?;

    let job_id = JobId::parse("fit-20261017-141832-9c3f")?;
    let run = RunRecord::from_bundle_manifest(&manifest, job_id.as_str());
    let attempt = |id: &str,
                   state: JobState,
                   exit: Option<ExitOutcome>,
                   status: Option<RunBundleStatus>,
                   run_id: Option<String>| Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: id.into(),
        analysis_id: analysis.analysis_id.clone(),
        fingerprint: analysis.fingerprint.clone(),
        job: Some(AttemptJob {
            job_id: id.into(),
            jobs_root: JobsRootKind::Project,
        }),
        execution: ExecutionRecord {
            state,
            started_at: Some("2026-10-17T14:18:33Z".into()),
            ended_at: Some("2026-10-17T14:30:00Z".into()),
            exit,
        },
        environment: environment(),
        runtime: RuntimeRecord {
            num_threads: Some(4),
            lanes: None,
        },
        scientific_status: status,
        warnings_count: 0,
        failures_count: 0,
        run_id,
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    let completed = attempt(
        job_id.as_str(),
        JobState::Completed,
        Some(ExitOutcome::Exited { code: 0 }),
        Some(RunBundleStatus::Success),
        Some(run.run_id.clone()),
    );
    let failed = attempt(
        "fit-20261017-150000-0a1b",
        JobState::Failed,
        Some(ExitOutcome::Exited { code: 1 }),
        None,
        None,
    );
    let cancelled = attempt(
        "fit-20261017-151500-7e2d",
        JobState::Cancelled,
        Some(ExitOutcome::Signaled { signal: 15 }),
        None,
        None,
    );

    let step = StepDescriptor {
        schema_version: STEP_SCHEMA.into(),
        project: StepProject {
            project_id: "proj-20261017-120000-1a2b".into(),
            name: "warfarin-population".into(),
        },
        resolver: Resolver::Relative {
            path: "../../..".into(),
        },
        origin: StepOrigin {
            revision_id: root_revision.revision_id.clone(),
            view_id: view.view_id.clone(),
            analysis_id: Some(analysis.analysis_id.clone()),
            attempt_id: Some(job_id.as_str().into()),
            external: Some(ExternalStep {
                manager: "study-tracker".into(),
                project_id: Some("ST-42".into()),
                step_id: Some("step-001".into()),
                job_id: None,
            }),
        },
        inputs: StepInputs {
            model: "model.json".into(),
            analysis: "analysis.json".into(),
            runtime_policy: "runtime-policy.json".into(),
        },
    };
    let receipt = StepReceipt {
        schema_version: STEP_RECEIPT_SCHEMA.into(),
        project_id: "proj-20261017-120000-1a2b".into(),
        attempt_id: "fit-20261017-160000-c4d5".into(),
        analysis_id: analysis.analysis_id.clone(),
        revision_id: transformed.revision_id.clone(),
        disposition: StepInputDisposition::NewRevision,
        submitted_at: "2026-10-17T16:00:00Z".into(),
        job_dir: "jobs/fit-20261017-160000-c4d5".into(),
        external: None,
    };

    let project = Project {
        schema_version: PROJECT_SCHEMA.into(),
        project_id: "proj-20261017-120000-1a2b".into(),
        name: "warfarin-population".into(),
        created_at: RECORDED_AT.into(),
        layout_version: crate::layout::LAYOUT_VERSION,
        store: StoreDeclaration::Local,
    };
    let refs = ProjectRefs {
        schema_version: PROJECT_REFS_SCHEMA.into(),
        generation: 3,
        refs: BTreeMap::from([
            (
                "base".to_string(),
                RefTarget {
                    kind: RefKind::Revision,
                    id: root_revision.revision_id.clone(),
                },
            ),
            (
                "two-compartment".to_string(),
                RefTarget {
                    kind: RefKind::Revision,
                    id: transformed.revision_id.clone(),
                },
            ),
            (
                "trial-cut-1".to_string(),
                RefTarget {
                    kind: RefKind::View,
                    id: view.view_id.clone(),
                },
            ),
            (
                "selected-for-report".to_string(),
                RefTarget {
                    kind: RefKind::Attempt,
                    id: job_id.as_str().into(),
                },
            ),
        ]),
    };

    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: "2026-10-17T14:18:32Z".into(),
        argv: vec![
            "mantra".into(),
            "fit".into(),
            "/project/objects/sha256/ab/abcd.json".into(),
            "/project/objects/sha256/cd/cdef.json".into(),
            "--max-iterations".into(),
            "30".into(),
        ],
        cwd: "/project/steps/step-001/source".into(),
        result: JobResult::Bundle {
            path: "/project/jobs/fit-20261017-141832-9c3f/bundle".into(),
        },
        submitted_by: Submitter {
            frontend: "mantra-ui".into(),
            pid: 4242,
            hostname: "node07".into(),
        },
        project: Some(ProjectBinding {
            root: "/project".into(),
            analysis_id: analysis.analysis_id.clone(),
            activity: None,
        }),
        external: None,
    };
    let supervisor = JobSupervisorRecord {
        schema_version: JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: 4243,
        child_pid: 4244,
        child_pgid: Some(4244),
        started_at: "2026-10-17T14:18:33Z".into(),
        hostname: "node07".into(),
        mantra_version: ENGINE_VERSION.into(),
    };
    let exit = JobExit {
        schema_version: JOB_EXIT_SCHEMA.into(),
        ended_at: "2026-10-17T14:30:00Z".into(),
        outcome: ExitOutcome::Exited { code: 0 },
        cancelled: false,
        result_present: true,
        last_progress: Some(LastProgress {
            status: Status::Completed,
            sequence: 212,
            event: EventKind::RunCompleted,
        }),
    };
    // What `mantra job status` reports for that directory (issue #189, Stage 2): the three
    // records, the state they imply and what the feed last said.
    let status = JobStatus {
        schema_version: JOB_STATUS_SCHEMA.into(),
        directory: "/project/jobs/fit-20261017-141832-9c3f".into(),
        state: JobState::Completed,
        request: Some(request.clone()),
        supervisor: Some(supervisor.clone()),
        exit: Some(exit.clone()),
        supervisor_alive: None,
        cancel_requested: false,
        result_present: true,
        progress: Some(ProgressSummary {
            command: Some("fit".into()),
            phases_completed: 4,
            current_phase: None,
            iterations_seen: 30,
            elapsed_ms: 687_000,
            last: exit.last_progress.clone(),
            warnings: 0,
            unparsed_lines: 0,
        }),
        unreadable: Vec::new(),
        remote: None,
        remote_status: None,
    };

    Ok(vec![
        ("project.json".into(), value(&project)),
        ("refs.json".into(), value(&refs)),
        ("revision_root.json".into(), value(&root_revision)),
        ("revision_transformed.json".into(), value(&transformed)),
        ("revision_second_root.json".into(), value(&second_root)),
        ("revision_composed.json".into(), value(&composed)),
        ("revision_imported.json".into(), value(&imported)),
        ("data_source.json".into(), value(&source_csv)),
        ("data_binding.json".into(), value(&binding)),
        ("data_binding_report.json".into(), value(&report)),
        ("data_events.json".into(), value(&canonical)),
        ("view_whole.json".into(), value(&view)),
        ("analysis_fit.json".into(), value(&analysis)),
        ("attempt_completed.json".into(), value(&completed)),
        ("attempt_failed.json".into(), value(&failed)),
        ("attempt_cancelled.json".into(), value(&cancelled)),
        ("run_record_from_golden_bundle.json".into(), value(&run)),
        ("step.json".into(), value(&step)),
        ("step_receipt.json".into(), value(&receipt)),
        ("jobs/request.json".into(), value(&request)),
        ("jobs/supervisor.json".into(), value(&supervisor)),
        ("jobs/exit.json".into(), value(&exit)),
        ("job_status.json".into(), value(&status)),
    ])
}

/// Builds the store fixture at `target` from the committed inputs under `root`, with fixed
/// times, so the tree is the same on every run: a root revision of the oral model, its events
/// as a data artifact and whole view, a `fit` analysis of the two, names, a step directory,
/// the golden bundle ingested as a completed attempt (Stage 1), and (Stage 2, issue #290) the
/// five-iteration bundle and the exploration ingested as two more attempts, one comparison of
/// the three with the golden fit as reference, and one decision selecting it. `target` is
/// removed first.
pub fn store_fixture(root: &Path, target: &Path) -> Result<(), String> {
    use crate::comparison::compare;
    use crate::decision::{decide, DecisionInput, Exclusion, Outcome};
    use crate::register::{
        ingest_bundle, record_analysis, register_data, register_model, register_whole_view,
        AnalysisInputs, Recorder,
    };
    use crate::steps::{create_step, NewStep, StepAnalysis, STEP_ANALYSIS_SCHEMA};
    use crate::store::Store;
    if target.exists() {
        std::fs::remove_dir_all(target).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(target).map_err(|e| e.to_string())?;
    let store = Store::init(
        target,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: STORE_PROJECT_ID.into(),
            name: "warfarin-population".into(),
            created_at: RECORDED_AT.into(),
            layout_version: crate::layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .map_err(|e| e.to_string())?;
    let recorder = Recorder {
        agent: agent(),
        recorded_at: RECORDED_AT.into(),
    };
    let model_bytes = std::fs::read(root.join(MODEL_INPUT)).map_err(|e| e.to_string())?;
    let events_bytes = std::fs::read(root.join(EVENTS_INPUT)).map_err(|e| e.to_string())?;
    let revision = register_model(
        &store,
        &model_bytes,
        Derivation::Created,
        Capture::Recorded,
        Some("a one-compartment oral root".into()),
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    let data = register_data(
        &store,
        &events_bytes,
        DataKind::CanonicalEvents,
        None,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    let view = register_whole_view(&store, &data).map_err(|e| e.to_string())?;
    let policy = serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default())
        .map_err(|e| e.to_string())?;
    let analysis = record_analysis(
        &store,
        &AnalysisInputs {
            command: "fit".into(),
            revision: &revision,
            view: &view,
            requests: BTreeMap::new(),
            runtime_policy: policy.clone(),
            arguments: vec!["--max-iterations".into(), "2".into()],
            engine_version: ENGINE_VERSION.into(),
            events_schema_version: data
                .events
                .as_ref()
                .map(|e| e.schema_version.clone())
                .unwrap_or_default(),
        },
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "base",
            RefTarget {
                kind: RefKind::Revision,
                id: revision.revision_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "trial",
            RefTarget {
                kind: RefKind::View,
                id: view.view_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "base-fit",
            RefTarget {
                kind: RefKind::Analysis,
                id: analysis.analysis_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    create_step(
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
            runtime_policy: policy,
            external: None,
            parent: None,
            resolver: None,
        },
    )
    .map_err(|e| e.to_string())?;
    ingest_bundle(
        &store,
        &root.join(GOLDEN_BUNDLE),
        &JobId::parse(STORE_IMPORT_ATTEMPT)?,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "golden",
            RefTarget {
                kind: RefKind::Attempt,
                id: STORE_IMPORT_ATTEMPT.into(),
            },
        )
        .map_err(|e| e.to_string())?;
    // Stage 2: three more attempts, a comparison and a decision.
    ingest_bundle(
        &store,
        &root.join(GOLDEN_BUNDLE_B),
        &JobId::parse(STORE_IMPORT_ATTEMPT_B)?,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    ingest_bundle(
        &store,
        &root.join(EXPLORE_BUNDLE),
        &JobId::parse(STORE_IMPORT_ATTEMPT_EXPLORE)?,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    ingest_bundle(
        &store,
        &root.join(GOLDEN_BUNDLE_C),
        &JobId::parse(STORE_IMPORT_ATTEMPT_C)?,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    let comparison = compare(
        &store,
        STORE_IMPORT_ATTEMPT,
        &[
            STORE_IMPORT_ATTEMPT_B.to_string(),
            STORE_IMPORT_ATTEMPT_EXPLORE.to_string(),
            STORE_IMPORT_ATTEMPT_C.to_string(),
        ],
        Some(
            "the converged fit against the one stopped at five iterations and the one started \
             at the truth values"
                .into(),
        ),
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    store
        .record_comparison(&comparison)
        .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "compared",
            RefTarget {
                kind: RefKind::Comparison,
                id: comparison.comparison_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    let decision = decide(
        &store,
        DecisionInput {
            comparison: comparison.comparison_id.clone(),
            exclusions: vec![Exclusion {
                attempt_id: STORE_IMPORT_ATTEMPT_EXPLORE.into(),
                reason: "a surface exploration, not a fit".into(),
            }],
            criteria: vec![
                "converged under the declared stopping rule".into(),
                "uncertainty report qualified".into(),
            ],
            outcome: Outcome::Selected {
                attempt_id: STORE_IMPORT_ATTEMPT.into(),
            },
            rationale: "the converged fit; the fit started at the truth values reaches the same \
                        optimum and adds nothing, and the five-iteration attempt stopped short \
                        with an uncertainty report that is not qualified"
                .into(),
            supersedes: None,
        },
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    store
        .record_decision(&decision)
        .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "selected-for-report",
            RefTarget {
                kind: RefKind::Decision,
                id: decision.decision_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    // The worked example's records (issue #274): a recorded transform of the root into a
    // two-compartment model, a warm start of it from the selected fit, and a correction of the
    // trial data cut, which leaves the fit analysis on the earlier cut requiring recomputation.
    let two_compartment = crate::authoring::transform_model(
        &store,
        &revision.revision_id,
        vec![TransformOperation::AddPeripheral {
            individuals: None,
            clearance: NewParameter {
                id: "Q".into(),
                value: 2.0,
                unit: "L/h".into(),
                domain: "positive".into(),
            },
            volume: NewParameter {
                id: "VP".into(),
                value: 40.0,
                unit: "L".into(),
                domain: "positive".into(),
            },
        }],
        Some("a peripheral compartment added to the root".into()),
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "two-compartment",
            RefTarget {
                kind: RefKind::Revision,
                id: two_compartment.revision_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    let warm = crate::transfer::transfer_parameters(
        &store,
        STORE_IMPORT_ATTEMPT,
        &two_compartment.revision_id,
        &crate::transfer::TransferRequest {
            mappings: BTreeMap::new(),
            only: None,
            unmatched: crate::transfer::Unmatched::KeepDeclared,
            allow_unconverged: false,
        },
        Some("the selected one-compartment fit's estimates as the two-compartment start".into()),
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "two-compartment-warm",
            RefTarget {
                kind: RefKind::Revision,
                id: warm.revision_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    let corrected_bytes = corrected_events(&events_bytes)?;
    let corrected = register_data(
        &store,
        &corrected_bytes,
        DataKind::CanonicalEvents,
        None,
        &recorder,
    )
    .map_err(|e| e.to_string())?;
    let corrected_view = register_whole_view(&store, &corrected).map_err(|e| e.to_string())?;
    crate::correction::record_correction(
        &store,
        &view.view_id,
        &corrected_view.view_id,
        CORRECTION_REASON,
        RECORDED_AT,
        agent(),
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "trial-corrected",
            RefTarget {
                kind: RefKind::View,
                id: corrected_view.view_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    // A filtered view of the trial: one observation excluded with its reason. Its dataset is
    // derived from the trial's payload, never stored.
    let (excluded, _) = crate::views::register_view(
        &store,
        &crate::views::ViewBase::View(view.view_id.clone()),
        vec![SelectionOperation::ExcludeRecords {
            records: vec![RecordExclusion {
                subject: "subject-2".into(),
                source_row: 12,
                reason: EXCLUSION_REASON.into(),
            }],
        }],
    )
    .map_err(|e| e.to_string())?;
    store
        .set_ref(
            "trial-excluded",
            RefTarget {
                kind: RefKind::View,
                id: excluded.view_id.clone(),
            },
        )
        .map_err(|e| e.to_string())?;
    // The writer lock is a runtime file, not part of the fixture.
    let _ = std::fs::remove_file(target.join(crate::layout::LOCK_FILE));
    Ok(())
}

/// Why the store fixture's filtered view excludes its one observation.
pub const EXCLUSION_REASON: &str =
    "the sample tube was mislabelled; the laboratory flagged the result as unreliable";

/// Why the store fixture's trial data was corrected.
pub const CORRECTION_REASON: &str =
    "the first observation of the first subject was transcribed with its decimal point shifted; \
     the corrected cut divides it by ten";

/// The oral events with the first observation's value divided by ten: the corrected cut of the
/// store fixture and of the tests.
pub fn corrected_events(events_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut document: serde_json::Value =
        serde_json::from_slice(events_bytes).map_err(|e| e.to_string())?;
    let record = document["records"]
        .as_array_mut()
        .ok_or("events have records")?
        .iter_mut()
        .find(|r| r["kind"] == "observation")
        .ok_or("events have an observation")?;
    let value = record["value"].as_f64().ok_or("an observation value")?;
    record["value"] = serde_json::json!(value / 10.0);
    let mut bytes = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// The Stage 2 fixtures (issue #290), read from a store `store_fixture` built: the comparison
/// and the decision as recorded, the run table, and the archive manifest of a whole export.
pub fn stage2_fixtures(store: &Path) -> Result<Vec<(String, serde_json::Value)>, String> {
    use crate::archive::{export_archive, ExportOptions};
    use crate::register::Recorder;
    use crate::run_table::run_table;
    use crate::store::Store;
    let store = Store::open(store).map_err(|e| e.to_string())?;
    let comparison = store
        .comparison(&store.resolve("compared").map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let decision = store
        .decision(
            &store
                .resolve("selected-for-report")
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    let table = run_table(&store).map_err(|e| e.to_string())?;
    let scratch = std::env::temp_dir().join(format!(
        "mantra-project-archive-fixture-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&scratch);
    let archive = export_archive(
        &store,
        &scratch,
        &ExportOptions::default(),
        &Recorder {
            agent: agent(),
            recorded_at: RECORDED_AT.into(),
        },
    )
    .map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&scratch);
    let resolve = |name: &str| store.resolve(name).map_err(|e| e.to_string());
    let typed = store
        .revision(&resolve("two-compartment")?)
        .map_err(|e| e.to_string())?;
    let warm = store
        .revision(&resolve("two-compartment-warm")?)
        .map_err(|e| e.to_string())?;
    let staleness = crate::correction::staleness_report(&store).map_err(|e| e.to_string())?;
    let correction = staleness
        .corrections
        .first()
        .cloned()
        .ok_or("the store records a correction")?;
    let lineage = crate::lineage::lineage(&store, &resolve("base")?).map_err(|e| e.to_string())?;
    // A dry run: every run the committed store holds is reached, each by the roots it names.
    let collection = crate::gc::plan_collection(&store, &crate::gc::GcOptions::default())
        .map_err(|e| e.to_string())?;
    Ok(vec![
        ("comparison.json".into(), value(&comparison)),
        ("decision.json".into(), value(&decision)),
        ("run_table.json".into(), value(&table)),
        ("project_archive.json".into(), value(&archive)),
        ("revision_transformed_typed.json".into(), value(&typed)),
        ("revision_initialized.json".into(), value(&warm)),
        ("correction.json".into(), value(&correction)),
        ("staleness_report.json".into(), value(&staleness)),
        ("lineage.json".into(), value(&lineage)),
        ("project_gc.json".into(), value(&collection)),
        (
            "view_filtered.json".into(),
            value(
                &store
                    .view(&resolve("trial-excluded")?)
                    .map_err(|e| e.to_string())?,
            ),
        ),
    ])
}

/// Every file under `dir`, relative path to bytes, for holding a generated tree to a
/// committed one.
pub fn tree_files(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) -> Result<(), String> {
        for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out)?;
            } else {
                let relative = path
                    .strip_prefix(base)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(
                    relative,
                    std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?,
                );
            }
        }
        Ok(())
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out)?;
    Ok(out)
}

/// The bytes a fixture file holds: pretty JSON with a trailing newline.
pub fn fixture_bytes(value: &serde_json::Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec_pretty(value).expect("fixture serializes");
    bytes.push(b'\n');
    bytes
}

/// A file of a bundle and the edit to make to its JSON (`rewrite_bundle`).
pub type BundleEdit<'a> = (&'a str, &'a dyn Fn(&mut serde_json::Value));

/// A copy of the bundle at `src` under `bundle_id` with `edits` applied to the named files and
/// every digest, count and hash the manifest states recomputed, so the standalone verifier
/// accepts it as a bundle in its own right: for the tests that need a second attempt that
/// differs from a committed one in exactly one input.
pub fn rewrite_bundle(
    src: &Path,
    dst: &Path,
    bundle_id: &str,
    edits: &[BundleEdit<'_>],
) -> Result<(), String> {
    fn copy_dir(from: &Path, to: &Path) -> Result<(), String> {
        std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
        for entry in std::fs::read_dir(from).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_dir(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), target).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
    copy_dir(src, dst)?;
    let manifest_path = dst.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    manifest["bundle_id"] = serde_json::json!(bundle_id);
    for (relative, edit) in edits {
        let path = dst.join(relative);
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        edit(&mut value);
        let bytes = serde_json::to_vec_pretty(&value).map_err(|e| e.to_string())?;
        std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        let sha = mantra_interop::bundle::compute_sha256(&bytes);
        let size = bytes.len();
        let path_of = |entry: &serde_json::Value| entry["path"].as_str().unwrap_or("").to_string();
        let entry = if *relative == path_of(&manifest["model"]) {
            let package = mantra_model::load_model_package(&bytes)
                .map_err(|e| e.to_string())?
                .package;
            manifest["model"]["semantic_hash"] =
                serde_json::json!(package.semantic_hash().map_err(|e| e.to_string())?);
            &mut manifest["model"]
        } else if *relative == path_of(&manifest["events"]) {
            let document = mantra_data::load_event_document(&bytes)
                .map_err(|e| e.to_string())?
                .document;
            let subjects: std::collections::BTreeSet<&str> = document
                .records
                .iter()
                .map(|r| r.subject.0.as_str())
                .collect();
            manifest["events"]["record_count"] = serde_json::json!(document.records.len());
            manifest["events"]["subject_count"] = serde_json::json!(subjects.len());
            &mut manifest["events"]
        } else if *relative == path_of(&manifest["runtime_policy"]) {
            &mut manifest["runtime_policy"]
        } else {
            manifest["artifacts"]
                .as_array_mut()
                .ok_or("manifest artifacts")?
                .iter_mut()
                .find(|a| a["path"] == *relative)
                .ok_or_else(|| format!("{relative} is not an artifact of the bundle"))?
        };
        entry["sha256"] = serde_json::json!(sha);
        entry["size_bytes"] = serde_json::json!(size);
    }
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let report = mantra_interop::bundle::verify_run_bundle(dst).map_err(|e| e.to_string())?;
    if !report.valid {
        return Err(format!(
            "the rewritten bundle does not verify: {:?}",
            report.errors
        ));
    }
    Ok(())
}
