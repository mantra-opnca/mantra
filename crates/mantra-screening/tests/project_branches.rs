//! Recording a screening into a project (issue #50) by every branch a report can take it down:
//! the base revision and view found or refused by name, an attempt id that is no job id, a
//! report with no recorded reference or nothing to compare with it, and a decision for every
//! outcome and classification the policy can give.

mod support;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use mantra_data::load_event_document;
use mantra_interop::bundle::BundleEnvironment;
use mantra_jobs::JobId;
use mantra_model::RuntimePolicy;
use mantra_project::decision::Outcome;
use mantra_project::{
    layout, register_data, register_model, register_whole_view, Agent, Capture, DataKind, DataView,
    Derivation, ModelRevision, Project, Recorder, Store, StoreDeclaration, PROJECT_SCHEMA,
};
use mantra_screening::project::{locate, record_screening, RecordedScreening, RecordingInputs};
use mantra_screening::{
    candidate_artifact, screen, Classification, DecisionOutcome, Runtime, ScreeningReport,
};
use support::*;

const ATTEMPT: &str = "screen-models-20261020-120000-00aa";
const CREATED_AT: &str = "2026-10-20T12:00:00Z";

/// The small request on its residual axis alone: the base and the proportional-error candidate,
/// both fitted, with no stability arm and the lean predictive protocol.
fn screened() -> &'static (ScreeningReport, BTreeMap<String, Vec<u8>>) {
    &screening().0
}

/// The screening, and the fit configuration and runtime policy its candidates were fitted
/// under, serialized as a recording records them.
#[allow(clippy::type_complexity)]
fn screening() -> &'static (
    (ScreeningReport, BTreeMap<String, Vec<u8>>),
    Vec<u8>,
    Vec<u8>,
) {
    static SCREENED: OnceLock<(
        (ScreeningReport, BTreeMap<String, Vec<u8>>),
        Vec<u8>,
        Vec<u8>,
    )> = OnceLock::new();
    SCREENED.get_or_init(|| {
        let mut request = small_request();
        request.proposals.disposition.truncate(1);
        request.proposals.iiv.truncate(1);
        request.objective.fit.max_iterations = 15;
        request.predictive.held_out.folds = 4;
        request.predictive.in_sample_npde.replicates = 10;
        request.stability.multistart = None;
        request.stability.subject_folds = false;
        request.stability.residual_marginalization = false;
        request.stability.leave_one_proposal_out = false;
        let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
        let events = load_event_document(&bytes).unwrap().document;
        let (_, population) = base_events();
        let policy = RuntimePolicy {
            num_threads: Some(2),
            ..RuntimePolicy::default()
        };
        let screened = screen(
            &base_model_bytes(),
            &events,
            &population,
            &request,
            &policy,
            &Runtime::default(),
        )
        .unwrap();
        let config = request
            .objective
            .fit
            .config(request.objective.marginal_approximation);
        assert_eq!(
            screened.report.ledger.iter().filter(|r| r.fitted()).count(),
            2,
            "both candidates are fitted"
        );
        (
            (screened.report, screened.artifacts),
            serde_json::to_vec_pretty(&config).unwrap(),
            serde_json::to_vec_pretty(&policy).unwrap(),
        )
    })
}

fn events_bytes() -> Vec<u8> {
    std::fs::read(root().join(BASE_EVENTS)).unwrap()
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "mantra".into(),
            user: None,
        },
        recorded_at: CREATED_AT.into(),
    }
}

fn environment() -> BundleEnvironment {
    BundleEnvironment {
        os: "macos".into(),
        arch: "aarch64".into(),
        rustc_version: "rustc 1.98.0".into(),
        cli_args: vec!["mantra".into(), "screen-models".into()],
        git_commit: None,
        frontend: None,
    }
}

struct Project_ {
    dir: PathBuf,
    store: Store,
}

impl Drop for Project_ {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A fresh store, with the base package and the events registered when `register` says so.
fn project(tag: &str, register_base: bool, register_events: bool) -> Project_ {
    let dir = std::env::temp_dir().join(format!(
        "mantra-screening-project-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = Store::init(
        &dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261020-120000-00aa".into(),
            name: tag.into(),
            created_at: CREATED_AT.into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap();
    if register_base {
        register_model(
            &store,
            &base_model_bytes(),
            Derivation::Created,
            Capture::Recorded,
            None,
            &recorder(),
        )
        .unwrap();
    }
    if register_events {
        let data = register_data(
            &store,
            &events_bytes(),
            DataKind::CanonicalEvents,
            None,
            &recorder(),
        )
        .unwrap();
        register_whole_view(&store, &data).unwrap();
    }
    Project_ { dir, store }
}

fn record(
    project: &Project_,
    report: &ScreeningReport,
    attempt: &str,
) -> mantra_types::Result<RecordedScreening> {
    record_with(project, report, &screened().1, attempt)
}

fn record_with(
    project: &Project_,
    report: &ScreeningReport,
    artifacts: &BTreeMap<String, Vec<u8>>,
    attempt: &str,
) -> mantra_types::Result<RecordedScreening> {
    record_at(project, report, artifacts, attempt, CREATED_AT)
}

fn record_at(
    project: &Project_,
    report: &ScreeningReport,
    artifacts: &BTreeMap<String, Vec<u8>>,
    attempt: &str,
    created_at: &str,
) -> mantra_types::Result<RecordedScreening> {
    let (revision, view): (ModelRevision, DataView) = locate(
        &project.store,
        &report.provenance.base_model_hash,
        &events_bytes(),
    )?;
    let attempt = JobId::parse(attempt).map_err(mantra_types::MantraError::Validation)?;
    record_screening(
        &project.store,
        &RecordingInputs {
            report,
            artifacts,
            base_revision: &revision,
            view: &view,
            events_bytes: &events_bytes(),
            events_schema_version: "mantra.events/v1alpha5",
            request_bytes: b"{}",
            policy_bytes: &screening().2,
            config_bytes: &screening().1,
            occasion_config_bytes: None,
            environment: &environment(),
            attempt: &attempt,
            created_at,
            recorder: &recorder(),
        },
    )
}

/// The report's two fitted candidates: the reference (the base) and the other.
fn reference_and_other(report: &ScreeningReport) -> (String, String) {
    let reference = report.provenance.reference.clone().unwrap();
    let other = report
        .ledger
        .iter()
        .find(|r| r.fitted() && r.candidate_id != reference)
        .unwrap()
        .candidate_id
        .clone();
    (reference, other)
}

#[test]
fn the_base_revision_and_view_are_found_by_hash_and_digest_or_refused_by_name() {
    let (report, _) = screened();
    let hash = &report.provenance.base_model_hash;

    let empty = project("locate-empty", false, true);
    let error = locate(&empty.store, hash, &events_bytes()).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "validation error: no revision of the project has semantic hash {hash}; register \
             the base package first"
        )
    );

    let no_view = project("locate-no-view", true, false);
    let error = locate(&no_view.store, hash, &events_bytes()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("no view of the project has effective data ")
            && message.ends_with("; register the events first"),
        "{message}"
    );
    // The digest named is the events' own sha256.
    use sha2::Digest as _;
    let hex = format!("{:x}", sha2::Sha256::digest(events_bytes()));
    assert!(message.contains(&hex), "{message}");

    let full = project("locate-full", true, true);
    let (revision, view) = locate(&full.store, hash, &events_bytes()).unwrap();
    assert_eq!(&revision.model.semantic_hash, hash);
    assert_eq!(view.effective.digest.hex, hex);
}

#[test]
fn an_attempt_id_that_is_not_a_job_id_is_refused_before_anything_is_recorded() {
    let (report, _) = screened();
    let p = project("bad-attempt", true, true);
    let (revision, view) = locate(
        &p.store,
        &report.provenance.base_model_hash,
        &events_bytes(),
    )
    .unwrap();
    // A job id read from a record unchecked (the id's serialized form is its bare text), with
    // no date, time and hex for the candidates' attempt ids to keep.
    let short: JobId = serde_json::from_value(serde_json::json!("screen-models")).unwrap();
    let (_, artifacts) = screened();
    let error = record_screening(
        &p.store,
        &RecordingInputs {
            report,
            artifacts,
            base_revision: &revision,
            view: &view,
            events_bytes: &events_bytes(),
            events_schema_version: "mantra.events/v1alpha5",
            request_bytes: b"{}",
            policy_bytes: &screening().2,
            config_bytes: &screening().1,
            occasion_config_bytes: None,
            environment: &environment(),
            attempt: &short,
            created_at: CREATED_AT,
            recorder: &recorder(),
        },
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "validation error: attempt id screen-models is not a job id"
    );
    assert!(p.store.list_ids(layout::ATTEMPTS_DIR).unwrap().is_empty());
}

#[test]
fn a_report_with_no_recorded_reference_records_its_candidates_and_compares_nothing() {
    let (report, _) = screened();
    let mut report = report.clone();
    report.provenance.reference = None;
    let p = project("no-reference", true, true);
    let recorded = record(&p, &report, ATTEMPT).unwrap();
    assert_eq!(recorded.attempts.len(), 2);
    assert_eq!(recorded.revisions.len(), 2);
    assert!(recorded.comparison.is_none() && recorded.decision.is_none());
    assert!(p
        .store
        .list_ids(layout::COMPARISONS_DIR)
        .unwrap()
        .is_empty());
    // Every candidate's attempt keeps the screening's date, time and hex.
    assert!(recorded
        .attempts
        .values()
        .all(|a| a.starts_with("screen-") && a.ends_with("-20261020-120000-00aa")));
    assert_eq!(p.store.list_ids(layout::ATTEMPTS_DIR).unwrap().len(), 2);
}

#[test]
fn a_report_whose_reference_is_its_only_fitted_candidate_compares_nothing() {
    let (report, _) = screened();
    let mut report = report.clone();
    let (reference, _) = reference_and_other(&report);
    report.ledger.retain(|r| r.candidate_id == reference);
    let p = project("reference-only", true, true);
    let recorded = record(&p, &report, ATTEMPT).unwrap();
    assert_eq!(
        recorded.attempts.keys().collect::<Vec<_>>(),
        vec![&reference]
    );
    // The base candidate is the base revision itself, not a new one.
    let base = locate(
        &p.store,
        &report.provenance.base_model_hash,
        &events_bytes(),
    )
    .unwrap()
    .0;
    assert_eq!(recorded.revisions[&reference], base.revision_id);
    assert!(recorded.comparison.is_none() && recorded.decision.is_none());
}

/// Records `report` with its main decision's outcome replaced, and returns the decision.
fn decision_under(
    tag: &str,
    edit: impl FnOnce(&mut ScreeningReport, &str, &str),
) -> (mantra_project::Decision, RecordedScreening) {
    let (report, _) = screened();
    let mut report = report.clone();
    let (reference, other) = reference_and_other(&report);
    edit(&mut report, &reference, &other);
    let p = project(tag, true, true);
    let recorded = record(&p, &report, ATTEMPT).unwrap();
    let decision = p
        .store
        .decision(recorded.decision.as_ref().unwrap())
        .unwrap();
    assert_eq!(&decision.comparison, recorded.comparison.as_ref().unwrap());
    (decision, recorded)
}

#[test]
fn one_preferred_candidate_is_the_decisions_selected_attempt() {
    let (decision, recorded) = decision_under("preferred", |report, _, other| {
        report.decisions.main.outcome = DecisionOutcome::Preferred {
            candidates: vec![other.to_string()],
            class: None,
        };
        report.decisions.main.rationale = vec!["ahead by the margin".into()];
    });
    let (report, _) = screened();
    let (_, other) = reference_and_other(report);
    assert_eq!(
        decision.outcome,
        Outcome::Selected {
            attempt_id: recorded.attempts[&other].clone()
        }
    );
    assert_eq!(
        decision.rationale,
        "preferred by population_screening_policy/v1: ahead by the margin"
    );
    assert!(decision
        .criteria
        .iter()
        .any(|c| c == "policy population_screening_policy/v1"));
}

#[test]
fn a_preferred_candidate_that_was_not_recorded_leaves_the_decision_indeterminate() {
    let (decision, _) = decision_under("preferred-unrecorded", |report, _, _| {
        report.decisions.main.outcome = DecisionOutcome::Preferred {
            candidates: vec!["cand:0000000000000000".into()],
            class: None,
        };
    });
    assert_eq!(decision.outcome, Outcome::Indeterminate);
    assert_eq!(
        decision.rationale,
        "the preferred candidate was not recorded"
    );
}

#[test]
fn a_preferred_equivalence_class_is_recorded_as_indeterminate_naming_the_class() {
    let (decision, _) = decision_under("preferred-class", |report, reference, other| {
        report.decisions.main.outcome = DecisionOutcome::Preferred {
            candidates: vec![reference.to_string(), other.to_string()],
            class: Some("residual_forms".into()),
        };
        report.decisions.main.rationale = vec!["one class".into(), "two members".into()];
    });
    assert_eq!(decision.outcome, Outcome::Indeterminate);
    assert!(
        decision
            .rationale
            .starts_with("preferred as a predeclared equivalence class residual_forms; ")
            && decision.rationale.ends_with(": one class; two members"),
        "{}",
        decision.rationale
    );
}

#[test]
fn plausible_alternatives_and_unretained_candidates_are_indeterminate_with_their_exclusions() {
    let (decision, recorded) = decision_under("plausible", |report, reference, other| {
        let main = &mut report.decisions.main;
        main.outcome = DecisionOutcome::PlausibleAlternatives {
            leader: Some(reference.to_string()),
            alternatives: vec![other.to_string()],
        };
        main.rationale = vec!["within the margin".into()];
        main.classification = BTreeMap::from([
            (reference.to_string(), Classification::NotRetained),
            (
                other.to_string(),
                Classification::UnsupportedExtension {
                    of: reference.to_string(),
                },
            ),
        ]);
    });
    assert_eq!(decision.outcome, Outcome::Indeterminate);
    assert_eq!(
        decision.rationale,
        "plausible alternatives remain under population_screening_policy/v1: within the margin"
    );
    let (report, _) = screened();
    let (reference, other) = reference_and_other(report);
    let reasons: BTreeMap<&str, &str> = decision
        .exclusions
        .iter()
        .map(|e| (e.attempt_id.as_str(), e.reason.as_str()))
        .collect();
    assert_eq!(
        reasons,
        BTreeMap::from([
            (
                recorded.attempts[&reference].as_str(),
                "behind the leader by the objective margin and separated from it"
            ),
            (
                recorded.attempts[&other].as_str(),
                format!(
                    "an extension of {reference} not ahead of it by the objective margin: its \
                     added structure is unsupported"
                )
                .as_str()
            ),
        ])
    );
    assert_eq!(decision.counts.excluded, 2);
    assert_eq!(decision.counts.eligible, 0);
}

#[test]
fn an_occasion_level_candidate_is_not_recorded_without_the_occasion_fitters_configuration() {
    // An occasion-level package and the occasion-aware fitter's own result in place of the
    // reference's artifacts: the candidate is a `fit` analysis of an occasion-level plan, whose
    // configuration the
    // recording must be given.
    let model =
        std::fs::read(root().join("fixtures/one_compartment_oral_iov_formulation.model.json"))
            .unwrap();
    let events = load_event_document(
        &std::fs::read(root().join("fixtures/one_compartment_oral_iov.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&events).unwrap();
    let package = mantra_model::load_model_package(&model).unwrap().package;
    let plan =
        mantra_screening::stages::feasibility::compile_against(&package, &population).unwrap();
    let config = mantra_fit::occasion_fit::OccasionFitConfig {
        fit: mantra_fit::FitConfig {
            max_iterations: 2,
            ..mantra_fit::FitConfig::default()
        },
        inner: mantra_fit::occasion_fit::OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient:
            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        metric_density: Default::default(),
    };
    let fit = mantra_fit::AnyFitResult::from(
        mantra_fit::occasion_fit::fit_trust_region_occasion(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap(),
    );

    let (report, artifacts) = screened();
    let (reference, _) = reference_and_other(report);
    let mut artifacts = artifacts.clone();
    artifacts.insert(candidate_artifact(&reference, "model"), model);
    artifacts.insert(
        candidate_artifact(&reference, "fit"),
        serde_json::to_vec_pretty(&fit).unwrap(),
    );
    let p = project("occasion-no-config", true, true);
    let error = record_with(&p, report, &artifacts, ATTEMPT).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "validation error: {reference} is an occasion-level candidate and the recording has \
             no occasion-aware fit configuration"
        )
    );
    // The analysis it would have recorded is a `fit` one, whatever the plan's structure.
    let analyses: Vec<String> = p
        .store
        .list_ids(layout::ANALYSES_DIR)
        .unwrap()
        .into_iter()
        .map(|id| p.store.analysis(&id).unwrap().command)
        .collect();
    assert!(analyses.iter().all(|c| c == "fit"), "{analyses:?}");
}

#[test]
fn a_composed_candidate_is_recorded_as_transformed_from_the_base_by_its_operations() {
    let (report, _) = screened();
    let mut report = report.clone();
    let (_, other) = reference_and_other(&report);
    let record = report
        .ledger
        .iter_mut()
        .find(|r| r.candidate_id == other)
        .unwrap();
    record.derivations[0].composition = Some(
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.composition-record/v1alpha1",
            "composition": "two_part",
            "composition_hash": "c0",
            "flattened_hash": "f0",
            "children": [],
            "links": [],
            "dose_owner": "pk",
            "disconnected": [],
            "feedback": []
        }))
        .unwrap(),
    );
    let operations = record.derivations[0].operations.clone();
    assert!(!operations.is_empty());
    let p = project("composed", true, true);
    let recorded = record_with(&p, &report, &screened().1, ATTEMPT).unwrap();
    let base = locate(
        &p.store,
        &report.provenance.base_model_hash,
        &events_bytes(),
    )
    .unwrap()
    .0;
    let revision = p.store.revision(&recorded.revisions[&other]).unwrap();
    assert_ne!(revision.revision_id, base.revision_id);
    match &revision.derivation {
        Derivation::TransformedFrom {
            source,
            operations: recorded_operations,
            ..
        } => {
            assert_eq!(source, &base.revision_id);
            assert_eq!(recorded_operations, &operations);
        }
        other => panic!("{other:?}"),
    }
    assert!(revision
        .note
        .as_deref()
        .is_some_and(|n| n.starts_with(&format!(
            "screening candidate {}",
            recorded_key(&recorded, &revision.revision_id)
        ))));
}

fn recorded_key(recorded: &RecordedScreening, revision: &str) -> String {
    recorded
        .revisions
        .iter()
        .find(|(_, r)| r.as_str() == revision)
        .map(|(c, _)| c.clone())
        .unwrap()
}

#[test]
fn recording_a_screening_again_is_idempotent_and_a_different_run_under_its_attempt_is_refused() {
    let (report, artifacts) = screened();
    let p = project("twice", true, true);
    let first = record(&p, report, ATTEMPT).unwrap();
    assert!(first.comparison.is_some() && first.decision.is_some());
    // The same bytes again: every manifest is the one already written.
    let again = record(&p, report, ATTEMPT).unwrap();
    assert_eq!(again.attempts, first.attempts);
    assert_eq!(again.revisions, first.revisions);
    assert_eq!(again.comparison, first.comparison);
    assert_eq!(again.decision, first.decision);
    assert_eq!(p.store.list_ids(layout::ATTEMPTS_DIR).unwrap().len(), 2);
    assert_eq!(p.store.list_ids(layout::COMPARISONS_DIR).unwrap().len(), 1);
    // The same attempt ids for a run made at another time: the store refuses to overwrite a
    // written run, and the refusal is carried as a validation error.
    let error = record_at(&p, report, artifacts, ATTEMPT, "2026-10-21T08:00:00Z").unwrap_err();
    assert!(
        matches!(error, mantra_types::MantraError::Validation(_)),
        "{error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("exists with different content; a manifest is never overwritten")
            && message.contains(&format!("run-{}", first.attempts.values().next().unwrap())),
        "{message}"
    );
    assert_eq!(p.store.list_ids(layout::ATTEMPTS_DIR).unwrap().len(), 2);
}
