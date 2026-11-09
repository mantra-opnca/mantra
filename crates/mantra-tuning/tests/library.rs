//! The tuning library in process (issue #176): a plan and its freeze under a test resolver, and
//! scoring, selection, the comparison, the decision and the report over attempts linked to a
//! frozen inventory. The trials are the committed golden fits (`validation/run-bundle/`), ingested
//! and linked to the inventory by their activity, so no fit runs here; the binary's own sweep is
//! `crates/mantra-cli/tests/tuning.rs`.

use mantra_fit::pipeline::{StageFitRequest, FIT_STAGE_REQUEST_SCHEMA};
use mantra_jobs::{JobId, ProjectActivity};
use mantra_project::tuning::*;
use mantra_project::*;
use mantra_tuning::report::{record_report, Execution, ReportInputs};
use mantra_tuning::selection::EntryState;
use mantra_tuning::{AnalysisResolver, BaseContext};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tuning-lib-{label}-{}", std::process::id()));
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
        recorded_at: "2026-11-09T12:00:00Z".into(),
    }
}

fn store(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261109-120000-0001".into(),
            name: "tuning".into(),
            created_at: "2026-11-09T12:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

/// A resolver standing in for the CLI: the default policy (relaxed where the flag says so), the
/// default fit configuration, and `--max-iterations` as the one fit flag.
struct TestResolver;

impl AnalysisResolver for TestResolver {
    fn runtime_policy(
        &self,
        _: &str,
        arguments: &[String],
        _: &[String],
    ) -> Result<Vec<u8>, String> {
        let mut policy = mantra_model::RuntimePolicy::default();
        if arguments
            .windows(2)
            .any(|w| w[0] == "--numerical-mode" && w[1] == "relaxed")
        {
            policy.execution.numerical_mode = mantra_types::NumericalMode::Relaxed;
        }
        serde_json::to_vec_pretty(&policy).map_err(|e| e.to_string())
    }

    fn fit_stage_request(&self, arguments: &[String]) -> Result<StageFitRequest, String> {
        let mut config = mantra_fit::FitConfig::default();
        if let Some(w) = arguments.windows(2).find(|w| w[0] == "--max-iterations") {
            config.max_iterations = w[1].parse().map_err(|e| format!("{e}"))?;
        }
        Ok(StageFitRequest {
            schema_version: FIT_STAGE_REQUEST_SCHEMA.into(),
            stage_id: "fit".into(),
            optimizer: mantra_fit::OptimizerKind::Rtr,
            config,
            latent_structure: Default::default(),
        })
    }

    fn without_fit_flags(&self, arguments: &[String]) -> Result<Vec<String>, String> {
        let mut kept = Vec::new();
        let mut skip = false;
        for a in arguments {
            if skip {
                skip = false;
            } else if a == "--max-iterations" {
                skip = true;
            } else {
                kept.push(a.clone());
            }
        }
        Ok(kept)
    }
}

fn selection() -> Value {
    json!({"gates": {"converged": true, "completed": false, "uncertainty_qualified": false,
                     "conditional_hessian_audit_clear": false},
           "order": [{"metric": "objective", "direction": "minimize"}],
           "ties": {"rule": "canonical_order"}})
}

#[test]
fn a_plan_names_its_tuples_and_its_freeze_records_what_it_planned() {
    let dir = scratch("plan");
    let store = store(&dir.join("project"));
    let r = recorder();
    let model =
        fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap();
    let revision = register_model(
        &store,
        &model,
        Derivation::Created,
        Capture::Recorded,
        None,
        &r,
    )
    .unwrap();
    let events = fs::read(root().join("fixtures/tuning/population30.events.json")).unwrap();
    let data = register_data(&store, &events, DataKind::CanonicalEvents, None, &r).unwrap();
    let view = register_whole_view(&store, &data).unwrap();
    let request = json!({
        "schema_version": "mantra.tuning-request/v1alpha1",
        "base": {"revision": revision.revision_id, "view": view.view_id,
                 "analysis": {"command": "fit", "arguments": ["--max-iterations", "40"]}},
        "axes": [
            {"id": "model", "target": "model", "values": [
                {"id": "one"},
                {"id": "same", "operations": [{"kind": "set_initial", "parameter": "CL", "value": 4.2}]},
                {"id": "nope", "operations": [{"kind": "remove_parameter", "id": "NOPE"}]}]},
            {"id": "quadrature", "target": "fit.marginal_approximation", "values": [
                {"id": "laplace", "value": {"kind": "laplace_continuous"}},
                {"id": "agq1", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 1}},
                {"id": "agq3", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 3}}]},
            {"id": "mode", "target": "runtime.numerical_mode",
             "values": [{"id": "strict", "value": "strict"}, {"id": "relaxed", "value": "relaxed"}]}
        ],
        "constraints": [{"when": {"quadrature": "agq3", "mode": "relaxed"}, "reason": "not needed"}],
        "max_candidates": 18,
        "evaluation": {"held_out": {"folds": 3}},
        "selection": selection(),
        "seed": 3
    });
    let loaded = mantra_tuning::load_request_bytes(serde_json::to_vec(&request).unwrap(), &|f| {
        Err(format!("no file {f}"))
    })
    .unwrap();
    let context = BaseContext::read(&store, &loaded, "0.1.0").unwrap();
    let plan = mantra_tuning::plan(&loaded, &context, &TestResolver).unwrap();
    // `same` sets CL to its own value: no change, the base model, so a duplicate of `one`.
    assert_eq!(
        plan.tuples[6].disposition,
        TupleDisposition::Duplicate {
            candidate: plan.candidates[0].key.clone()
        }
    );
    // Removing an undeclared parameter is the operation's own refusal.
    let refused = &plan.tuples[12].disposition;
    assert!(
        matches!(
            refused,
            TupleDisposition::Infeasible {
                reason: InfeasibleReason::TransformRefused,
                ..
            }
        ),
        "{refused:?}"
    );
    assert!(matches!(
        plan.tuples[5].disposition,
        TupleDisposition::Infeasible {
            reason: InfeasibleReason::ConstraintExcluded,
            ..
        }
    ));
    assert_eq!(plan.counts.candidates, 3);
    assert_eq!(plan.estimate.attempts_per_candidate, 7);
    assert!(plan.notes.iter().any(|n| n.contains("accuracy/cost")));
    assert!(plan
        .notes
        .iter()
        .any(|n| n.contains("objective declarations")));
    let held = plan.held_out.as_ref().unwrap();
    assert_eq!(
        held.views.iter().map(|v| v.held_out_subjects).sum::<u64>(),
        30
    );

    let inventory = mantra_tuning::freeze(&store, &loaded, &context, &plan, &r).unwrap();
    inventory.validate().unwrap();
    assert_eq!(
        store.tuning_inventory(&inventory.inventory_id).unwrap(),
        inventory
    );
    assert!(store.verify().unwrap().valid);
    let frozen = mantra_tuning::load_frozen(&store, &inventory).unwrap();
    assert_eq!(frozen.hash, loaded.hash);
    let _ = fs::remove_dir_all(&dir);
}

/// The golden fits ingested, each re-recorded as a trial linked to `inventory`.
struct Golden {
    store: Store,
    ingested: Vec<Ingested>,
}

fn golden(dir: &Path) -> Golden {
    let store = store(&dir.join("project"));
    let mut ingested = Vec::new();
    for (k, name) in ["golden_bundle", "golden_bundle_b", "golden_bundle_c"]
        .iter()
        .enumerate()
    {
        let id = JobId::parse(&format!("import-20261109-12000{k}-000{k}")).unwrap();
        ingested.push(
            ingest_bundle(
                &store,
                &root().join("validation/run-bundle").join(name),
                &id,
                &recorder(),
            )
            .unwrap(),
        );
    }
    Golden { store, ingested }
}

fn link(store: &Store, from: &Attempt, id: &str, activity: ProjectActivity) -> Attempt {
    let mut attempt = from.clone();
    attempt.attempt_id = id.into();
    attempt.activity = Some(activity);
    store.record_attempt(&attempt).unwrap();
    attempt
}

fn inventory(golden: &Golden, request: &Value) -> (TuningInventory, mantra_tuning::LoadedRequest) {
    let store = &golden.store;
    let bytes = serde_json::to_vec(request).unwrap();
    let loaded = mantra_tuning::load_request_bytes(bytes.clone(), &|f| Err(f.to_string())).unwrap();
    let candidates: Vec<TuningCandidate> = golden
        .ingested
        .iter()
        .enumerate()
        .map(|(k, g)| TuningCandidate {
            key: g.analysis.fingerprint.clone(),
            label: format!("c{}", k + 1),
            tuples: vec![k as u64],
            revision_id: g.revision.revision_id.clone(),
            model_semantic_hash: g.revision.model.semantic_hash.clone(),
            analysis_id: g.analysis.analysis_id.clone(),
            folds: Vec::new(),
        })
        .collect();
    let inventory = TuningInventory {
        schema_version: TUNING_INVENTORY_SCHEMA.into(),
        inventory_id: String::new(),
        request: store.publish_object(&bytes).unwrap(),
        request_hash: loaded.hash.clone(),
        base: TuningBase {
            revision_id: golden.ingested[0].revision.revision_id.clone(),
            view_id: golden.ingested[0].view.view_id.clone(),
            command: "fit".into(),
        },
        engine_version: "0.1.0".into(),
        axes: vec![TuningAxis {
            id: "run".into(),
            target: "model".into(),
            class: AxisClass::Scientific,
            values: vec!["a".into(), "b".into(), "c".into()],
        }],
        tuples: candidates
            .iter()
            .enumerate()
            .map(|(k, c)| TuningTuple {
                index: k as u64,
                values: vec![["a", "b", "c"][k].into()],
                disposition: TupleDisposition::Candidate {
                    candidate: c.key.clone(),
                },
            })
            .collect(),
        candidates,
        held_out: None,
        counts: InventoryCounts {
            tuples: 3,
            candidates: 3,
            duplicates: 0,
            infeasible: 0,
        },
        estimate: CostEstimate {
            candidates: 3,
            attempts_per_candidate: 1,
            attempts: 3,
            transferred_revisions: 0,
        },
        recorded_at: "2026-11-09T12:00:00Z".into(),
        agent: recorder().agent,
    }
    .with_id()
    .unwrap();
    store.record_tuning_inventory(&inventory).unwrap();
    (inventory, loaded)
}

fn request_for(golden: &Golden) -> Value {
    json!({
        "schema_version": "mantra.tuning-request/v1alpha1",
        "base": {"revision": golden.ingested[0].revision.revision_id,
                 "view": golden.ingested[0].view.view_id,
                 "analysis": {"command": "fit"}},
        "axes": [{"id": "run", "target": "model", "values": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}],
        "max_candidates": 3,
        "evaluation": {"information_criterion": {"sample_size": "subjects"}},
        "selection": selection(),
        "seed": 1
    })
}

#[test]
fn linked_trials_are_scored_selected_and_recorded_as_a_comparison_decision_and_report() {
    let dir = scratch("report");
    let golden = golden(&dir);
    let (inventory, loaded) = inventory(&golden, &request_for(&golden));
    let store = &golden.store;
    for (k, g) in golden.ingested.iter().enumerate() {
        link(
            store,
            &g.attempt,
            &format!("fit-20261109-12010{k}-000{k}"),
            ProjectActivity {
                kind: TUNING_ACTIVITY.into(),
                record: inventory.inventory_id.clone(),
                member: inventory.candidates[k].key.clone(),
                role: "full".into(),
                fold: None,
                rerun_of: None,
            },
        );
    }
    let stop = StopRecord {
        condition: StopCondition::Completed,
        considered: 3,
        detail: "every candidate ran".into(),
    };
    let report = record_report(ReportInputs {
        store,
        loaded: &loaded,
        inventory: &inventory,
        executions: &[Execution::Ran; 3],
        stop: stop.clone(),
        supersedes: None,
        recorder: &recorder(),
    })
    .unwrap();
    assert_eq!(
        report.candidates[1].status,
        CandidateStatus::Ineligible,
        "{report:#?}"
    );
    assert!(matches!(report.outcome, TuningOutcome::Selected { .. }));
    assert!(report.decision.is_some() && report.comparison.is_some());
    let selected = report
        .candidates
        .iter()
        .find(|c| c.status == CandidateStatus::Selected)
        .unwrap();
    assert!(selected.metrics["aic"].name.starts_with("aic("));
    assert!(!selected.counted_coordinates.is_empty());
    assert_eq!(store.tuning_report(&report.report_id).unwrap(), report);
    assert!(store.verify().unwrap().valid);

    // The same evidence with the late candidates stopped or out of budget: the digest holds a
    // past-stop-point candidate as one never run after the stop, and the budget is its own status.
    let stopped = record_report(ReportInputs {
        store,
        loaded: &loaded,
        inventory: &inventory,
        executions: &[Execution::Ran, Execution::Ran, Execution::NotRunStopped],
        stop: StopRecord {
            condition: StopCondition::StoppingRule,
            considered: 2,
            detail: "stopped".into(),
        },
        supersedes: Some(report.report_id.clone()),
        recorder: &recorder(),
    })
    .unwrap();
    let past = record_report(ReportInputs {
        store,
        loaded: &loaded,
        inventory: &inventory,
        executions: &[Execution::Ran, Execution::Ran, Execution::PastStopPoint],
        stop: StopRecord {
            condition: StopCondition::StoppingRule,
            considered: 2,
            detail: "stopped".into(),
        },
        supersedes: None,
        recorder: &recorder(),
    })
    .unwrap();
    assert_eq!(
        stopped.scientific_outcome_digest,
        past.scientific_outcome_digest
    );
    assert_eq!(past.candidates[2].status, CandidateStatus::PastStopPoint);
    // c3 still ran and its full attempt is listed, but it is never compared.
    assert!(!past.candidates[2].attempts.is_empty());
    let budget = record_report(ReportInputs {
        store,
        loaded: &loaded,
        inventory: &inventory,
        executions: &[
            Execution::Ran,
            Execution::NotRunBudget,
            Execution::NotRunBudget,
        ],
        stop: StopRecord {
            condition: StopCondition::Budget,
            considered: 1,
            detail: "budget".into(),
        },
        supersedes: None,
        recorder: &recorder(),
    })
    .unwrap();
    // One full-data attempt: no comparison, so nothing can be selected.
    assert_eq!(
        budget.outcome,
        TuningOutcome::Indeterminate {
            reason: IndeterminateReason::NoComparableAttempt
        }
    );
    assert!(budget.decision.is_none());
    assert_eq!(budget.counts.by_status["not_run_budget"], 2);
    assert!(store.verify().unwrap().valid);
    // A report whose candidates are not its inventory's is refused.
    let mut forged = report.clone();
    forged.candidates.swap(0, 1);
    let forged = forged.with_id();
    assert!(forged.map_or(true, |f| store.record_tuning_report(&f).is_err()));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scoring_reads_held_out_folds_and_leaves_an_unscored_metric_named() {
    let dir = scratch("score");
    let golden = golden(&dir);
    let mut request = request_for(&golden);
    request["evaluation"] = json!({"held_out": {"folds": 2}});
    let (mut inventory, loaded) = inventory(&golden, &request);
    let view = golden.ingested[0].view.view_id.clone();
    inventory.held_out = Some(HeldOutFolds {
        folds: 2,
        seed: 1,
        stream: mantra_tuning::FOLD_STREAM.into(),
        event_fingerprint: "x".into(),
        views: (0..2)
            .map(|fold| FoldViews {
                fold,
                training_view: view.clone(),
                held_out_view: view.clone(),
                held_out_subjects: 4,
            })
            .collect(),
    });
    let candidate = inventory.candidates[0].clone();
    let base = &golden.ingested[0].attempt;
    let trial = |id: &str, role: &str, fold: Option<u32>| {
        let mut attempt = base.clone();
        attempt.attempt_id = id.into();
        attempt.activity = Some(ProjectActivity {
            kind: TUNING_ACTIVITY.into(),
            record: inventory.inventory_id.clone(),
            member: candidate.key.clone(),
            role: role.into(),
            fold,
            rerun_of: None,
        });
        attempt
    };
    // Both folds trained and scored: the golden run's own evaluation stands in for each score.
    let attempts: Vec<Attempt> = vec![
        trial("fit-20261109-120200-0000", "full", None),
        trial("fit-20261109-120201-0000", "train", Some(0)),
        trial("evaluate-population-20261109-120202-0000", "score", Some(0)),
        trial("fit-20261109-120203-0000", "train", Some(1)),
        trial("evaluate-population-20261109-120204-0000", "score", Some(1)),
    ];
    for attempt in &attempts {
        golden.store.record_attempt(attempt).unwrap();
    }
    let scored =
        mantra_tuning::scoring::score(&golden.store, &loaded, &inventory, &candidate, &attempts)
            .unwrap()
            .unwrap();
    let EntryState::Scored { metrics, .. } = &scored.state else {
        panic!("{:?}", scored.state)
    };
    let held = metrics[&mantra_tuning::request::Metric::HeldOutObjective]
        .clone()
        .unwrap();
    let objective = metrics[&mantra_tuning::request::Metric::Objective]
        .clone()
        .unwrap();
    assert!(held.is_finite() && objective.is_finite());
    assert_eq!(
        scored.metric_values["held_out_objective"].name,
        "held_out(LaplaceContinuous, 2 folds)"
    );
    // A fold that never trained leaves the held-out metric unscored, by name; the fit still counts.
    let scored = mantra_tuning::scoring::score(
        &golden.store,
        &loaded,
        &inventory,
        &candidate,
        &attempts[..3],
    )
    .unwrap()
    .unwrap();
    assert!(scored.unscored["held_out_objective"].contains("fold 1: no training fit ran"));
    // No full-data trial: nothing to score.
    assert!(mantra_tuning::scoring::score(
        &golden.store,
        &loaded,
        &inventory,
        &candidate,
        &attempts[1..]
    )
    .unwrap()
    .is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_trial_that_ended_without_a_result_leaves_its_candidate_or_metric_unscored_by_name() {
    let dir = scratch("unscored");
    let golden = golden(&dir);
    let mut request = request_for(&golden);
    request["evaluation"] = json!({"held_out": {"folds": 2}});
    let (mut inventory, loaded) = inventory(&golden, &request);
    let view = golden.ingested[0].view.view_id.clone();
    inventory.held_out = Some(HeldOutFolds {
        folds: 2,
        seed: 1,
        stream: mantra_tuning::FOLD_STREAM.into(),
        event_fingerprint: "x".into(),
        views: (0..2)
            .map(|fold| FoldViews {
                fold,
                training_view: view.clone(),
                held_out_view: view.clone(),
                held_out_subjects: 4,
            })
            .collect(),
    });
    let candidate = inventory.candidates[0].clone();
    let mut counter = 0;
    let mut trial =
        |from: &Attempt, role: &str, fold: Option<u32>, state: mantra_jobs::JobState| {
            counter += 1;
            let mut attempt = from.clone();
            attempt.attempt_id = format!("fit-20261109-1203{counter:02}-0000");
            attempt.execution.state = state;
            attempt.failure = Some("it stopped".into());
            attempt.activity = Some(ProjectActivity {
                kind: TUNING_ACTIVITY.into(),
                record: inventory.inventory_id.clone(),
                member: candidate.key.clone(),
                role: role.into(),
                fold,
                rerun_of: None,
            });
            golden.store.record_attempt(&attempt).unwrap();
            attempt
        };
    use mantra_jobs::JobState::{Cancelled, Completed, Failed};
    let good = golden.ingested[0].attempt.clone();
    let unconverged = golden.ingested[1].attempt.clone();
    let score = |attempts: &[Attempt]| {
        mantra_tuning::scoring::score(&golden.store, &loaded, &inventory, &candidate, attempts)
            .unwrap()
            .unwrap()
    };
    let cancelled = trial(&good, "full", None, Cancelled);
    assert!(
        matches!(score(&[cancelled]).state, EntryState::Cancelled(ref why) if why.contains("cancelled"))
    );
    let failed = trial(&good, "full", None, Failed);
    assert!(
        matches!(score(&[failed]).state, EntryState::Failed(ref why) if why.contains("it stopped"))
    );
    let full = trial(&good, "full", None, Completed);
    let failed_train = trial(&good, "train", Some(0), Failed);
    let why = &score(&[full.clone(), failed_train]).unscored["held_out_objective"];
    assert!(why.contains("fold 0 training"), "{why}");
    let late_train = trial(&unconverged, "train", Some(0), Completed);
    let why = &score(&[full.clone(), late_train]).unscored["held_out_objective"];
    assert!(why.contains("did not converge"), "{why}");
    let train = trial(&good, "train", Some(0), Completed);
    let failed_score = trial(&good, "score", Some(0), Failed);
    let why = &score(&[full.clone(), train.clone()]).unscored["held_out_objective"];
    assert!(why.contains("no scoring evaluation"), "{why}");
    let why = &score(&[full, train, failed_score]).unscored["held_out_objective"];
    assert!(why.contains("fold 0 scoring"), "{why}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_plan_refuses_what_its_fitter_would_and_a_freeze_needs_two_candidates() {
    let dir = scratch("refusals");
    let store = store(&dir.join("project"));
    let r = recorder();
    let model =
        fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap();
    let revision = register_model(
        &store,
        &model,
        Derivation::Created,
        Capture::Recorded,
        None,
        &r,
    )
    .unwrap();
    let events =
        fs::read(root().join("validation/basic/fixtures/simple_population.events.json")).unwrap();
    let data = register_data(&store, &events, DataKind::CanonicalEvents, None, &r).unwrap();
    let view = register_whole_view(&store, &data).unwrap();
    let request = |axes: Value, evaluation: Value| {
        json!({
            "schema_version": "mantra.tuning-request/v1alpha1",
            "base": {"revision": revision.revision_id, "view": view.view_id,
                     "analysis": {"command": "fit", "arguments": ["--max-iterations", "5"]}},
            "axes": axes,
            "max_candidates": 8,
            "evaluation": evaluation,
            "selection": selection(),
            "seed": 1
        })
    };
    let load = |value: &Value| {
        mantra_tuning::load_request_bytes(serde_json::to_vec(value).unwrap(), &|f| {
            Err(f.to_string())
        })
        .unwrap()
    };
    let coordinates = json!([{"id": "coordinates", "target": "fit.latent_coordinates", "values": [
        {"id": "centered", "value": "centered"}, {"id": "noncentered", "value": "non-centered"}]}]);
    let loaded = load(&request(coordinates.clone(), json!({})));
    let context = BaseContext::read(&store, &loaded, "0.1.0").unwrap();
    let plan = mantra_tuning::plan(&loaded, &context, &TestResolver).unwrap();
    assert!(matches!(&plan.tuples[1].disposition,
        TupleDisposition::Infeasible { reason: InfeasibleReason::RefusedByFitter, detail } if detail.contains("non-centered")));
    // One candidate is no sweep: nothing is frozen.
    let error = mantra_tuning::freeze(&store, &loaded, &context, &plan, &r).unwrap_err();
    assert!(error.contains("1 effective candidate"), "{error}");
    assert!(store
        .list_ids(layout::TUNING_INVENTORIES_DIR)
        .map_or(true, |ids| ids.is_empty()));
    // More folds than subjects is refused before anything else.
    let folds = load(&request(coordinates, json!({"held_out": {"folds": 9}})));
    let error = mantra_tuning::plan(&folds, &context, &TestResolver).unwrap_err();
    assert!(error.contains("9 folds of 8 subjects"), "{error}");
    // A transformation that loads but does not compile is infeasible by the compiler's words.
    let broken = load(&request(
        json!([{"id": "model", "target": "model", "values": [
            {"id": "one"},
            {"id": "dangling", "operations": [{"kind": "remove_parameter", "id": "CL"}]}]}]),
        json!({}),
    ));
    let plan = mantra_tuning::plan(&broken, &context, &TestResolver).unwrap();
    assert!(
        matches!(
            plan.tuples[1].disposition,
            TupleDisposition::Infeasible {
                reason: InfeasibleReason::DoesNotCompile,
                ..
            }
        ),
        "{:?}",
        plan.tuples[1]
    );
    let _ = fs::remove_dir_all(&dir);
}
