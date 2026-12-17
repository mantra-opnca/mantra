//! Determinism (issue #50): a strict-mode report is byte-identical across thread counts, an
//! interrupted run resumed from its checkpoints is byte-identical to a fresh one and evaluates no
//! completed candidate twice, and the relaxed numerical mode is named in the report.

mod support;

use mantra_data::load_event_document;
use mantra_model::RuntimePolicy;
use mantra_screening::{screen, Checkpoint, Runtime, ScreeningReport};
use mantra_types::{ExecutionPolicy, NumericalMode};
use support::*;

/// The small request at the cost these tests can afford under coverage instrumentation: four
/// candidates (the IIV axis at its base), two held-out folds and ten NPDE replicates. Every
/// parallel axis a screening has (candidates, folds, separations, stability arms) is still run.
fn lean_request() -> mantra_screening::ScreeningRequest {
    let mut request = small_request();
    request.proposals.iiv.truncate(1);
    request.objective.fit.max_iterations = 25;
    request.predictive.held_out.folds = 2;
    request.predictive.in_sample_npde.replicates = 10;
    request
}

fn run(threads: Option<usize>, mode: NumericalMode, runtime: &Runtime) -> Result<Vec<u8>, String> {
    let mut request = lean_request();
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let policy = RuntimePolicy {
        num_threads: threads,
        execution: ExecutionPolicy {
            numerical_mode: mode,
            ..ExecutionPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    let screened = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &policy,
        runtime,
    )
    .map_err(|e| e.to_string())?;
    Ok(serde_json::to_vec_pretty(&screened.report).unwrap())
}

#[test]
fn a_strict_report_is_byte_identical_across_thread_counts() {
    let one = run(Some(1), NumericalMode::Strict, &Runtime::default()).unwrap();
    let four = run(Some(4), NumericalMode::Strict, &Runtime::default()).unwrap();
    if one != four {
        let a = String::from_utf8(one.clone()).unwrap();
        let b = String::from_utf8(four.clone()).unwrap();
        let differing: Vec<String> = a
            .lines()
            .zip(b.lines())
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .take(8)
            .map(|(i, (x, y))| format!("line {i}: {x} | {y}"))
            .collect();
        panic!(
            "the report moved with the thread count:\n{}",
            differing.join("\n")
        );
    }
    let report: ScreeningReport = serde_json::from_slice(&one).unwrap();
    assert_eq!(report.provenance.numerical_mode, "strict");
}

#[test]
fn a_relaxed_run_names_its_mode() {
    let relaxed: ScreeningReport =
        serde_json::from_slice(&run(Some(2), NumericalMode::Relaxed, &Runtime::default()).unwrap())
            .unwrap();
    assert_eq!(relaxed.provenance.numerical_mode, "relaxed");
    let strict: ScreeningReport =
        serde_json::from_slice(&run(Some(2), NumericalMode::Strict, &Runtime::default()).unwrap())
            .unwrap();
    // The same candidates fitted; two fits that converge in both modes end at the same objective
    // to the declared tolerance (`docs/execution-contract.md` 2.2: 1e-6, absolute).
    let mut converged_pairs = 0;
    for (a, b) in relaxed.ledger.iter().zip(&strict.ledger) {
        assert_eq!(a.candidate_id, b.candidate_id);
        let converged = |r: &mantra_screening::CandidateRecord| {
            r.stages
                .objective
                .output
                .as_ref()
                .is_some_and(|o| o.fit.converged)
        };
        if let (Some(x), Some(y)) = (a.objective(), b.objective()) {
            if converged(a) && converged(b) {
                assert!((x - y).abs() <= 1e-6, "{x} vs {y}");
                converged_pairs += 1;
            }
        }
    }
    assert!(converged_pairs > 0, "no candidate converged in both modes");
}

#[test]
fn an_interrupted_run_resumes_without_evaluating_a_completed_candidate_twice() {
    let dir = std::env::temp_dir().join(format!("mantra-screening-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let request_hash = {
        let mut request = lean_request();
        request.stability.multistart = None;
        request.hash().unwrap()
    };
    let checkpoint = || Checkpoint::new(&dir, &request_hash).unwrap();
    let stopped = run(
        Some(2),
        NumericalMode::Strict,
        &Runtime {
            checkpoint: Some(checkpoint()),
            stop_after_candidates: Some(2),
            ..Runtime::default()
        },
    )
    .unwrap_err();
    assert!(stopped.contains("stopped after 2 of 4"), "{stopped}");
    let written = std::fs::read_dir(checkpoint().dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("cand_"))
        .count();
    assert_eq!(written, 2);
    // Resume: the two are read back, the two others evaluated, and the report is the fresh one.
    let resumed = run(
        Some(2),
        NumericalMode::Strict,
        &Runtime {
            checkpoint: Some(checkpoint()),
            stop_after_candidates: None,
            ..Runtime::default()
        },
    )
    .unwrap();
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint().dir().join("summary.json")).unwrap())
            .unwrap();
    assert_eq!(summary["reused_candidates"].as_array().unwrap().len(), 2);
    assert_eq!(summary["evaluated_candidates"].as_array().unwrap().len(), 2);
    let fresh = run(Some(2), NumericalMode::Strict, &Runtime::default()).unwrap();
    assert!(
        resumed == fresh,
        "a resumed report differs from a fresh one"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The three keyed draws of a screening (the leave-subjects-out folds, the thinning offsets and
/// the multistart starts) are keyed by the seed and the events' semantic fingerprint, never by the
/// request: a request that changes its policy version or its fit budget on the same data moves no
/// draw, and only other data does. (The fourth campaign of `validation/population_screening`
/// redrew its folds when its request was amended; this holds the rule that stops it.)
#[test]
fn a_request_amendment_on_the_same_data_moves_no_keyed_draw() {
    use mantra_screening::request::ThinningSpec;
    use mantra_screening::stages::objective::fold_assignment;
    use mantra_screening::stages::stability::thinned_population;

    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let fingerprint = mantra_data::semantic_fingerprint(&events).unwrap();
    let (_, population) = base_events();
    let folds = fold_assignment(&population, 2, 50011, &fingerprint);
    assert_eq!(folds, fold_assignment(&population, 2, 50011, &fingerprint));
    assert_ne!(
        folds,
        fold_assignment(&population, 2, 50011, "another-data-fingerprint"),
        "the folds must depend on the data they partition"
    );
    let spec = ThinningSpec {
        keep_every: 2,
        seed: 7,
    };
    let (thinned, kept, dropped) = thinned_population(&events, &spec, &fingerprint).unwrap();
    let (again, kept_again, dropped_again) =
        thinned_population(&events, &spec, &fingerprint).unwrap();
    assert_eq!((kept, dropped), (kept_again, dropped_again));
    assert_eq!(
        serde_json::to_vec(&thinned).unwrap(),
        serde_json::to_vec(&again).unwrap()
    );

    // End to end: two requests differing in the policy version and the budget give the same arms.
    let screen_with = |preset: u32, budget: usize| -> ScreeningReport {
        let mut request = lean_request();
        request.policy.preset = mantra_screening::PolicyPreset::from_number(preset);
        request.objective.fit.max_iterations = budget;
        let policy = RuntimePolicy {
            num_threads: Some(2),
            ..RuntimePolicy::default()
        };
        screen(
            &base_model_bytes(),
            &events,
            &population,
            &request,
            &policy,
            &Runtime::default(),
        )
        .unwrap()
        .report
    };
    let a = screen_with(1, 25);
    let b = screen_with(2, 30);
    assert_ne!(a.request_hash, b.request_hash);
    let declared = |r: &ScreeningReport| -> Vec<serde_json::Value> {
        r.stability
            .iter()
            .map(|arm| serde_json::to_value(&arm.declared).unwrap())
            .collect()
    };
    assert_eq!(
        declared(&a),
        declared(&b),
        "the arms' declarations moved with the request"
    );
    let starts = |r: &ScreeningReport| -> Vec<serde_json::Value> {
        r.ledger
            .iter()
            .filter_map(|c| c.stages.stability.output.as_ref())
            .filter_map(|s| s.multistart.as_ref())
            .flat_map(|m| {
                m.starts
                    .iter()
                    .map(|s| serde_json::to_value(&s.start_coordinates).unwrap())
            })
            .collect()
    };
    assert!(!starts(&a).is_empty());
    assert_eq!(
        starts(&a),
        starts(&b),
        "the multistart starts moved with the request"
    );
    let held_out = |r: &ScreeningReport| -> Vec<Vec<String>> {
        r.ledger
            .iter()
            .filter_map(|c| c.stages.objective.output.as_ref())
            .filter_map(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .flat_map(|h| h.folds.iter().map(|f| f.held_out_subjects.clone()))
            .collect()
    };
    assert!(!held_out(&a).is_empty());
    assert_eq!(
        held_out(&a),
        held_out(&b),
        "the folds moved with the request"
    );
}

/// Scheduling is runtime policy (issue #50): the evaluation set handed to the workers in reverse
/// canonical order gives the canonical report byte for byte, and a progress observer counts the
/// candidates attempted, completed and failed without moving a byte of it.
#[test]
fn neither_the_schedule_nor_an_observer_moves_the_report() {
    use mantra_exec::progress::{observe, IterationSnapshot, Loop, Observer, Unit};
    use mantra_screening::Schedule;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Counts(Mutex<std::collections::BTreeMap<&'static str, (usize, Option<usize>)>>);
    impl Observer for Counts {
        fn iteration(&self, _: Loop, _: &IterationSnapshot<'_>) {}
        fn advance(&self, unit: Unit, completed: usize, total: Option<usize>) {
            let mut map = self.0.lock().unwrap();
            let entry = map.entry(unit.name()).or_insert((0, total));
            entry.0 = entry.0.max(completed);
        }
    }

    let canonical = run(Some(3), NumericalMode::Strict, &Runtime::default()).unwrap();
    let reversed = run(
        Some(3),
        NumericalMode::Strict,
        &Runtime {
            schedule: Schedule::Reversed,
            ..Runtime::default()
        },
    )
    .unwrap();
    assert!(
        canonical == reversed,
        "the report moved with the scheduling order"
    );
    let counts = Arc::new(Counts::default());
    let observed = observe(counts.clone(), || {
        run(Some(3), NumericalMode::Strict, &Runtime::default()).unwrap()
    });
    assert!(canonical == observed, "an observer moved the report");
    let report: ScreeningReport = serde_json::from_slice(&canonical).unwrap();
    let evaluated = report
        .ledger
        .iter()
        .filter(|r| r.stages.objective.status != mantra_screening::StageStatus::NotRun)
        .count();
    let failed = report.ledger.iter().filter(|r| r.has_failure()).count();
    let map = counts.0.lock().unwrap();
    assert_eq!(
        map.get("candidate"),
        Some(&(evaluated, Some(evaluated))),
        "every candidate attempted is counted once, pairs are not candidates: {map:?}"
    );
    assert_eq!(
        map.get("failed_candidate").map(|c| c.0),
        Some(failed),
        "{map:?}"
    );
}

/// The order proposals are listed in moves no candidate identity, keyed draw or decision
/// (issue #50): reversing every axis's list of proposals gives the same candidates, the
/// same folds, the same multistart starts and the same classification of every candidate.
#[test]
fn the_order_of_the_proposals_moves_no_identity_draw_or_decision() {
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let screen_with = |reverse: bool| -> ScreeningReport {
        let mut request = lean_request();
        if reverse {
            for list in [
                &mut request.proposals.disposition,
                &mut request.proposals.residual,
                &mut request.proposals.iiv,
            ] {
                list.reverse();
            }
        }
        let policy = RuntimePolicy {
            num_threads: Some(3),
            ..RuntimePolicy::default()
        };
        screen(
            &base_model_bytes(),
            &events,
            &population,
            &request,
            &policy,
            &Runtime::default(),
        )
        .unwrap()
        .report
    };
    let a = screen_with(false);
    let b = screen_with(true);
    let by_id = |r: &ScreeningReport| -> std::collections::BTreeMap<String, serde_json::Value> {
        r.ledger
            .iter()
            .map(|c| {
                let folds = c
                    .stages
                    .objective
                    .output
                    .as_ref()
                    .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
                    .map(|h| {
                        h.folds
                            .iter()
                            .map(|f| f.held_out_subjects.clone())
                            .collect::<Vec<_>>()
                    });
                let starts = c
                    .stages
                    .stability
                    .output
                    .as_ref()
                    .and_then(|s| s.multistart.as_ref())
                    .map(|m| {
                        m.starts
                            .iter()
                            .map(|s| serde_json::to_value(&s.start_coordinates).unwrap())
                            .collect::<Vec<_>>()
                    });
                (
                    c.candidate_id.clone(),
                    serde_json::json!({
                        "hash": c.semantic_hash,
                        "objective": c.objective(),
                        "folds": folds,
                        "starts": starts,
                        "class": serde_json::to_value(
                            r.decisions.main.classification.get(&c.candidate_id)
                        ).unwrap(),
                    }),
                )
            })
            .collect()
    };
    let (x, y) = (by_id(&a), by_id(&b));
    assert_eq!(
        x.keys().collect::<Vec<_>>(),
        y.keys().collect::<Vec<_>>(),
        "the candidate set moved"
    );
    for (id, value) in &x {
        assert_eq!(value, &y[id], "{id} moved with the proposal order");
    }
    assert_eq!(
        serde_json::to_value(&a.decisions.main.outcome).unwrap(),
        serde_json::to_value(&b.decisions.main.outcome).unwrap()
    );
}
