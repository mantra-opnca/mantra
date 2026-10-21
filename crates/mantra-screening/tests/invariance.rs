//! Determinism (issue #50): a strict-mode report is byte-identical across thread counts, an
//! interrupted run resumed from its checkpoints is byte-identical to a fresh one and evaluates no
//! completed candidate twice, and the relaxed numerical mode is named in the report.

mod support;

use mantra_data::load_event_document;
use mantra_model::RuntimePolicy;
use mantra_screening::{screen, Checkpoint, Runtime, ScreeningReport};
use mantra_types::{ExecutionPolicy, NumericalMode};
use support::*;

fn run(threads: Option<usize>, mode: NumericalMode, runtime: &Runtime) -> Result<Vec<u8>, String> {
    let mut request = small_request();
    request.objective.fit.max_iterations = 25;
    request.predictive.in_sample_npde.replicates = 20;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let policy = RuntimePolicy {
        num_threads: threads,
        execution: ExecutionPolicy {
            numerical_mode: mode,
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
        let mut request = small_request();
        request.objective.fit.max_iterations = 25;
        request.predictive.in_sample_npde.replicates = 20;
        request.stability.multistart = None;
        request.hash().unwrap()
    };
    let checkpoint = || Checkpoint::new(&dir, &request_hash).unwrap();
    let stopped = run(
        Some(2),
        NumericalMode::Strict,
        &Runtime {
            checkpoint: Some(checkpoint()),
            stop_after_candidates: Some(3),
        },
    )
    .unwrap_err();
    assert!(stopped.contains("stopped after 3 of 8"), "{stopped}");
    let written = std::fs::read_dir(checkpoint().dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("cand_"))
        .count();
    assert_eq!(written, 3);
    // Resume: the three are read back, the five others evaluated, and the report is the fresh one.
    let resumed = run(
        Some(2),
        NumericalMode::Strict,
        &Runtime {
            checkpoint: Some(checkpoint()),
            stop_after_candidates: None,
        },
    )
    .unwrap();
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint().dir().join("summary.json")).unwrap())
            .unwrap();
    assert_eq!(summary["reused_candidates"].as_array().unwrap().len(), 3);
    assert_eq!(summary["evaluated_candidates"].as_array().unwrap().len(), 5);
    let fresh = run(Some(2), NumericalMode::Strict, &Runtime::default()).unwrap();
    assert!(
        resumed == fresh,
        "a resumed report differs from a fresh one"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
