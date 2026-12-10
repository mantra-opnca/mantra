//! Actual-data benchmark arms (issue #86): the timed attempt count is the production optimizer's
//! attempt count, an arm that cannot run keeps its slot, and strict arms agree bitwise.

use mantra_benchmark::*;
use mantra_data::canonical_hash;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use serde_json::json;

mod support;
use support::*;

#[test]
fn the_timed_attempts_are_the_production_optimizers_attempts() {
    let fixture = fixture();
    let request = request(json!({"threads": [1], "budget": {"attempted_iterations": 3}}));
    let report = run(&request, &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::Completed, "{report:#?}");
    let arm = &report.arms[0];
    // The same fit, run directly and unobserved.
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &fixture.plan,
        &fixture.population,
        &fixture.policy,
        &config,
    )
    .unwrap();
    let attempts: Vec<_> = direct
        .iterations
        .iter()
        .filter(|entry| {
            entry.rejection_reason != Some(mantra_fit::IterationRejectionReason::AlreadyConverged)
        })
        .collect();
    assert_eq!(arm.attempt_count, Some(attempts.len()));
    let timed = arm.attempts.as_ref().unwrap();
    for (timed, traced) in timed.iter().zip(&attempts) {
        assert_eq!(timed.attempt, traced.iteration);
        assert_eq!(timed.objective.to_bits(), traced.objective.to_bits());
        assert!(timed.seconds > 0.0);
    }
    // The observer changes nothing: the arm's fit is the direct fit.
    assert_eq!(arm.objective, Some(direct.objective));
    assert!(arm.setup_seconds.is_some());
}

#[test]
fn strict_arms_at_one_and_two_threads_agree_bitwise() {
    let fixture = fixture();
    let request =
        request(json!({"threads": [1, 2], "repeats": 2, "arm_order": "rotated_by_repeat"}));
    let report = run(&request, &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::Completed, "{report:#?}");
    assert_eq!(report.arms.len(), 4);
    let first = &report.arms[0];
    for arm in &report.arms {
        assert_eq!(arm.objective_bits, first.objective_bits);
        assert_eq!(arm.estimates_digest, first.estimates_digest);
        assert_eq!(arm.work, first.work);
    }
    let agreement = report.summary.unwrap().agreement.unwrap();
    assert!(agreement.bitwise_identical_objective_and_estimates);
    assert!(agreement.within_contract);
    // Rotation: the second repeat runs the two-thread arm first.
    let order = &report.schedule.unwrap().order;
    assert_eq!(order[0].threads, 1);
    assert_eq!(order[2].threads, 2);
}

#[test]
fn a_thread_count_beyond_the_available_parallelism_keeps_its_slot_and_gives_no_speedup() {
    let fixture = fixture();
    let request = request(json!({"threads": [1, 8]}));
    let report = run(&request, &prepared(&fixture, 2));
    assert_eq!(report.arms.len(), 2);
    let refused = &report.arms[1];
    assert_eq!(refused.status, ArmStatus::Refused);
    assert!(refused
        .reason
        .as_deref()
        .unwrap()
        .starts_with("thread_count_exceeds_available_parallelism"));
    assert!(refused.attempts.is_none() && refused.attempt_count.is_none());
    let summary = report.summary.unwrap();
    assert_eq!(summary.per_threads[1].speedup_vs_one_thread, None);
    assert!(matches!(
        summary.per_threads[1].comparability,
        Comparability::NotComparable { .. }
    ));
    // No comparison with the one-thread arm exists, so the report says so.
    assert_eq!(report.status, ReportStatus::NoUsableComparison);
    assert_eq!(report.hardware.logical_parallelism, 2);
}

#[test]
fn a_population_search_a_recovery_stage_and_a_penalized_fit_are_refused_by_name_before_timing() {
    let fixture = fixture();
    for (optimizer, code) in [
        ("multistart", "unsupported_population_search"),
        ("iterative-two-stage", "unsupported_recovery_stage"),
        // A group-LASSO fit (issue #368) takes proximal Newton steps the timer does not see.
        ("group-lasso", "unsupported_penalized_fit"),
    ] {
        let mut request = request(json!({"threads": [1]}));
        request.fit.optimizer = optimizer.parse().unwrap();
        let report = run(&request, &prepared(&fixture, 2));
        assert_eq!(report.status, ReportStatus::Refused);
        assert!(report.arms.is_empty());
        assert!(
            report.refusals.iter().any(|r| r.code == code),
            "{report:#?}"
        );
    }
}

#[test]
fn the_request_digest_is_the_canonical_hash() {
    let request = request(json!({}));
    assert_eq!(request.digest().unwrap(), canonical_hash(&request).unwrap());
}

#[test]
fn every_single_level_optimizer_reports_the_boundary_it_is_timed_at() {
    let fixture = fixture();
    for optimizer in [
        "rtr",
        "bfgs",
        "lbfgs",
        "rbfgs",
        "natural-gradient",
        "fisher",
        "euclidean",
        "joint-simultaneous",
    ] {
        let mut request = request(json!({"threads": [1], "budget": {"attempted_iterations": 4}}));
        request.fit.optimizer = optimizer.parse().unwrap();
        let report = run(&request, &prepared(&fixture, 2));
        let arm = &report.arms[0];
        assert_eq!(
            arm.status,
            ArmStatus::Completed,
            "{optimizer}: {:?} {:?}",
            arm.reason,
            report.refusals
        );
        assert!(arm.attempt_count.unwrap() >= 1, "{optimizer}");
        assert!(
            arm.attempts
                .as_ref()
                .unwrap()
                .iter()
                .all(|attempt| attempt.seconds >= 0.0 && attempt.seconds.is_finite()),
            "{optimizer}"
        );
    }
}

#[test]
fn the_one_thread_row_is_its_own_baseline() {
    let fixture = fixture();
    let request = request(json!({"threads": [1, 2], "repeats": 3}));
    let report = run(&request, &prepared(&fixture, 4));
    let summary = report.summary.unwrap();
    assert_eq!(summary.baseline_threads, Some(1));
    let one = &summary.per_threads[0];
    assert_eq!(one.speedup_vs_one_thread, Some(1.0));
    assert_eq!(one.parallel_efficiency, Some(1.0));
    let two = &summary.per_threads[1];
    let expected = one.median_attempt_seconds.unwrap() / two.median_attempt_seconds.unwrap();
    assert!((two.speedup_vs_one_thread.unwrap() - expected).abs() < 1e-12);
    assert!(
        (two.parallel_efficiency.unwrap() - expected / 2.0).abs() < 1e-12,
        "efficiency is speedup over threads"
    );
    // Raw times are kept for every attempt of every repeat.
    assert_eq!(report.arms.len(), 6);
    assert!(report
        .arms
        .iter()
        .all(|arm| arm.attempts.as_ref().unwrap().len() == 3));
}

fn direct_trace(fixture: &Fixture, initial_step: f64, budget: usize) -> mantra_fit::FitResult {
    let config = FitConfig {
        max_iterations: budget,
        initial_step,
        ..FitConfig::default()
    };
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &fixture.plan,
        &fixture.population,
        &fixture.policy,
        &config,
    )
    .unwrap()
}

#[test]
fn a_rejected_attempt_is_a_row_with_its_own_time_and_reason() {
    let fixture = fixture();
    // A first step of 10 is too long for the trust-region model: the first attempt is rejected.
    let request = request(json!({
        "threads": [1],
        "budget": {"attempted_iterations": 4},
        "fit": {"schema_version": "mantra.fit-stage-request/v1alpha1", "stage_id": "b",
                "optimizer": "rtr", "config": {"initial_step": 10.0}}
    }));
    let report = run(&request, &prepared(&fixture, 2));
    assert_eq!(report.status, ReportStatus::Completed, "{report:#?}");
    let attempts = report.arms[0].attempts.as_ref().unwrap();
    let direct = direct_trace(&fixture, 10.0, 4);
    assert_eq!(attempts.len(), direct.iterations.len());
    assert_eq!(attempts[0].status, "poor-model-agreement");
    assert_eq!(attempts[0].step, 0.0);
    assert!(
        attempts[0].seconds > 0.0,
        "a rejected attempt still did its work"
    );
    for (timed, traced) in attempts.iter().zip(&direct.iterations) {
        assert_eq!(
            timed.status,
            traced
                .rejection_reason
                .map_or("accepted", |reason| reason.name())
        );
    }
    // The configured iteration cap is replaced by the budget and both are recorded.
    let fit = report.fit.unwrap();
    assert_eq!(fit.attempted_iteration_budget, 4);
    assert_eq!(
        fit.configured_max_iterations,
        FitConfig::default().max_iterations
    );
}

#[test]
fn a_fit_that_converges_early_reports_the_attempts_it_made_and_why_it_stopped() {
    let fixture = fixture();
    let request = request(json!({"threads": [1, 2], "budget": {"attempted_iterations": 100}}));
    let report = run(&request, &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::Completed);
    let direct = direct_trace(&fixture, FitConfig::default().initial_step, 100);
    assert!(direct.converged && direct.iterations.len() < 100);
    for arm in &report.arms {
        assert_eq!(arm.stop_reason.as_deref(), Some("converged"));
        assert_eq!(arm.converged, Some(true));
        // Fewer attempts than the budget, none invented, none a trailing converged entry.
        let attempts = arm.attempts.as_ref().unwrap();
        assert!(attempts.len() < 100);
        assert_eq!(attempts.len(), direct.iterations.len());
        assert!(attempts.iter().all(|a| a.status != "already-converged"));
    }
}

#[test]
fn a_fit_that_starts_converged_has_no_attempt_to_time_and_no_comparison() {
    let fixture = fixture();
    let fitted = direct_trace(&fixture, FitConfig::default().initial_step, 100);
    let (_, _, plan) =
        mantra_fit::compile_fitted_plan(&fixture.package, &fitted, &fixture.population).unwrap();
    let at_optimum = Fixture { plan, ..fixture };
    let request = request(json!({"threads": [1], "budget": {"attempted_iterations": 3}}));
    let report = run(&request, &prepared(&at_optimum, 2));
    let arm = &report.arms[0];
    assert_eq!(arm.status, ArmStatus::Completed);
    // The loop's own zero-work "already converged" entry is not an attempt.
    assert_eq!(arm.attempt_count, Some(0));
    assert_eq!(arm.attempts.as_deref(), Some(&[][..]));
    assert_eq!(arm.stop_reason.as_deref(), Some("converged"));
    assert_eq!(report.status, ReportStatus::NoUsableComparison);
    assert_eq!(
        report.summary.unwrap().per_threads[0].median_attempt_seconds,
        None
    );
}

#[test]
fn a_relaxed_run_names_its_mode_and_the_tolerance_it_is_held_to() {
    let mut fixture = fixture();
    fixture.policy.execution.numerical_mode = mantra_types::NumericalMode::Relaxed;
    let request = request(json!({"threads": [1, 2]}));
    let report = run(&request, &prepared(&fixture, 4));
    assert_eq!(report.fit.as_ref().unwrap().numerical_mode, "relaxed");
    let agreement = report.summary.unwrap().agreement.unwrap();
    assert_eq!(agreement.numerical_mode, "relaxed");
    assert_eq!(
        agreement.declared_tolerance,
        Some(mantra_benchmark::summary::RELAXED_OBJECTIVE_RELATIVE_TOLERANCE)
    );
    assert!(agreement.within_contract);
}

#[test]
fn warm_up_policy_marks_the_discarded_attempt_and_keeps_its_raw_time() {
    let fixture = fixture();
    let request = request(json!({"threads": [1], "warmup": "discard_first_attempt"}));
    let report = run(&request, &prepared(&fixture, 2));
    let attempts = report.arms[0].attempts.as_ref().unwrap();
    assert!(attempts[0].excluded_from_summary && attempts[0].seconds > 0.0);
    assert!(attempts[1..].iter().all(|a| !a.excluded_from_summary));
    assert_eq!(report.schedule.unwrap().warmup, Warmup::DiscardFirstAttempt);
}

#[test]
fn a_recovery_objective_a_saddle_audit_and_structure_settings_are_each_refused_by_name() {
    let fixture = fixture();
    let refused_codes = |request: &FitBenchmarkRequest| -> Vec<String> {
        let report = run(request, &prepared(&fixture, 2));
        assert_eq!(report.status, ReportStatus::Refused);
        assert!(report.arms.is_empty(), "nothing is timed when refused");
        report.refusals.iter().map(|r| r.code.clone()).collect()
    };
    let mut objective = request(json!({"threads": [1]}));
    objective.fit.config.population_objective =
        serde_json::from_value(json!({"kind": "first_order_gaussian_continuous"})).unwrap();
    assert!(refused_codes(&objective).contains(&"unsupported_population_objective".to_string()));

    let mut audit = request(json!({"threads": [1]}));
    audit.fit.config.saddle_audit.policy = mantra_fit::SaddlePolicy::Audit;
    assert!(refused_codes(&audit).contains(&"unsupported_saddle_audit".to_string()));

    let mut settings = request(json!({"threads": [1]}));
    settings.fit.latent_structure.logdet_step = Some(1e-4);
    assert!(
        refused_codes(&settings).contains(&"latent_structure_settings_on_single_level".to_string())
    );
}

#[test]
fn discarding_the_first_attempt_marks_it_and_keeps_its_raw_time() {
    let fixture = fixture();
    let request = request(json!({
        "threads": [1], "warmup": "discard_first_attempt", "budget": {"attempted_iterations": 3}
    }));
    let report = run(&request, &prepared(&fixture, 2));
    let attempts = report.arms[0].attempts.as_ref().expect("a completed arm");
    assert!(attempts[0].excluded_from_summary);
    assert!(attempts[0].seconds > 0.0);
    assert!(attempts[1..].iter().all(|a| !a.excluded_from_summary));
}

#[test]
fn a_none_warmup_runs_the_arm_without_building_the_pool_first() {
    let fixture = fixture();
    let request = request(json!({"threads": [1, 2], "warmup": "none"}));
    let report = run(&request, &prepared(&fixture, 2));
    assert_eq!(report.status, ReportStatus::Completed, "{report:#?}");
    assert_eq!(report.arms.len(), 2);
}
