//! Paths of the benchmark (issue #86) the other test files leave out: the summary's reasons an
//! arm is not compared, refusals by name before timing, and the synthetic cohort's occasion,
//! segmented, held-Omega and record-state branches.

use mantra_benchmark::summary::summarize;
use mantra_benchmark::synthetic::{generate, GenerateInputs, SyntheticError};
use mantra_benchmark::timer::AttemptRecord;
use mantra_benchmark::*;
use mantra_engine::eval_counts::EvalCounts;
use mantra_engine::LatentStructure;
use mantra_types::NumericalMode;
use serde_json::json;

mod support;
use support::*;

// ---- the summary ---------------------------------------------------------------------------

/// A completed arm whose attempts took `seconds`, every attempt accepted.
fn arm(threads: usize, seconds: &[f64]) -> ArmRecord {
    ArmRecord {
        repeat: 0,
        threads,
        status: ArmStatus::Completed,
        reason: None,
        preparation_seconds: 0.0,
        setup_seconds: Some(0.1),
        finish_seconds: Some(0.1),
        fit_seconds: seconds.iter().sum(),
        attempts: Some(
            seconds
                .iter()
                .enumerate()
                .map(|(attempt, &seconds)| AttemptRecord {
                    attempt,
                    seconds,
                    status: "accepted".into(),
                    objective: 10.0 - attempt as f64,
                    gradient_norm: 1.0,
                    step: 0.5,
                    excluded_from_summary: false,
                })
                .collect(),
        ),
        attempt_count: Some(seconds.len()),
        attempts_before_failure: None,
        stop_reason: Some("budget".into()),
        converged: Some(false),
        objective: Some(8.0),
        objective_bits: Some(format!("{:016x}", 8.0_f64.to_bits())),
        estimates_digest: Some("digest-a".into()),
        subjects_total: 8,
        subjects_failed: Some(0),
        work: Some(EvalCounts {
            objective: 4,
            gradient: 2,
            ..EvalCounts::default()
        }),
        conditional_hessian_audit: None,
        diagnostics: Vec::new(),
    }
}

/// The two-thread row of a summary of `base` and `other`.
fn two_thread_row(base: &ArmRecord, other: &ArmRecord, mode: NumericalMode) -> ThreadSummary {
    let summary = summarize(&[base.clone(), other.clone()], &[1, 2], 1, mode);
    summary.per_threads[1].clone()
}

fn reason(row: &ThreadSummary) -> &str {
    match &row.comparability {
        Comparability::NotComparable { reason } => reason,
        Comparability::Comparable => panic!("expected a reason, found Comparable: {row:?}"),
    }
}

#[test]
fn an_identical_two_thread_arm_is_compared_and_its_speedup_is_the_ratio_of_medians() {
    let base = arm(1, &[2.0, 2.0]);
    let row = two_thread_row(&base, &arm(2, &[1.0, 1.0]), NumericalMode::Strict);
    assert_eq!(row.comparability, Comparability::Comparable);
    assert_eq!(row.speedup_vs_one_thread, Some(2.0));
    assert_eq!(row.parallel_efficiency, Some(1.0));
}

#[test]
fn a_different_attempt_count_is_named_with_both_counts_and_gives_no_speedup() {
    let base = arm(1, &[2.0, 2.0]);
    let row = two_thread_row(&base, &arm(2, &[1.0, 1.0, 1.0]), NumericalMode::Strict);
    assert_eq!(reason(&row), "3 attempts against the one-thread arm's 2");
    assert_eq!(row.speedup_vs_one_thread, None);
    assert_eq!(row.parallel_efficiency, None);
    // The arm is still usable: its own times are summarized, only the comparison is withheld.
    assert_eq!(row.repeats_usable, 1);
    assert_eq!(row.median_attempt_seconds, Some(1.0));
}

#[test]
fn a_different_attempt_outcome_is_named_in_either_mode() {
    let base = arm(1, &[2.0, 2.0]);
    let mut other = arm(2, &[1.0, 1.0]);
    other.attempts.as_mut().unwrap()[1].status = "trial_rejected".into();
    for mode in [NumericalMode::Strict, NumericalMode::Relaxed] {
        let row = two_thread_row(&base, &other, mode);
        assert_eq!(
            reason(&row),
            "the attempts' outcomes differ from the one-thread arm's"
        );
        assert_eq!(row.speedup_vs_one_thread, None);
    }
}

#[test]
fn different_work_is_not_comparable_in_strict_mode_only() {
    let base = arm(1, &[2.0, 2.0]);
    let mut other = arm(2, &[1.0, 1.0]);
    other.work.as_mut().unwrap().objective += 1;
    let strict = two_thread_row(&base, &other, NumericalMode::Strict);
    assert_eq!(
        reason(&strict),
        "the evaluation counts of the attempts differ"
    );
    assert_eq!(strict.speedup_vs_one_thread, None);
    let relaxed = two_thread_row(&base, &other, NumericalMode::Relaxed);
    assert_eq!(relaxed.comparability, Comparability::Comparable);
    assert_eq!(relaxed.speedup_vs_one_thread, Some(2.0));
}

#[test]
fn a_different_objective_or_estimate_breaks_strict_mode_and_its_agreement() {
    let base = arm(1, &[2.0, 2.0]);
    let strict_reason =
        "strict mode promises bitwise agreement and the objective or estimates differ";
    let mut bits = arm(2, &[1.0, 1.0]);
    bits.objective = Some(8.0 + 1e-12);
    bits.objective_bits = Some(format!("{:016x}", (8.0_f64 + 1e-12).to_bits()));
    let mut digest = arm(2, &[1.0, 1.0]);
    digest.estimates_digest = Some("digest-b".into());
    for other in [&bits, &digest] {
        let summary = summarize(
            &[base.clone(), other.clone()],
            &[1, 2],
            1,
            NumericalMode::Strict,
        );
        assert_eq!(reason(&summary.per_threads[1]), strict_reason);
        assert_eq!(summary.per_threads[1].speedup_vs_one_thread, None);
        let agreement = summary.agreement.unwrap();
        assert!(!agreement.bitwise_identical_objective_and_estimates);
        assert!(!agreement.within_contract);
    }
    // A relaxed run is held to its declared tolerance, which a 1e-12 relative change meets.
    let relaxed = summarize(&[base, bits], &[1, 2], 1, NumericalMode::Relaxed);
    assert_eq!(
        relaxed.per_threads[1].comparability,
        Comparability::Comparable
    );
    let agreement = relaxed.agreement.unwrap();
    assert!(!agreement.bitwise_identical_objective_and_estimates);
    assert!(agreement.within_contract);
}

#[test]
fn without_a_usable_one_thread_arm_no_row_is_compared() {
    let mut base = arm(1, &[2.0, 2.0]);
    base.status = ArmStatus::Failed;
    base.attempts = None;
    base.attempt_count = None;
    let summary = summarize(
        &[base, arm(2, &[1.0, 1.0])],
        &[1, 2],
        1,
        NumericalMode::Strict,
    );
    assert_eq!(summary.baseline_threads, None);
    assert_eq!(
        reason(&summary.per_threads[0]),
        "no usable repeat at this thread count"
    );
    assert_eq!(
        reason(&summary.per_threads[1]),
        "no usable one-thread arm to compare with"
    );
    // The two-thread arm's own times are still summarized.
    assert_eq!(summary.per_threads[1].median_attempt_seconds, Some(1.0));
    assert!(summary
        .per_threads
        .iter()
        .all(|row| row.speedup_vs_one_thread.is_none()));
}

// ---- refusals before timing ----------------------------------------------------------------

#[test]
fn a_latent_start_is_refused_by_name_before_timing() {
    let fixture = fixture();
    let mut request = request(json!({"threads": [1]}));
    request.fit.config.latent_start =
        Some(std::sync::Arc::new(mantra_fit::pipeline::LatentStart {
            modes: Vec::new(),
        }));
    let report = run(&request, &prepared(&fixture, 2));
    assert_eq!(report.status, ReportStatus::Refused);
    assert!(report.arms.is_empty() && report.summary.is_none());
    let codes: Vec<&str> = report.refusals.iter().map(|r| r.code.as_str()).collect();
    assert_eq!(codes, ["unsupported_latent_start"]);
}

#[test]
fn an_occasion_setting_on_a_group_plan_is_refused_naming_the_group_structure() {
    let fixture = fixture_with(
        &std::fs::read(format!(
            "{ROOT_FIXTURES}/one_compartment_iv_bolus_group_only.model.json"
        ))
        .unwrap(),
        &format!("{ROOT_FIXTURES}/one_compartment_iv_bolus_group_iov.events.json"),
    );
    let mut request = request(json!({"threads": [1]}));
    request.fit.optimizer = "rtr".parse().unwrap();
    request.fit.latent_structure.occasion_logdet = Some(mantra_fit::OccasionLogdet::Exact);
    let report = run(&request, &prepared(&fixture, 2));
    assert_eq!(report.status, ReportStatus::Refused);
    assert!(report.arms.is_empty());
    assert_eq!(report.refusals.len(), 1, "{:?}", report.refusals);
    assert_eq!(report.refusals[0].code, "unsupported_for_structure");
    assert!(
        report.refusals[0]
            .message
            .starts_with("rtr cannot fit a group plan"),
        "{}",
        report.refusals[0].message
    );
}

// ---- the synthetic cohort ------------------------------------------------------------------

fn spec(extra: serde_json::Value) -> SyntheticSpec {
    let mut document = json!({"subjects": 8, "random_effects": true, "residual_noise": true});
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    serde_json::from_value(document).unwrap()
}

fn inputs<'a>(
    fixture: &'a Fixture,
    spec: &'a SyntheticSpec,
    structure: LatentStructure,
) -> GenerateInputs<'a> {
    GenerateInputs {
        spec,
        seed: 11,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure,
    }
}

fn refusal_code(error: SyntheticError) -> String {
    match error {
        SyntheticError::Refused(refusal) => refusal.code,
        SyntheticError::SimulationFailed(record) => {
            panic!("expected a refusal, found failed tasks: {record:?}")
        }
    }
}

#[test]
fn a_group_level_plan_is_refused_by_prepare_with_no_data_and_no_check() {
    let fixture = fixture();
    let spec = spec(json!({}));
    let request = request(json!({}));
    let refused = prepare_synthetic(SyntheticSource {
        request: &request,
        spec: &spec,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::GroupChain,
        objective: "LaplaceContinuous",
        objective_supported: true,
    })
    .err()
    .expect("a group-level plan is refused");
    let codes: Vec<&str> = refused.refusals.iter().map(|r| r.code.as_str()).collect();
    assert_eq!(codes, ["synthetic_group_level_not_supported"]);
    // Nothing was generated, so no cohort and no check ride with the refusal.
    assert!(refused.preflight.is_none());
    assert!(refused.data.is_none());
}

#[test]
fn a_segmented_occasion_plan_is_never_simulated() {
    let fixture = fixture();
    let spec = spec(json!({}));
    let error = generate(inputs(&fixture, &spec, LatentStructure::SegmentedOccasion))
        .err()
        .expect("a segmented plan is refused");
    assert_eq!(refusal_code(error), "segmented_occasion");
}

#[test]
fn a_perturbation_of_a_plan_with_a_held_omega_cell_is_refused_by_name() {
    // Holding ETA_KA's variance leaves Omega not dense: its free coordinates have no declared
    // perturbation scale, so the start is refused rather than silently left unperturbed there.
    let fixture = fixture();
    let held = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::RandomEffectGroup {
            block: mantra_types::SemanticId("IIV".into()),
            effects: vec![mantra_types::SemanticId("ETA_KA".into())],
        },
    ]);
    let resolved = mantra_model::held::resolve_held_parameters(&fixture.plan.model, &held).unwrap();
    let plan = fixture.plan.with_held_parameters(&resolved).unwrap();
    let spec =
        spec(json!({"start": {"source": "perturbation", "seed": 3, "magnitudes": {"fixed": 0.1}}}));
    let error = generate(GenerateInputs {
        truth_plan: &plan,
        ..inputs(&fixture, &spec, LatentStructure::SingleLevel)
    })
    .err()
    .expect("the perturbation is refused");
    match error {
        SyntheticError::Refused(refusal) => {
            assert_eq!(refusal.code, "start_perturbation_unsupported_blocks");
            assert!(
                refusal.message.contains("fitted coordinates"),
                "{}",
                refusal.message
            );
        }
        SyntheticError::SimulationFailed(record) => panic!("{record:?}"),
    }
}

#[test]
fn an_occasion_plan_is_simulated_by_the_occasion_aware_simulator() {
    let fixture = fixture_with(
        &std::fs::read(format!(
            "{ROOT_FIXTURES}/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap(),
        &format!("{ROOT_FIXTURES}/one_compartment_oral_iov.events.json"),
    );
    let spec = spec(json!({"subjects": 5}));
    let synthetic = generate(inputs(&fixture, &spec, LatentStructure::Occasion))
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert_eq!(synthetic.record.template_subjects, 3);
    assert_eq!(synthetic.record.subjects_generated, 5);
    assert_eq!(synthetic.population.subjects.len(), 5);
    assert_eq!(synthetic.record.simulation.tasks, 5);
    assert_eq!(synthetic.record.simulation.failed, 0);
    // The same seed gives the same cohort; another seed another.
    let again = generate(inputs(&fixture, &spec, LatentStructure::Occasion)).unwrap();
    assert_eq!(
        again.record.cohort_fingerprint,
        synthetic.record.cohort_fingerprint
    );
    let other = generate(GenerateInputs {
        seed: 12,
        ..inputs(&fixture, &spec, LatentStructure::Occasion)
    })
    .unwrap();
    assert_ne!(
        other.record.cohort_fingerprint,
        synthetic.record.cohort_fingerprint
    );
}

#[test]
fn censored_and_missing_template_records_keep_their_states_in_the_cohort() {
    let mut events: serde_json::Value =
        serde_json::from_slice(&std::fs::read(EVENTS).unwrap()).unwrap();
    for record in events["records"].as_array_mut().unwrap() {
        if record["subject"] == "simple-01" && record["source_row"] == 1 {
            *record = json!({"subject": "simple-01", "time": record["time"], "order": null,
                             "source_row": 1, "kind": "censored_observation", "lloq": 100.0});
        } else if record["subject"] == "simple-01" && record["source_row"] == 2 {
            *record = json!({"subject": "simple-01", "time": record["time"], "order": null,
                             "source_row": 2, "kind": "missing_observation"});
        }
    }
    let fixture = fixture();
    let template = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let spec = spec(json!({"subjects": 8}));
    let synthetic = generate(GenerateInputs {
        template: &template,
        ..inputs(&fixture, &spec, LatentStructure::SingleLevel)
    })
    .unwrap_or_else(|error| panic!("{error:?}"));
    // A limit no simulated concentration reaches keeps the record censored; the missing record
    // stays missing; neither is merged into the observed count or dropped.
    let states: Vec<(&str, usize)> = synthetic
        .record
        .record_states
        .iter()
        .map(|(state, count)| (state.as_str(), *count))
        .collect();
    assert_eq!(states, [("censored", 1), ("missing", 1), ("observed", 62)]);
}
