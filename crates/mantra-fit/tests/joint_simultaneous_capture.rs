//! `joint-simultaneous` captures a failing subject as the other optimizers do (issue #490).

use mantra_data::{compile_events, load_event_document};
use mantra_engine::evaluate_population;
use mantra_fit::joint_simultaneous::{
    fit_joint_simultaneous_experimental, EtaInitialization, JointSimultaneousConfig,
    JointSimultaneousResult, JointStepControl, LogDetCurvature, PerSubjectSafeguard,
    SimultaneousMerit, TrustRegionMetric,
};
use mantra_fit::FitConfig;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/error-handling/fixtures"
);

fn plan() -> ExecutableModelPlan {
    let bytes = std::fs::read(format!("{FIXTURES}/oral_1eta_lognormal.model.json")).unwrap();
    load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(file: &str) -> mantra_data::SegmentedPopulation {
    let bytes = std::fs::read(format!("{FIXTURES}/{file}")).unwrap();
    compile_events(&load_event_document(&bytes).unwrap().document.records).unwrap()
}

fn policy(capture: bool, retry: bool, threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: capture,
        retry_captured_subjects: retry,
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

/// What `mantra fit --optimizer joint-simultaneous` runs, from the given start.
fn config(eta_initialization: EtaInitialization) -> JointSimultaneousConfig {
    JointSimultaneousConfig {
        fit: FitConfig {
            max_iterations: 6,
            ..FitConfig::default()
        },
        merit: SimultaneousMerit::LaplaceAtCurrentEta,
        eta_initialization,
        logdet_curvature: LogDetCurvature::Secant,
        step_control: JointStepControl::TrustRegion,
        trust_region_metric: TrustRegionMetric::BlockJacobi,
        per_subject_safeguard: PerSubjectSafeguard::Enabled,
    }
}

fn fit(
    file: &str,
    policy: &RuntimePolicy,
    start: EtaInitialization,
) -> Result<JointSimultaneousResult> {
    fit_joint_simultaneous_experimental(&plan(), &population(file), policy, &config(start))
}

const MIXED: &str = "mixed_population.events.json";

/// The failed subject is in the inventory and the denominator, has no state, and the objective is
/// the one of the subjects the estimates were fitted to: scoring it from a zero state, as before,
/// ended the fit.
#[test]
fn a_failing_subject_is_captured_and_the_rest_are_fitted() {
    let all = population(MIXED);
    for retry in [true, false] {
        for start in [EtaInitialization::ConditionalModes, EtaInitialization::Zero] {
            let policy = policy(true, retry, 1);
            let result = fit(MIXED, &policy, start).unwrap();
            let evaluation = &result.fit.population_evaluation;
            let failed: Vec<&str> = evaluation
                .failures
                .iter()
                .map(|f| f.subject.0.as_str())
                .collect();
            assert_eq!(failed, ["subject-2"]);
            assert_eq!(evaluation.total_subjects, all.subjects.len());
            assert_eq!(result.etas.len(), all.subjects.len() - 1);
            assert!(result.etas.iter().all(|(s, _)| s.0 != "subject-2"));
            assert!(result.boundary_diagnostics.iter().any(|line| line
                .contains("left out of the whole fit")
                && line.contains("subject-2")));

            let kept = all.filter_subjects(|s| s.subject.0 != "subject-2");
            let alone =
                fit_joint_simultaneous_experimental(&plan(), &kept, &policy, &config(start))
                    .unwrap();
            assert_eq!(
                result.marginal_objective_at_reconverged_modes.to_bits(),
                alone.marginal_objective_at_reconverged_modes.to_bits(),
                "the capture fits what a fit of the other subjects alone fits"
            );
        }
    }
}

/// Without the capture the error names the subject, and a population of nothing but failures is
/// refused by the count, with each named.
#[test]
fn an_error_that_ends_the_fit_names_the_subject() {
    for start in [EtaInitialization::ConditionalModes, EtaInitialization::Zero] {
        let error = fit(MIXED, &policy(false, true, 1), start)
            .unwrap_err()
            .to_string();
        assert!(error.contains("subject-2"), "{error}");
    }
    let file = "all_adversarial_population.events.json";
    let policy = policy(true, true, 1);
    assert_eq!(
        evaluate_population(&plan(), &population(file), &policy)
            .unwrap()
            .evaluated_subjects,
        0
    );
    let error = fit(file, &policy, EtaInitialization::ConditionalModes)
        .unwrap_err()
        .to_string();
    assert!(error.contains("only 0 subjects"), "{error}");
    assert!(error.contains("subject-"), "{error}");
}

#[test]
fn a_captured_fit_is_the_same_at_any_thread_count() {
    let at = |threads| {
        let mut result = fit(
            MIXED,
            &policy(true, true, threads),
            EtaInitialization::ConditionalModes,
        )
        .unwrap();
        result.fit.execution = None;
        serde_json::to_string(&(
            &result.model,
            &result.etas,
            &result.iterations,
            &result.fit.population_evaluation,
        ))
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}
