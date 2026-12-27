//! Issue #312: a record whose residual variance is zero has no likelihood to score. A
//! proportional error at a zero prediction (a sample inside an absorption lag) is refused by name
//! on every path that scores it, never read against a floor; and the declared exclusion decides
//! its set once, at the starting point, and refuses a record that reaches zero variance later.
//!
//! The fixture is three subjects of FeRx's `oral_with_lagtime` (`validation/ferx`): a
//! proportional error, an absorption lag of 0.5 h at `eta = 0`, and samples at 0.25 h and 0.5 h,
//! whose predictions are exactly zero there. Under the old `1e-24` floor the Laplace objective of
//! the full case was 1.9e24.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::zero_variance::{
    apply_recorded_exclusion, exclude_zero_variance_records, zero_variance_records,
    ZERO_RESIDUAL_VARIANCE, ZERO_RESIDUAL_VARIANCE_EXCLUSION_REASON,
};
use mantra_engine::{
    conditional_nll_gradient_hessian, evaluate_population, simulate_subject, SubjectErrorKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::Value;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_lag_proportional.model.json"
);
const EVENTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_lag_proportional.events.json"
);

/// The fixture's plan with the population lag time set to `lag`.
fn plan(lag: f64) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "TVLAGTIME" {
            parameter["value"] = lag.into();
        }
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(EVENTS).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// Each subject's source rows at zero variance under `plan` at `eta = 0`.
fn zero_rows(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Vec<(String, usize)> {
    let eta = vec![0.0; plan.eta_dimension()];
    let mut rows = Vec::new();
    for subject in &population.subjects {
        let predictions = simulate_subject(
            plan,
            subject,
            &eta,
            RuntimePolicy::default().generic_ode_solver,
        )
        .unwrap();
        let found = zero_variance_records(&predictions, |p| {
            Ok(std::borrow::Cow::Borrowed(
                plan.endpoint_residual(p.endpoint),
            ))
        })
        .unwrap();
        rows.extend(found.into_iter().map(|r| (r.subject, r.source_row)));
    }
    rows
}

#[test]
fn laplace_refuses_every_zero_variance_row_by_name() {
    let plan = plan(0.5);
    let population = population();
    let expected = zero_rows(&plan, &population);
    // Every subject has its 0.25 h and 0.5 h samples at zero prediction.
    assert_eq!(expected.len(), 6, "{expected:?}");
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
    assert!(
        evaluation.objective.is_none(),
        "a floored objective is a value: {:?}",
        evaluation.objective
    );
    assert_eq!(evaluation.failures.len(), 3);
    for failure in &evaluation.failures {
        assert_eq!(failure.error_kind, SubjectErrorKind::ZeroResidualVariance);
        assert!(
            failure.message.contains(ZERO_RESIDUAL_VARIANCE),
            "{}",
            failure.message
        );
        // Every zero-variance row of the subject is named, not only the first a loop met.
        for (subject, row) in &expected {
            if *subject == failure.subject.0 {
                assert!(
                    failure.message.contains(&format!("row {row} ")),
                    "row {row} not named: {}",
                    failure.message
                );
            }
        }
        for remedy in ["combined", "censored", "--exclude-zero-variance-records"] {
            assert!(failure.message.contains(remedy), "{}", failure.message);
        }
    }
}

#[test]
fn the_conditional_objectives_derivatives_refuse_rather_than_floor() {
    let plan = plan(0.5);
    let population = population();
    let error = conditional_nll_gradient_hessian(
        &plan,
        &population.subjects[0],
        &[0.0, 0.0],
        RuntimePolicy::default().generic_ode_solver,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains(ZERO_RESIDUAL_VARIANCE),
        "{error}"
    );
}

#[test]
fn the_declared_exclusion_excludes_the_start_points_set_and_keeps_states_distinct() {
    let plan = plan(0.5);
    let population = population();
    let expected = zero_rows(&plan, &population);
    let solver = RuntimePolicy::default().generic_ode_solver;
    let (excluded, record) = exclude_zero_variance_records(&plan, &population, solver).unwrap();
    let named: Vec<(String, usize)> = record
        .excluded
        .iter()
        .map(|r| (r.subject.clone(), r.source_row))
        .collect();
    assert_eq!(named, expected);
    for subject in &excluded.subjects {
        for event in &subject.events {
            let listed = expected
                .iter()
                .any(|(s, row)| *s == subject.subject.0 && *row == event.source_row);
            match &event.event {
                EventKind::ExcludedObservation { reason, value } => {
                    assert!(listed);
                    assert_eq!(reason, ZERO_RESIDUAL_VARIANCE_EXCLUSION_REASON);
                    assert!(value.is_some(), "the observed value is kept");
                }
                _ => assert!(!listed),
            }
        }
    }
    assert_eq!(record.record_states["excluded"], expected.len());
    assert_eq!(record.record_states["missing"], 0);
    assert_eq!(record.record_states["censored"], 0);
    let observed_before = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .filter(|e| matches!(e.event, EventKind::Observation { .. }))
        .count();
    assert_eq!(
        record.record_states["observed"],
        observed_before - expected.len()
    );

    // The excluded population evaluates, and applying the recorded set gives the same data.
    let evaluation = evaluate_population(&plan, &excluded, &RuntimePolicy::default()).unwrap();
    assert!(evaluation.objective.is_some_and(f64::is_finite));
    assert!(evaluation.objective.unwrap() < 1e6);
    let replayed = apply_recorded_exclusion(&plan, &population, &record).unwrap();
    assert_eq!(replayed, excluded);
}

/// The plausible wrong fix is a skip at each evaluation: the data would then change with the
/// parameters. The set is decided at the start, so a record that reaches zero variance at another
/// point is still refused by name.
#[test]
fn a_record_that_reaches_zero_variance_after_the_start_is_still_refused() {
    let start = plan(0.5);
    let population = population();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let (excluded, _) = exclude_zero_variance_records(&start, &population, solver).unwrap();
    // A longer lag puts the 0.75 h samples inside it too.
    let later = plan(0.8);
    let at_start = zero_rows(&start, &population);
    let reached: Vec<_> = zero_rows(&later, &population)
        .into_iter()
        .filter(|row| !at_start.contains(row))
        .collect();
    assert!(!reached.is_empty());
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let evaluation = evaluate_population(&later, &excluded, &policy).unwrap();
    assert!(evaluation.objective.is_none());
    for (subject, row) in &reached {
        let failure = evaluation
            .failures
            .iter()
            .find(|f| f.subject.0 == *subject)
            .unwrap_or_else(|| panic!("subject {subject} was not refused"));
        assert_eq!(failure.error_kind, SubjectErrorKind::ZeroResidualVariance);
        assert!(
            failure.message.contains(&format!("row {row} ")),
            "{}",
            failure.message
        );
    }
}

#[test]
fn a_censored_record_at_zero_variance_is_refused_not_excluded() {
    let plan = plan(0.5);
    let mut document: Value = serde_json::from_slice(&std::fs::read(EVENTS).unwrap()).unwrap();
    let record = &mut document["records"][1];
    assert_eq!(record["source_row"], 1);
    record["kind"] = "censored_observation".into();
    record["lloq"] = 0.01.into();
    record.as_object_mut().unwrap().remove("value");
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let error = exclude_zero_variance_records(
        &plan,
        &population,
        RuntimePolicy::default().generic_ode_solver,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("observed records only"),
        "{error}"
    );
}

/// The refusal is for a record with no density: at a finite prediction, a variance of exactly
/// zero or one that is not finite. A tiny positive variance, as at an extreme quadrature node or a trial point far out in
/// eta, is the model's own number and is scored, however large its term.
#[test]
fn a_tiny_positive_variance_is_scored_and_zero_is_refused() {
    let proportional = mantra_model::ResidualError::Proportional { sigma_prop: 0.1 };
    assert_eq!(proportional.scorable_variance(0.0, None), None);
    // A failed (non-finite) prediction is not this refusal's: it is reported where it always was.
    assert!(proportional.scorable_variance(f64::NAN, None).is_some());
    let tiny = proportional.scorable_variance(4e-14, None).unwrap();
    assert!(tiny > 0.0 && tiny < 1e-24, "{tiny}");
    let additive = mantra_model::ResidualError::Additive { sigma_add: 0.0 };
    assert_eq!(additive.scorable_variance(5.0, None), None);
}

const IV_BOLUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/posterior_sbc/fixtures/iv_bolus.model.json"
);

/// One subject of the calibration study's IV bolus (proportional error, CL 4, V 20), 100 mg at
/// time zero and samples at 1 h and 12 h valued `values`.
fn iv_bolus(values: [f64; 2]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&std::fs::read(IV_BOLUS).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut records = vec![serde_json::json!({"subject": "s1", "time": 0.0, "order": 0,
        "source_row": 0, "kind": "dose", "administration": "iv", "amount": 100.0})];
    for (row, (time, value)) in [1.0, 12.0].into_iter().zip(values).enumerate() {
        records.push(
            serde_json::json!({"subject": "s1", "time": time, "order": null,
            "source_row": row + 1, "kind": "observation", "value": value}),
        );
    }
    let document = serde_json::json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (plan, compile_event_document(&loaded.document).unwrap())
}

/// Issue #304, gate GB: the posterior samplers read a zero-variance refusal as a density of zero
/// where every refused record is an observation many of its own standard deviations from its
/// prediction: far in the tail, where a prediction near `1e-208` squares the proportional standard
/// deviation to zero, further out where the prediction itself rounds to zero, and at a zero
/// prediction inside a lag. With the observation at its prediction it stays the refusal; and the
/// refusal itself is unchanged.
#[test]
fn a_zero_variance_refusal_is_a_density_of_zero_only_where_the_observation_is_outside_it() {
    use mantra_engine::zero_variance::{is_zero_density, observation_nll_at_eta_or_zero_density};
    use mantra_engine::{observation_nll_at_eta, simulate_subject_predictions};
    let solver = RuntimePolicy::default().generic_ode_solver;
    // CL_i = 4 e^5.3, so k t = 480 at 12 h: a prediction near 1e-208, its variance zero.
    let tail = [5.3, 0.0];
    let (bolus, population) = iv_bolus([4.0, 0.5]);
    let subject = &population.subjects[0];
    let error = observation_nll_at_eta(&bolus, subject, &tail, solver).unwrap_err();
    assert!(
        error.to_string().contains(ZERO_RESIDUAL_VARIANCE),
        "{error}"
    );
    assert!(is_zero_density(&bolus, subject, &tail, solver, &error));
    assert_eq!(
        observation_nll_at_eta_or_zero_density(&bolus, subject, &tail, solver).unwrap(),
        f64::INFINITY
    );
    // Further out, k t = 4800 and the prediction itself rounds to zero.
    let further = [8.0, 0.0];
    let predictions = simulate_subject_predictions(&bolus, subject, &further, solver).unwrap();
    assert_eq!(
        predictions
            .iter()
            .find(|p| p.time == 12.0)
            .unwrap()
            .prediction,
        0.0
    );
    let error = observation_nll_at_eta(&bolus, subject, &further, solver).unwrap_err();
    assert!(is_zero_density(&bolus, subject, &further, solver, &error));
    // Where the term exists, the two are the same number.
    let centre = [0.0, 0.0];
    assert_eq!(
        observation_nll_at_eta_or_zero_density(&bolus, subject, &centre, solver).unwrap(),
        observation_nll_at_eta(&bolus, subject, &centre, solver).unwrap()
    );
    // The observation at its own prediction: the density there is not zero.
    let predictions = simulate_subject_predictions(&bolus, subject, &tail, solver).unwrap();
    let at_12 = predictions
        .iter()
        .find(|p| p.time == 12.0)
        .unwrap()
        .prediction;
    assert!(at_12 > 0.0 && at_12 < 1e-200, "{at_12}");
    let (bolus, population) = iv_bolus([4.0, at_12]);
    let subject = &population.subjects[0];
    let error = observation_nll_at_eta(&bolus, subject, &tail, solver).unwrap_err();
    assert!(!is_zero_density(&bolus, subject, &tail, solver, &error));
    assert!(observation_nll_at_eta_or_zero_density(&bolus, subject, &tail, solver).is_err());
    // An observation of 0 at a prediction that rounds to 0: a point mass it lies on, a failure.
    let (bolus, population) = iv_bolus([4.0, 0.0]);
    let subject = &population.subjects[0];
    let error = observation_nll_at_eta(&bolus, subject, &further, solver).unwrap_err();
    assert!(!is_zero_density(&bolus, subject, &further, solver, &error));
    // Samples of 0.001 inside a lag, at a zero prediction: zero density.
    let lagged = plan(0.5);
    let population = self::population();
    let subject = &population.subjects[0];
    let eta = vec![0.0; lagged.eta_dimension()];
    let error = observation_nll_at_eta(&lagged, subject, &eta, solver).unwrap_err();
    assert!(
        error.to_string().contains(ZERO_RESIDUAL_VARIANCE),
        "{error}"
    );
    assert!(is_zero_density(&lagged, subject, &eta, solver, &error));
    // Any other failure is never a zero density.
    let other = mantra_types::MantraError::Numerical("an ODE failed".into());
    assert!(!is_zero_density(&lagged, subject, &eta, solver, &other));
}
