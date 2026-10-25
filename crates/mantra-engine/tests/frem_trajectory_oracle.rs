//! Longitudinal FREM (issue #212, Stage 2) against the independent linear-Gaussian oracle: a
//! random intercept/slope trajectory measured with error, jointly with a response that depends on
//! it. The model is linear in `(eta, b)`, so `LaplaceContinuous` is the joint likelihood exactly and
//! the conditional mode and inverse Hessian are the posterior mean and covariance; the oracle forms
//! them from the stacked Gaussian and a sweep, never a Laplace step. The fixture has irregular
//! times, equal repeats at one time and at several, named missing measurements, a subject with
//! measurements only, one with responses only, and one with nothing observed.

use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::{eta_posterior_covariance, evaluate_population, PredictionRecordState};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::frem_trajectory::{
    reference_trajectory_posterior, reference_trajectory_subject_loglik, ReferenceTrajectoryModel,
    ReferenceTrajectorySubject,
};

const MODEL: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");

fn plan() -> ExecutableModelPlan {
    load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn oracle_model() -> ReferenceTrajectoryModel {
    ReferenceTrajectoryModel {
        intercept: 3.2,
        slope: 0.05,
        response_mean: 1.0,
        coupling: 0.4,
        omega: [
            [0.09, 0.03, 0.002],
            [0.03, 0.16, -0.004],
            [0.002, -0.004, 0.0009],
        ],
        measurement_variance: 0.01,
        residual_variance: 0.04,
    }
}

type Records = (Vec<(f64, Option<f64>)>, Vec<(f64, Option<f64>)>);

/// The subject's measurement and response records from the event document itself, read without
/// the engine's lowering.
fn document_records(subject: &str) -> Records {
    let document = load_event_document(EVENTS).unwrap().document;
    let mut measurements = Vec::new();
    let mut responses = Vec::new();
    for record in document.records.iter().filter(|r| r.subject.0 == subject) {
        match &record.event {
            EventKind::CovariateMeasurement { value, .. } => {
                measurements.push((record.time, *value))
            }
            EventKind::Observation { value } => responses.push((record.time, Some(*value))),
            EventKind::MissingObservation => responses.push((record.time, None)),
            other => panic!("unexpected record {other:?}"),
        }
    }
    (measurements, responses)
}

fn population() -> Vec<SubjectEvents> {
    let document = load_event_document(EVENTS).unwrap().document;
    compile_event_document(&document).unwrap().subjects
}

#[test]
fn the_joint_likelihood_is_the_oracle_s_for_every_record_pattern() {
    let plan = plan();
    let document = load_event_document(EVENTS).unwrap().document;
    let population_records = compile_event_document(&document).unwrap();
    let evaluation =
        evaluate_population(&plan, &population_records, &RuntimePolicy::default()).unwrap();
    assert_eq!(evaluation.subjects.len(), 4);
    for subject in &evaluation.subjects {
        let (measurements, responses) = document_records(&subject.subject.0);
        let oracle = reference_trajectory_subject_loglik(
            &ReferenceTrajectorySubject {
                measurements: &measurements,
                responses: &responses,
            },
            &oracle_model(),
        );
        // A subject with nothing observed contributes exactly nothing.
        let error = (subject.laplace_nll + oracle).abs();
        assert!(
            error < 1e-10 * (1.0 + oracle.abs()),
            "{}: Laplace {} oracle {} (error {error:e})",
            subject.subject.0,
            subject.laplace_nll,
            -oracle
        );
    }
}

#[test]
fn the_conditional_mode_and_curvature_are_the_oracle_posterior() {
    let plan = plan();
    let evaluation = evaluate_population(
        &plan,
        &compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap(),
        &RuntimePolicy::default(),
    )
    .unwrap();
    for (subject, events) in evaluation.subjects.iter().zip(population()) {
        let (measurements, responses) = document_records(&subject.subject.0);
        let (mean, covariance) = reference_trajectory_posterior(
            &ReferenceTrajectorySubject {
                measurements: &measurements,
                responses: &responses,
            },
            &oracle_model(),
        );
        for (got, want) in subject.eta.iter().zip(mean) {
            assert!(
                (got - want).abs() < 1e-8,
                "{} mode {got} {want}",
                subject.subject.0
            );
        }
        let posterior = eta_posterior_covariance(
            &plan,
            &events,
            &subject.eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let scale = (covariance[i][i] * covariance[j][j]).sqrt();
                assert!(
                    (posterior[i][j] - covariance[i][j]).abs() < 1e-9 * scale,
                    "{} posterior covariance {i}{j}: {} {}",
                    subject.subject.0,
                    posterior[i][j],
                    covariance[i][j]
                );
            }
        }
    }
}

#[test]
fn each_measurement_record_scores_once_on_the_trajectory_endpoint() {
    let plan = plan();
    let evaluation = evaluate_population(
        &plan,
        &compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap(),
        &RuntimePolicy::default(),
    )
    .unwrap();
    let s1 = &evaluation.subjects[0];
    let measurement_endpoint = plan.frem_trajectory("WT").unwrap().endpoint;
    let measured: Vec<(usize, PredictionRecordState)> = s1
        .predictions
        .iter()
        .filter(|p| p.endpoint == measurement_endpoint)
        .map(|p| (p.source_row, p.record_state))
        .collect();
    // Four measured values, two of them equal repeats at t = 7, and one named missing one.
    use PredictionRecordState::{Missing, Observed};
    assert_eq!(
        measured,
        vec![
            (0, Observed),
            (1, Observed),
            (3, Missing),
            (6, Observed),
            (7, Observed)
        ]
    );
}

#[test]
fn measurements_are_checked_against_their_trajectory_and_declarations() {
    use mantra_engine::covariates::bind_series_backed_covariates;
    let mut events: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    let evaluate = |events: &serde_json::Value| -> String {
        let document = load_event_document(&serde_json::to_vec(events).unwrap())
            .unwrap()
            .document;
        let population = compile_event_document(&document).unwrap();
        bind_series_backed_covariates(plan(), &population.declarations)
            .and_then(|plan| evaluate_population(&plan, &population, &RuntimePolicy::default()))
            .map(|_| String::new())
            .unwrap_or_else(|error| error.to_string())
    };
    assert_eq!(evaluate(&events), "");
    // A measurement outside the window.
    events["records"][9]["time"] = serde_json::json!(150.0);
    assert!(evaluate(&events).contains("outside its trajectory's observation window"));
    events["records"][9]["time"] = serde_json::json!(10.0);
    // A non-positive value of a positive trajectory.
    events["records"][9]["value"] = serde_json::json!(0.0);
    assert!(evaluate(&events).contains("is not positive"));
    events["records"][9]["value"] = serde_json::json!(3.4);
    // A measured covariate the model has no trajectory for.
    events["measured_covariates"].as_array_mut().unwrap().push(
        serde_json::json!({"id": "HT", "value": {"type": "numeric", "unit": "cm"},
            "missingness": {"policy": "forbidden"}}),
    );
    assert!(evaluate(&events).contains("declares no FREM trajectory for it"));
    events["measured_covariates"].as_array_mut().unwrap().pop();
    // A trajectory whose covariate the document does not declare as measured.
    let mut renamed = events.clone();
    renamed["measured_covariates"][0]["id"] = serde_json::json!("WEIGHT");
    for record in renamed["records"].as_array_mut().unwrap() {
        if record["kind"] == "covariate_measurement" {
            record["covariate"] = serde_json::json!("WEIGHT");
        }
    }
    assert!(evaluate(&renamed).contains("declares no measured covariate WT"));
}

#[test]
fn a_measured_covariate_s_declaration_must_bound_and_unit_its_trajectory() {
    use mantra_engine::frem::bind_frem_declarations;
    let declarations = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut events: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
        edit(&mut events);
        let document = load_event_document(&serde_json::to_vec(&events).unwrap())
            .unwrap()
            .document;
        compile_event_document(&document).unwrap().declarations
    };
    let bind = |plan: ExecutableModelPlan, edit: &dyn Fn(&mut serde_json::Value)| {
        bind_frem_declarations(plan, &declarations(edit))
            .map(|_| String::new())
            .unwrap_or_else(|error| error.to_string())
    };
    // A positive trajectory's declaration must bound it below by zero or more.
    for lower in [serde_json::Value::Null, serde_json::json!(-1.0)] {
        let error = bind(plan(), &|events| {
            events["measured_covariates"][0]["value"]["lower"] = lower.clone();
        });
        assert!(
            error.contains("measured covariate WT's trajectory is positive"),
            "{lower}: {error}"
        );
    }
    // With a unit on the trajectory's endpoint, the measurements are recorded in exactly it.
    let united = || {
        let mut model: serde_json::Value = serde_json::from_slice(MODEL).unwrap();
        for endpoint in model["scientific_model"]["endpoints"]
            .as_array_mut()
            .unwrap()
        {
            if endpoint["id"] == "WT_OBS" {
                endpoint["unit"] = serde_json::json!({"symbol": "kg"});
            }
        }
        load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    assert_eq!(bind(united(), &|_| {}), "");
    let unit = |unit: &'static str| {
        move |events: &mut serde_json::Value| {
            events["measured_covariates"][0]["value"]["unit"] = serde_json::json!(unit);
        }
    };
    let error = bind(united(), &unit("g"));
    assert!(
        error.contains(
            "measured covariate WT is recorded in g, but its trajectory's endpoint WT_OBS is in kg"
        ),
        "{error}"
    );
    // An event document's own compiler refuses an unparsed unit; declarations built in code
    // reach the binding with one.
    let mut unparsed = declarations(&|_| {});
    unparsed.measured_covariates[0].value = mantra_data::DeclaredValueType::Numeric {
        unit: "not_a_unit!".into(),
        lower: Some(0.0),
        upper: None,
    };
    let error = bind_frem_declarations(united(), &unparsed)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("measured covariate WT's unit not_a_unit!"),
        "{error}"
    );
}
