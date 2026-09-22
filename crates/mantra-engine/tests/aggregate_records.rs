//! Issue #206, stage 1: an aggregate (summary-statistic) record is a distinct record state that
//! reaches every execution path, and no per-observation likelihood may score it.
//!
//! An MBMA record's reported value summarizes `n` underlying observations. Scoring it with an
//! ordinary residual model would read it as though it were one of them — a wrong answer by a
//! factor of the sample size, with nothing in the output to say so. These tests pin the two halves
//! of that contract: the kernels carry the record through as `PredictionRecordState::Aggregate`
//! (so the state is never quietly collapsed into `Observed`), and every scoring, information and
//! simulation entry point rejects it by name until an `aggregate_likelihood` exists to score it.

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, observation_nll_for_plan, simulate_subject,
    simulate_subject_with_sensitivities, subject_data_fisher_information, PredictionRecordState,
    SimulationConfig,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use serde_json::{json, Value};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// A plain one-compartment IV model with an ordinary proportional residual — deliberately *not* an
/// aggregate likelihood, because that is exactly the pairing under test.
fn plan() -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "aggregate-records",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// One IV dose, one ordinary observation, and one aggregate record reporting a mean of `n = 24`.
fn population(records: &str) -> SegmentedPopulation {
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {records}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn mixed_subject() -> SubjectEvents {
    population(
        r#"{"subject":"s1","time":1.0,"order":null,"source_row":1,"kind":"observation","value":4.0},
           {"subject":"s1","time":2.0,"order":null,"source_row":2,"kind":"aggregate_observation","value":3.5,"statistics":{"n":24.0}}"#,
    )
    .subjects
    .remove(0)
}

/// The kernels must carry an aggregate record through as its own state. A path that mapped it onto
/// `Observed` would make every rejection below vacuous, so this is checked first and separately.
#[test]
fn kernels_carry_an_aggregate_record_as_its_own_prediction_state() {
    let plan = plan();
    let subject = mixed_subject();
    let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();
    let states: Vec<_> = predictions
        .iter()
        .map(|prediction| prediction.record_state)
        .collect();
    assert_eq!(
        states,
        vec![
            PredictionRecordState::Observed,
            PredictionRecordState::Aggregate
        ]
    );

    // The reported summary is carried as the record's observation — an aggregate record is
    // observed data, not a missing one — and its prediction is the ordinary structural value.
    let aggregate = &predictions[1];
    assert_eq!(aggregate.observation, Some(3.5));
    assert_eq!(aggregate.source_row, 2);
    assert!(aggregate.prediction > 0.0);

    // The sensitivity path agrees; both loops resolve the same record identically.
    let sensitivities = simulate_subject_with_sensitivities(&plan, &subject, &[0.0], solver())
        .expect("sensitivities are produced for an aggregate record");
    assert_eq!(
        sensitivities[1].prediction.record_state,
        PredictionRecordState::Aggregate
    );
}

/// Every path that turns a record into a likelihood contribution must refuse the pairing, by name.
/// A path that forgot the guard would return a finite number computed on the wrong scale.
#[test]
fn every_scoring_path_rejects_an_aggregate_record_under_a_per_observation_likelihood() {
    let plan = plan();
    let subject = mixed_subject();
    let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();

    let expect_rejected = |error: mantra_types::MantraError, what: &str| {
        let text = error.to_string();
        assert!(
            text.contains("aggregate (summary-statistic) record")
                && text.contains("source row 2")
                && text.contains("aggregate_likelihood"),
            "{what}: {text}"
        );
    };

    expect_rejected(
        observation_nll_for_plan(&predictions, &plan).unwrap_err(),
        "observation_nll_for_plan",
    );
    expect_rejected(
        conditional_nll(&plan, &subject, &[0.0], solver()).unwrap_err(),
        "conditional_nll",
    );
    expect_rejected(
        conditional_nll_gradient_hessian(&plan, &subject, &[0.0], solver()).unwrap_err(),
        "conditional_nll_gradient_hessian",
    );
    expect_rejected(
        subject_data_fisher_information(&plan, &subject, &[0.0], solver()).unwrap_err(),
        "subject_data_fisher_information",
    );
}

/// The same record scored by an ordinary `observation` record is accepted, so the rejections above
/// are about the record state and not about the fixture being broken in some other way.
#[test]
fn the_same_value_as_an_ordinary_observation_is_scored_normally() {
    let plan = plan();
    let subject = population(
        r#"{"subject":"s1","time":1.0,"order":null,"source_row":1,"kind":"observation","value":4.0},
           {"subject":"s1","time":2.0,"order":null,"source_row":2,"kind":"observation","value":3.5}"#,
    )
    .subjects
    .remove(0);
    let nll = conditional_nll(&plan, &subject, &[0.0], solver()).unwrap();
    assert!(nll.is_finite(), "{nll}");
}

/// Simulation cannot draw an aggregate record from a per-observation residual model: the draw
/// would be on the underlying sample's scale, not the summary's.
#[test]
fn simulation_rejects_an_aggregate_record() {
    let plan = plan();
    let population = population(
        r#"{"subject":"s1","time":2.0,"order":null,"source_row":2,"kind":"aggregate_observation","value":3.5,"statistics":{"n":24.0}}"#,
    );
    let error = mantra_engine::simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig::default(),
        &RuntimePolicy::default(),
        "model-hash",
    )
    .expect_err("an aggregate record cannot be simulated yet");
    let text = error.to_string();
    assert!(
        text.contains("aggregate (summary-statistic) records") && text.contains("issue #206"),
        "{text}"
    );
}
