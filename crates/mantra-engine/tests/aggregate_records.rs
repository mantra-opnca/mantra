//! Issue #206: an aggregate (summary-statistic) record is a distinct record state that reaches
//! every execution path, carries its declared statistics into the likelihood, and is paired only
//! with a likelihood that scores summaries.
//!
//! An MBMA record's reported value summarizes `n` underlying observations. Scoring it with an
//! ordinary residual model would read it as though it were one of them — a wrong answer by a
//! factor of the sample size, with nothing in the output to say so. These tests pin that contract
//! from both sides: the kernels carry the record through as `PredictionRecordState::Aggregate` (so
//! the state is never quietly collapsed into `Observed`); every scoring, information and
//! simulation entry point rejects a mismatched pairing by name in *either* direction; the declared
//! `n` reaches the likelihood's expressions and changes the contribution by exactly the documented
//! `V(pred)/n`; and simulation draws the summary on the summary's own scale, so its spread falls
//! as `1/sqrt(n)`.
use mantra_types::math;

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
use mantra_types::SemanticId;
use serde_json::{json, Value};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// A plain one-compartment IV model with an ordinary proportional residual — deliberately *not* an
/// aggregate likelihood, because that is exactly the pairing under test.
const SIGMA_PROP: f64 = 0.1;

fn plan_document() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "aggregate-records",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": SIGMA_PROP, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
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
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(serde_json::to_vec(document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// A plain one-compartment IV model with an ordinary proportional residual — deliberately *not* an
/// aggregate likelihood, because that is exactly the pairing under test.
fn plan() -> ExecutableModelPlan {
    compile(&plan_document())
}

/// The same model with a `sample_size_scaled` endpoint reading an event-declared `n` — an
/// aggregate likelihood, so it scores aggregate records and refuses ordinary ones.
fn aggregate_plan() -> ExecutableModelPlan {
    let mut document = plan_document();
    document["scientific_model"]["endpoints"][0]["likelihood"] = json!({
        "kind": "sample_size_scaled",
        "n": {"kind": "event", "statistic": "n"},
        "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}
    });
    compile(&document)
}

/// One IV dose, one ordinary observation, and one aggregate record reporting a mean of `n = 24`.
fn population(records: &str) -> SegmentedPopulation {
    population_raw(&format!(
        r#"{{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
           {records}"#
    ))
}

/// [`population`] without the implicit single-subject dose, for a cohort that supplies its own.
fn population_raw(records: &str) -> SegmentedPopulation {
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[{records}]}}"#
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
                && text.contains("aggregate likelihood"),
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

/// An aggregate endpoint refuses an ordinary record just as firmly as the converse: it reads
/// statistics an ordinary observation does not report, so accepting one would score a single
/// observation as though it summarized a sample.
#[test]
fn an_aggregate_endpoint_rejects_an_ordinary_record() {
    let plan = aggregate_plan();
    let subject = population(
        r#"{"subject":"s1","time":1.0,"order":null,"source_row":1,"kind":"observation","value":4.0}"#,
    )
    .subjects
    .remove(0);
    let text = conditional_nll(&plan, &subject, &[0.0], solver())
        .expect_err("an ordinary record cannot be scored by an aggregate likelihood")
        .to_string();
    assert!(
        text.contains("ordinary observed record")
            && text.contains("aggregate_observation")
            && text.contains("source row 1"),
        "{text}"
    );
}

/// The declared statistics reach the likelihood's expressions: an event-declared `n` scales the
/// variance of the reported mean by `1/n`, so the same reported value scores differently under
/// different sample sizes — and matches the `V(pred)/n` formula computed by hand.
#[test]
fn an_event_declared_sample_size_scales_the_reported_mean_variance() {
    let plan = aggregate_plan();
    let nll_at = |n: f64| {
        let subject = population(&format!(
            r#"{{"subject":"s1","time":1.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":4.0,"statistics":{{"n":{n}}}}}"#
        ))
        .subjects
        .remove(0);
        let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();
        assert_eq!(
            predictions[0]
                .summary
                .as_ref()
                .map(|s| s[&SemanticId("n".into())]),
            Some(n),
            "the record's declared n must reach the prediction"
        );
        (
            predictions[0].prediction,
            observation_nll_for_plan(&predictions, &plan).unwrap(),
        )
    };
    let (pred, nll_12) = nll_at(12.0);
    let (pred_again, nll_48) = nll_at(48.0);
    assert_eq!(
        pred, pred_again,
        "n is data; it must not move the prediction"
    );

    // Hand-computed from the documented formula, independently of the expression builder:
    // V_eff = (sigma_prop * pred)^2 / n, nll = 0.5*(ln(2*pi*V_eff) + (y - pred)^2 / V_eff).
    let hand = |n: f64| {
        let v = (SIGMA_PROP * pred).powi(2) / n;
        0.5 * (math::ln(2.0 * std::f64::consts::PI * v) + (4.0 - pred).powi(2) / v)
    };
    assert!(
        (nll_12 - hand(12.0)).abs() < 1e-9,
        "{nll_12} vs {}",
        hand(12.0)
    );
    assert!(
        (nll_48 - hand(48.0)).abs() < 1e-9,
        "{nll_48} vs {}",
        hand(48.0)
    );
    // A constant-`n` implementation would return the same number for both.
    assert!(
        (nll_12 - nll_48).abs() > 0.1,
        "n must change the contribution: {nll_12} vs {nll_48}"
    );
}

/// An aggregate record is simulated from the *summary's* sampling distribution, not the
/// per-observation residual model: the spread of the draws follows `sigma_prop * pred / sqrt(n)`,
/// so it shrinks with the sample size. A sampler that ignored `n` would produce the same spread
/// for both.
#[test]
fn simulation_draws_an_aggregate_record_on_the_summary_scale() {
    let plan = aggregate_plan();
    let spread_at = |n: f64| {
        let records: Vec<String> = (1..=200)
            .map(|row| format!(
                r#"{{"subject":"s{row}","time":1.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":4.0,"statistics":{{"n":{n}}}}}"#
            ))
            .collect();
        // One subject per record, all at eta = 0, so the spread is residual only.
        let mut document = Vec::new();
        for (index, record) in records.iter().enumerate() {
            document.push(format!(
                r#"{{"subject":"s{}","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}}"#,
                index + 1
            ));
            document.push(record.clone());
        }
        let population = population_raw(&document.join(","));
        let report = mantra_engine::simulate_population_stochastic(
            &plan,
            &population,
            &SimulationConfig {
                seed: 4242,
                with_random_effects: false,
                ..SimulationConfig::default()
            },
            &RuntimePolicy::default(),
            "model-hash",
        )
        .unwrap();
        let values: Vec<f64> = report
            .records
            .iter()
            .filter(|r| r.record_state == PredictionRecordState::Aggregate)
            .filter_map(|r| r.simulated_observation.map(|v| v - r.prediction))
            .collect();
        assert_eq!(values.len(), 200);
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
    };
    let spread_4 = spread_at(4.0);
    let spread_64 = spread_at(64.0);
    // sqrt(64/4) = 4: the ratio is the point, and it is far outside sampling noise at n = 200.
    let ratio = spread_4 / spread_64;
    assert!(
        (ratio - 4.0).abs() < 0.6,
        "summary spread must scale as 1/sqrt(n): {spread_4} / {spread_64} = {ratio}"
    );
}
