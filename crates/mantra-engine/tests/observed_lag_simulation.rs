//! Issue #82, stage 6b: a lagged endpoint simulates its records as a chain.
//!
//! Each record is drawn from the branch its *simulated* predecessor selects, by the strict lag rule
//! (only an immediately preceding observation is a lag; a missing record restarts the chain). The
//! statistic is the standardised sum of `y_j - P(y_j = 1 | chain)`, `~ N(0, 1)` when every draw
//! follows its conditional distribution; a lag-blind sampler and one that skips over a missing record
//! both fail it.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulatedRecord, SimulationConfig};
use mantra_engine::PredictionRecordState;
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const BETA: f64 = 0.9;

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

fn binary_plan() -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.push(json!({"id": "BETA", "value": BETA, "unit": {"symbol": "1"},
                           "domain": "real", "role": "residual"}));
    let bernoulli = |theta: Value| json!({"kind": "distribution", "family": "bernoulli", "parameters": {"theta": theta}});
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "observed_lag_likelihood",
        "initial": bernoulli(json!({"prediction": {"link": "logit"}})),
        "transitions": [
            {"from": 0.0, "to": bernoulli(json!({"prediction": {"link": "logit"}}))},
            {"from": 1.0, "to": bernoulli(json!({"lagged": {"link": "logit", "terms": [
                {"source": "lag", "coefficient": {"residual": {"id": "BETA"}}}]}}))}]});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// A dose, then observations at `t = 1, 2, ...` with every third record missing.
fn template(count: usize) -> SubjectEvents {
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for j in 1..=count {
        let event = if j % 3 == 0 {
            EventKind::MissingObservation
        } else {
            EventKind::Observation { value: 0.0 }
        };
        records.push(record(j, j as f64, event));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn config() -> SimulationConfig {
    SimulationConfig {
        with_random_effects: false,
        ..SimulationConfig::default()
    }
}

/// The standardised bias of the simulated draws against `P(y = 1)` computed under `rule`, which
/// maps the previous *record* and the last observed value to the lag the model should use.
fn z_under(
    records: &[SimulatedRecord],
    rule: impl Fn(Option<f64>, Option<f64>) -> Option<f64>,
) -> f64 {
    let (mut previous_record, mut last_observed) = (None::<f64>, None::<f64>);
    let (mut error, mut variance) = (0.0, 0.0);
    for record in records {
        if record.record_state == PredictionRecordState::Observed {
            let draw = record.simulated_observation.unwrap();
            let lag = rule(previous_record, last_observed);
            let p = expit(record.prediction + if lag == Some(1.0) { BETA } else { 0.0 });
            error += draw - p;
            variance += p * (1.0 - p);
        }
        previous_record = match record.record_state {
            PredictionRecordState::Observed => record.simulated_observation,
            _ => None,
        };
        if let PredictionRecordState::Observed = record.record_state {
            last_observed = record.simulated_observation;
        }
    }
    error / variance.sqrt()
}

fn simulate(replicate: usize) -> Vec<SimulatedRecord> {
    simulate_subject_stochastic(&binary_plan(), &template(6000), replicate, &config()).unwrap()
}

#[test]
fn simulated_records_follow_the_strict_chain() {
    for replicate in 0..3 {
        let records = simulate(replicate);
        let strict = z_under(&records, |previous_record, _| previous_record);
        assert!(strict.abs() < 4.0, "replicate {replicate}: z = {strict}");
    }
}

#[test]
fn a_sampler_that_skips_a_missing_record_or_ignores_the_lag_is_rejected() {
    let records = simulate(0);
    // The chain the data would have if a missing record were skipped over: the last observed value.
    let skipping = z_under(&records, |_, last_observed| last_observed);
    assert!(
        skipping.abs() > 6.0,
        "skipping a missing record was not rejected: z = {skipping}"
    );
    // A model with no lag at all.
    let blind = z_under(&records, |_, _| None);
    assert!(
        blind.abs() > 6.0,
        "ignoring the lag was not rejected: z = {blind}"
    );
}
