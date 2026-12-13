//! Issue #82, stage 6b: a Monte Carlo refit rebuilds its dataset from the simulated records, and the
//! lags derived from that dataset must be the ones the sampler conditioned on. A missing template
//! record restarts the chain in both, so a refit never sees a lag the simulation did not use.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::observed_lag::observed_lags;
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::PredictionRecordState;
use mantra_information::monte_carlo::construct_replicate_population;
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::{ObservedLag, SubjectId};
use serde_json::{json, Value};

const BETA: f64 = 0.9;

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

#[test]
fn the_refit_dataset_derives_the_chain_the_simulation_used() {
    // A Monte Carlo refit rebuilds the dataset from the simulated records; the lags derived from it
    // must be the ones the sampler conditioned on, including the restart after a missing record.
    let plan = binary_plan();
    let subject = template(60);
    let records = simulate_subject_stochastic(&plan, &subject, 0, &config()).unwrap();
    let template_population = compile_events(&subject.events).unwrap();
    let replicate = construct_replicate_population(&plan, &template_population, &records).unwrap();
    let derived = observed_lags(&plan, &replicate.subjects[0]).unwrap();

    let mut previous: Option<(f64, f64)> = None;
    for record in &records {
        let expected = previous.map(|(value, time)| ObservedLag {
            value,
            dt: record.time - time,
        });
        assert_eq!(
            derived.get(&(record.source_row, 0)).copied(),
            expected,
            "source row {}",
            record.source_row
        );
        previous = match record.record_state {
            PredictionRecordState::Observed => {
                Some((record.simulated_observation.unwrap(), record.time))
            }
            _ => None,
        };
    }
    assert!(derived.len() > 20, "the refit dataset has lagged records");
}
