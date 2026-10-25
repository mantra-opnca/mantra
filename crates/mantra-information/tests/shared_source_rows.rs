//! One source row can carry two observation-class records on two endpoints: a CSV row with a
//! response and a covariate measurement column (issue #212). Every consumer that pairs a record
//! with its prediction or its simulated value pairs them by row and endpoint; pairing by row alone
//! gave the response the measurement's prediction (or simulated value), or the other way round.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_information::{construct_replicate_population, expected_fim_eta_zero};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};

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

/// The fixture with s1's response at time 0.25 moved to time 0.5, on its own row (`shared` false)
/// or on the row of the measurement taken then (`shared` true).
fn population(shared: bool) -> SegmentedPopulation {
    let mut population =
        compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap();
    let s1 = &mut population.subjects[0];
    let measurement_row = s1
        .events
        .iter()
        .find(|r| r.time == 0.5 && matches!(r.event, EventKind::Observation { .. }))
        .unwrap()
        .source_row;
    let response = s1.events.iter_mut().find(|r| r.time == 0.25).unwrap();
    response.time = 0.5;
    if shared {
        response.source_row = measurement_row;
    }
    s1.events.sort_by(mantra_data::execution_order);
    population
}

#[test]
fn a_shared_row_s_records_keep_their_own_predictions_in_the_expected_information() {
    let plan = plan();
    let solver = GenericOdeSolverPolicy::default();
    let distinct = expected_fim_eta_zero(&plan, &population(false), 1e-6, solver).unwrap();
    let shared = expected_fim_eta_zero(&plan, &population(true), 1e-6, solver).unwrap();
    assert_eq!(distinct.values, shared.values);
}

#[test]
fn a_shared_row_s_records_take_their_own_simulated_values() {
    let plan = plan();
    let mut template = population(true);
    template.subjects.truncate(1);
    let s1 = &template.subjects[0];
    let config = SimulationConfig {
        seed: 5,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        ..SimulationConfig::default()
    };
    let records = simulate_subject_stochastic(&plan, s1, 0, &config).unwrap();
    let rebuilt = construct_replicate_population(&plan, &template, &records).unwrap();
    let row = s1
        .events
        .iter()
        .find(|r| r.time == 0.5 && r.endpoint.as_ref().is_some_and(|e| e.0 == "Y"))
        .unwrap()
        .source_row;
    let at_row: Vec<_> = rebuilt.subjects[0]
        .events
        .iter()
        .filter(|r| r.source_row == row)
        .collect();
    assert_eq!(at_row.len(), 2);
    for record in at_row {
        let EventKind::Observation { value } = record.event else {
            panic!("{record:?}")
        };
        let endpoint = plan.endpoint_index(record.endpoint.as_ref()).unwrap();
        let simulated = records
            .iter()
            .find(|s| {
                s.source_row == row && plan.endpoint_index(s.endpoint.as_ref()).unwrap() == endpoint
            })
            .unwrap();
        assert_eq!(Some(value), simulated.simulated_observation);
    }
}
