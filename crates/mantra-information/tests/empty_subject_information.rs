//! A subject none of whose records is observed (every observation missing, say) carries no
//! information on any block: adding one to a population leaves every expected-information block
//! as it was. Its Omega contribution used to be refused as the factor of an empty marginal
//! covariance, which failed the default `rtr` fit of any population holding such a subject.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    expected_fim_eta_zero, expected_information_omega_log_cholesky,
    expected_information_residual_log_positive,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const MODEL: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/basic/fixtures/simple_population.events.json");

fn plan() -> ExecutableModelPlan {
    load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn populations() -> (SegmentedPopulation, SegmentedPopulation) {
    let population =
        compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap();
    let mut with_empty = population.clone();
    let mut empty = population.subjects[0].clone();
    empty.subject.0 = "EMPTY".into();
    let next_row = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .map(|r| r.source_row + 1)
        .max()
        .unwrap();
    for (offset, record) in empty.events.iter_mut().enumerate() {
        record.subject = empty.subject.clone();
        record.source_row = next_row + offset;
        if record.event.is_observation() {
            record.event = EventKind::MissingObservation;
        }
    }
    with_empty.total_records += empty.events.len();
    with_empty.subjects.push(empty);
    (population, with_empty)
}

#[test]
fn a_subject_with_nothing_observed_adds_no_information_to_any_block() {
    let plan = plan();
    let policy = RuntimePolicy::default();
    let (population, with_empty) = populations();
    let omega = |p: &SegmentedPopulation| {
        expected_information_omega_log_cholesky(&plan, p, &policy, 1e-6)
            .unwrap()
            .values
    };
    assert_eq!(omega(&population), omega(&with_empty));
    let residual = |p: &SegmentedPopulation| {
        expected_information_residual_log_positive(&plan, p, &policy, 1e-6)
            .unwrap()
            .values
    };
    assert_eq!(residual(&population), residual(&with_empty));
    let fixed = |p: &SegmentedPopulation| {
        expected_fim_eta_zero(&plan, p, 1e-6, policy.generic_ode_solver)
            .unwrap()
            .values
    };
    assert_eq!(fixed(&population), fixed(&with_empty));
}
