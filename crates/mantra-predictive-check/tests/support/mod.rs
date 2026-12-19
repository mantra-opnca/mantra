//! Shared inputs of the predictive-check tests: committed model packages, event documents built in
//! memory, a stochastic simulation of them in process, and hand-built check records.
#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_engine::{PredictionRecordState, SimulationReport};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_predictive_check::records::{CheckRecord, RecordKey, SimulatedValue};
use mantra_predictive_check::VpcSources;
use std::collections::BTreeMap;

pub const CONTINUOUS: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_initial.model.json");
pub const TRUTH: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_truth.model.json");
pub const EVENTS: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_population.events.json");
pub const POISSON: &[u8] = include_bytes!(
    "../../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
);
pub const POISSON_EVENTS: &[u8] = include_bytes!(
    "../../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
);
pub const WEIBULL: &[u8] =
    include_bytes!("../../../../validation/tte/fixtures/weibull_ph_right_censored.model.json");
pub const RIGHT_CENSORED_EVENTS: &[u8] =
    include_bytes!("../../../../validation/tte/fixtures/right_censored.events.json");

pub fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
}

pub fn population(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

pub fn population_of(document: &serde_json::Value) -> SegmentedPopulation {
    population(&serde_json::to_vec(document).unwrap())
}

pub fn simulate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: SimulationConfig,
    hash: &str,
) -> SimulationReport {
    simulate_population_stochastic(plan, population, &config, &RuntimePolicy::default(), hash)
        .unwrap()
}

pub fn config(replicates: usize) -> SimulationConfig {
    SimulationConfig {
        seed: 87,
        replicates,
        ..Default::default()
    }
}

pub fn sources<'a>(
    plan: &'a ExecutableModelPlan,
    hash: &'a str,
    population: &'a SegmentedPopulation,
    simulation: &'a SimulationReport,
) -> VpcSources<'a> {
    VpcSources {
        plan,
        model_hash: hash,
        population,
        time_unit: Some("h".into()),
        simulation,
        reference: None,
        frem: None,
    }
}

/// A compiled package, its semantic hash and a population of its events.
pub struct Fitted {
    pub plan: ExecutableModelPlan,
    pub hash: String,
}

pub fn fitted(bytes: &[u8]) -> Fitted {
    let package = package(bytes);
    Fitted {
        plan: package.compile().unwrap(),
        hash: package.semantic_hash().unwrap(),
    }
}

/// An observed record of endpoint `endpoint`, value `value` (none for a censored one).
pub fn observed(subject: &str, row: usize, endpoint: &str, time: f64, value: f64) -> CheckRecord {
    CheckRecord {
        subject: subject.into(),
        source_row: row,
        endpoint: endpoint.into(),
        time,
        pred: Some(1.0),
        state: PredictionRecordState::Observed,
        value: Some(value),
        lloq: None,
        uloq: None,
    }
}

/// A record censored below `lloq`.
pub fn below(subject: &str, row: usize, endpoint: &str, time: f64, lloq: f64) -> CheckRecord {
    CheckRecord {
        state: PredictionRecordState::Censored,
        value: None,
        lloq: Some(lloq),
        ..observed(subject, row, endpoint, time, 0.0)
    }
}

/// A record censored above `uloq` (right-censored).
pub fn above(subject: &str, row: usize, endpoint: &str, time: f64, uloq: f64) -> CheckRecord {
    CheckRecord {
        state: PredictionRecordState::Censored,
        value: None,
        uloq: Some(uloq),
        ..observed(subject, row, endpoint, time, 0.0)
    }
}

/// A record in another state (missing, excluded, aggregate).
pub fn other(
    subject: &str,
    row: usize,
    endpoint: &str,
    time: f64,
    state: PredictionRecordState,
) -> CheckRecord {
    CheckRecord {
        state,
        value: None,
        ..observed(subject, row, endpoint, time, 0.0)
    }
}

/// Each record's x is its time.
pub fn x_of_time(records: &[CheckRecord]) -> BTreeMap<RecordKey, f64> {
    records.iter().map(|r| (r.key(), r.time)).collect()
}

/// Each record's simulated values, given per replicate as rows of values in record order.
pub fn simulated_by_replicate(
    records: &[CheckRecord],
    replicates: &[Vec<SimulatedValue>],
) -> BTreeMap<RecordKey, Vec<SimulatedValue>> {
    records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.key(), replicates.iter().map(|rep| rep[i]).collect()))
        .collect()
}

pub fn values(values: &[f64]) -> Vec<SimulatedValue> {
    values.iter().map(|v| SimulatedValue::Value(*v)).collect()
}

pub fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * b.abs().max(1.0)
}

/// Type 7 quantile of `values`, computed here: `h = (n - 1) p`, linear between order statistics.
pub fn type7(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}
