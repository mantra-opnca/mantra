//! Shared fixtures of the benchmark tests.
#![allow(dead_code)]

use mantra_benchmark::*;
use mantra_data::{compile_event_document, load_event_document, CanonicalEventDocument};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::json;

pub const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/basic/fixtures/simple_initial.model.json"
);
pub const EVENTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/basic/fixtures/simple_population.events.json"
);

pub struct Fixture {
    pub package: ModelPackage,
    pub plan: ExecutableModelPlan,
    pub document: CanonicalEventDocument,
    pub population: mantra_data::SegmentedPopulation,
    pub policy: RuntimePolicy,
    pub digests: Digests,
    pub data: DataRecord,
}

pub fn fixture_from(model_bytes: &[u8]) -> Fixture {
    fixture_with(model_bytes, EVENTS)
}

pub fn fixture_with(model_bytes: &[u8], events_path: &str) -> Fixture {
    let package = load_model_package(model_bytes).unwrap().package;
    let events = load_event_document(&std::fs::read(events_path).unwrap()).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let plan = package.compile().unwrap();
    let fingerprint = mantra_data::semantic_fingerprint(&events.document).unwrap();
    Fixture {
        digests: Digests {
            model: package.semantic_hash().unwrap(),
            events: fingerprint.clone(),
            request: String::new(),
        },
        data: DataRecord {
            mode: "actual".into(),
            subjects: population.subjects.len(),
            records: population.total_records,
            events_fingerprint: fingerprint,
            synthetic: None,
        },
        policy: RuntimePolicy::default(),
        document: events.document,
        package,
        plan,
        population,
    }
}

pub fn fixture() -> Fixture {
    fixture_from(&std::fs::read(MODEL).unwrap())
}

/// The fixture's model with one structural parameter no expression reads: a coordinate no design
/// can inform.
pub fn fixture_with_unused_parameter() -> Fixture {
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "UNUSED", "value": 1.5, "unit": {"symbol": "1"},
            "domain": "positive", "role": "structural"
        }));
    fixture_from(&serde_json::to_vec(&document).unwrap())
}

pub fn request(extra: serde_json::Value) -> FitBenchmarkRequest {
    let mut document = json!({
        "schema_version": FIT_BENCHMARK_REQUEST_SCHEMA,
        "fit": {
            "schema_version": "mantra.fit-stage-request/v1alpha1",
            "stage_id": "benchmark",
            "optimizer": "rtr"
        },
        "seed": 7,
        "data": {"mode": "actual"}
    });
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    let request: FitBenchmarkRequest = serde_json::from_value(document).unwrap();
    request.validate().unwrap();
    request
}

pub fn prepared<'a>(fixture: &'a Fixture, available: usize) -> Prepared<'a> {
    Prepared {
        plan: &fixture.plan,
        population: &fixture.population,
        policy: &fixture.policy,
        digests: fixture.digests.clone(),
        data: fixture.data.clone(),
        preflight: None,
        preparation_seconds: 0.0,
        available_parallelism: available,
        unusable_reason: None,
    }
}

pub const ROOT_FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
