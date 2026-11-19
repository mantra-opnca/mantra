//! The oral fixture's posterior (issue #304): its plan, its events without the censored record a
//! sampler refuses, and a proper prior on every coordinate. Shared by the sampler tests.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math;
use serde_json::{json, Value};

pub const ORAL: &[u8] = include_bytes!("../../../../fixtures/one_compartment_oral.model.json");
pub const ORAL_EVENTS: &[u8] =
    include_bytes!("../../../../fixtures/one_compartment_oral.events.json");

pub fn plan_with(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(ORAL).unwrap();
    edit(&mut package);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The oral fixture's events without their censored record, which a sampler refuses.
pub fn population() -> SegmentedPopulation {
    let mut events: Value = serde_json::from_slice(ORAL_EVENTS).unwrap();
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|record| record["kind"] != "censored_observation");
    let bytes = serde_json::to_vec(&events).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

pub fn prior(factors: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": factors}))
        .unwrap()
}

/// A proper prior on every coordinate of the oral fixture, on both measures.
pub fn full_prior() -> PopulationPriorDocument {
    prior(json!([
        {"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 1.3, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "V", "measure": "natural",
         "family": {"kind": "normal", "mean": 22.0, "dispersion": {"sd": 6.0}},
         "support": "truncate_to_parameter_domain"},
        {"kind": "scalar", "parameter": "Ka", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": 0.1, "dispersion": {"sd": 0.7}}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -3.0, "sigma": 0.8}},
        {"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -2.3, "sigma": 0.8}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
         "input": {"convention": "mode",
                   "matrix": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.15]], "df": 8.0}}
    ]))
}

/// The plan's start moved off its declared point, with every latent vector away from zero.
pub fn state(target: &PosteriorTarget) -> Vec<f64> {
    let mut x = target.start().unwrap();
    for (i, value) in x.iter_mut().enumerate() {
        *value += 0.15 * math::sin(0.9 * i as f64 + 0.3);
    }
    x
}
