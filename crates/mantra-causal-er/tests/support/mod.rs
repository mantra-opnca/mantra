//! The committed study fixtures (`validation/causal_er/fixtures`, written by
//! `validation/scripts/causal_er_fixtures.py` from the independent data-generating process) and a
//! popPK fit of them by the production fitter.

#![allow(dead_code)]

use mantra_causal_er::CausalErRequest;
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_fit::{
    fit_with_optimizer, uncertainty::compile_with_held, FitConfig, FitResult, OptimizerKind,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use std::path::PathBuf;

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/causal_er/fixtures")
        .join(name)
}

pub struct Study {
    pub package: ModelPackage,
    pub document: CanonicalEventDocument,
    pub population: SegmentedPopulation,
    pub fit: FitResult,
    pub request: CausalErRequest,
    pub truth: serde_json::Value,
}

pub fn study(scenario: &str) -> Study {
    study_with(
        scenario,
        &format!("{scenario}.events.json"),
        &format!("{scenario}.request.json"),
    )
}

/// The scenario's package fitted to the named events fixture, with the named request.
pub fn study_with(scenario: &str, events: &str, request: &str) -> Study {
    let package =
        load_model_package(&std::fs::read(fixture(&format!("{scenario}.model.json"))).unwrap())
            .unwrap()
            .package;
    let document = mantra_data::load_event_document(&std::fs::read(fixture(events)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = compile_with_held(&package, None, &population).unwrap();
    // The joint fixture (PK, biomarker and event in one package) needs more than the default 30
    // iterations; a fixture that converges earlier stops where it did.
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(fit.converged, "the fixture's popPK fit converges");
    let request = serde_json::from_slice(&std::fs::read(fixture(request)).unwrap()).unwrap();
    let truth =
        serde_json::from_slice(&std::fs::read(fixture(&format!("{scenario}.truth.json"))).unwrap())
            .unwrap();
    Study {
        package,
        document,
        population,
        fit,
        request,
        truth,
    }
}

impl Study {
    pub fn inputs<'a>(&'a self, policy: &'a RuntimePolicy) -> mantra_causal_er::Inputs<'a> {
        mantra_causal_er::Inputs {
            package: &self.package,
            fit: &self.fit,
            document: &self.document,
            population: &self.population,
            policy,
            events_fingerprint: "fixture".into(),
            intervention_model: None,
        }
    }
}
