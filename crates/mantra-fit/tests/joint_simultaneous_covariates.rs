//! The joint-simultaneous optimizer reads each subject's own covariates. Its per-subject joint
//! blocks were assembled on the population plan with no subject's covariates bound, so every fit
//! of a model reading a baseline covariate failed with "unresolved fixed parameter or covariate"
//! (found under issue #103, on the network prediction study's covariate models; it never needed a
//! network).

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::evaluate_population;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};

#[test]
fn a_joint_simultaneous_fit_reads_each_subjects_covariates() {
    let read = |name: &str| {
        std::fs::read(format!(
            "{}/../../validation/basic/fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let package = load_model_package(&read("simple_covariate.model.json"))
        .unwrap()
        .package;
    assert!(package.compile().unwrap().uses_covariates());
    let events = load_event_document(&read("simple_covariate.events.json")).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let plan = package.compile().unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 4,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &plan,
        &population,
        &policy,
        &config,
    )
    .unwrap();
    // The fit moved, and what it reports is the Laplace objective of the covariate model at its
    // estimates.
    let start = evaluate_population(&plan, &population, &policy).unwrap();
    assert!(fit.objective < start.objective.unwrap());
    let fitted = mantra_model::ModelPackage {
        scientific_model: fit.model.clone(),
        ..package
    }
    .compile()
    .unwrap();
    let at_estimates = evaluate_population(&fitted, &population, &policy)
        .unwrap()
        .objective
        .unwrap();
    assert!((fit.objective - at_estimates).abs() <= 1e-9 * at_estimates.abs());
}
