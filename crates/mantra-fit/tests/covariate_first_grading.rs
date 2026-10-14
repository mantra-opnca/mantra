//! A fit of a `generic_ode` whose covariate ids sort before every parameter id: an `ipp` stage of a
//! composition (issue #34), which carries the upstream child's conditional modes as covariates
//! named `ipp.*`. The higher-order state of the Laplace closure took its packing index from the
//! first entry of the parameter map, here a covariate, a dense constant, and the graded state
//! panicked on a slot its grading drops. The fixture is three subjects of
//! `validation/model_composition`'s `pkpd_irm` composition, `ipp` stage.

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{load_model_package, RuntimePolicy};

#[test]
fn a_fit_reading_covariates_that_sort_first_takes_its_steps() {
    let dir = format!("{}/tests/fixtures/ipp_stage", env!("CARGO_MANIFEST_DIR"));
    let package = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package;
    let request: HeldParameterRequest =
        serde_json::from_slice(&std::fs::read(format!("{dir}/held.json")).unwrap()).unwrap();
    let plan = package.compile().unwrap();
    let held = resolve_held_parameters(&plan.model, &request).unwrap();
    let plan = plan.with_held_parameters(&held).unwrap();
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{dir}/events.json")).unwrap())
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    assert!(plan
        .covariate_ids()
        .iter()
        .any(|id| id.0.starts_with("ipp.")));
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(result.objective.is_finite());
}
