//! A plan reading a covariate the population declares as an event series is fitted on that series
//! whether or not its caller bound it first (issue #60). The fixture is three subjects of a
//! `replay` stage of `validation/model_composition`'s `pkpd_irm` composition (issue #34), whose
//! input reads the upstream concentration as a smooth series; unbound, the covariate was misread
//! as time-invariant and the fit failed in an ODE solve far from the cause.

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};

#[test]
fn a_fit_binds_a_series_backed_covariate_its_caller_did_not() {
    let dir = format!("{}/tests/fixtures/replay_stage", env!("CARGO_MANIFEST_DIR"));
    let plan = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{dir}/events.json")).unwrap())
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    assert!(plan.series_backed_covariates.is_empty());
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let unbound =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config).unwrap();
    let bound_plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    assert!(!bound_plan.series_backed_covariates.is_empty());
    let bound = fit_with_optimizer(
        OptimizerKind::Rtr,
        &bound_plan,
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert_eq!(unbound.objective, bound.objective);
}
