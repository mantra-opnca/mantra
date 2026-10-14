//! Issue #34: the default trust region stalled on a held-parameter stage of a composition (PPP&D
//! of `validation/model_composition`'s indirect response, replicate 0 of its sequential study). At
//! iteration 3 the base, evaluated from warm-started conditional modes, sat `3e-7` below a fresh
//! evaluation of the same point while the Newton step had `1e-8` to gain, so every later trial was
//! refused until the iteration cap (gradient and Hessian are exact there, checked against finite
//! differences). Evaluating the base afresh lets the next trial take the step.

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{load_model_package, RuntimePolicy};

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_trust_region_evaluates_its_base_afresh_and_takes_the_step_a_warm_start_refused() {
    let dir = format!(
        "{}/tests/fixtures/ppp_and_d_stall",
        env!("CARGO_MANIFEST_DIR")
    );
    let read = |name: &str| std::fs::read(format!("{dir}/{name}")).unwrap();
    let plan = load_model_package(&read("model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let held: HeldParameterRequest = serde_json::from_slice(&read("held.json")).unwrap();
    let plan = plan
        .with_held_parameters(&resolve_held_parameters(&plan.model, &held).unwrap())
        .unwrap();
    let document = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(fit.converged);
    assert!(
        fit.iterations.len() <= 10,
        "{} iterations",
        fit.iterations.len()
    );
    assert!(
        fit.iterations.iter().any(|i| i
            .rejection_detail
            .as_deref()
            .is_some_and(|d| d.contains("evaluated again"))),
        "the base was evaluated afresh"
    );
    let last = fit.iterations.last().unwrap();
    assert!(last.gradient_norm < FitConfig::default().gradient_tolerance);
}
