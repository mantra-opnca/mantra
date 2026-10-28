//! Issue #222: the `LaplaceExpectedCurvatureContinuous` objective's value, exact gradient and
//! observed Hessian.
//!
//! - The closure's objective is the engine's value, subject by subject summed.
//! - The gradient is the total derivative of that value (modes re-solved): central differences
//!   of the engine's own value over the plan's coordinate setters.
//! - The Hessian is the derivative of the gradient: central differences of the closure gradient.
//! - On a linear Gaussian model with an additive residual the expected curvature is the exact
//!   conditional Hessian, so the objective is `LaplaceContinuous`'s, value and gradient.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::agq::evaluate_population_with_approximation;
use mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached;
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

fn fixture(name: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = match name {
        "combined" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_combined.model.json"
        )
        .as_slice(),
        "proportional" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_proportional.model.json"
        )
        .as_slice(),
        "lognormal" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_lognormal.model.json"
        )
        .as_slice(),
        _ => {
            return load(
                include_bytes!("../../../validation/design_information/fixtures/lmm.model.json"),
                include_bytes!("../../../validation/design_information/fixtures/lmm.events.json"),
            )
        }
    };
    load(
        model,
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    )
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        ..RuntimePolicy::default()
    }
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

fn value(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    approximation: MarginalApproximation,
) -> f64 {
    evaluate_population_with_approximation(plan, population, &policy(), approximation, None, None)
        .unwrap()
        .objective
        .unwrap()
}

const EC: MarginalApproximation = MarginalApproximation::LaplaceExpectedCurvatureContinuous;

#[test]
fn the_closure_differentiates_the_engines_value_to_second_order() {
    for case in ["combined", "proportional", "lognormal"] {
        let (plan, population) = fixture(case);
        let closure = population_expected_curvature_nll_closure_cached(
            &plan,
            &population,
            &policy(),
            None,
            true,
        )
        .unwrap();
        let engine = value(&plan, &population, EC);
        assert!(
            (closure.objective - engine).abs() <= 1e-9 * engine.abs().max(1.0),
            "{case} value: closure {} vs engine {engine}",
            closure.objective
        );
        let gradient = &closure.gradient.gradient.values;
        let hessian = &closure.hessian.as_ref().unwrap().information.values;
        let x = coordinates(&plan);
        assert_eq!(gradient.len(), x.len());
        let h = 1e-5;
        for a in 0..x.len() {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[a] += h;
            down[a] -= h;
            let fd = (value(&at(&plan, &up), &population, EC)
                - value(&at(&plan, &down), &population, EC))
                / (2.0 * h);
            assert!(
                (gradient[a] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "{case} gradient {a} ({}): {} vs {fd}",
                closure.gradient.gradient.parameters[a],
                gradient[a]
            );
            let g = |plan: &ExecutableModelPlan| {
                population_expected_curvature_nll_closure_cached(
                    plan,
                    &population,
                    &policy(),
                    None,
                    false,
                )
                .unwrap()
                .gradient
                .gradient
                .values
            };
            let (gu, gd) = (g(&at(&plan, &up)), g(&at(&plan, &down)));
            for b in 0..x.len() {
                let fd = (gu[b] - gd[b]) / (2.0 * h);
                assert!(
                    (hessian[a][b] - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                    "{case} hessian [{a}][{b}]: {} vs {fd}",
                    hessian[a][b]
                );
            }
        }
    }
}

#[test]
fn on_a_linear_additive_model_the_expected_curvature_is_the_exact_one() {
    let (plan, population) = fixture("lmm");
    let laplace = value(&plan, &population, MarginalApproximation::LaplaceContinuous);
    let expected = value(&plan, &population, EC);
    assert!(
        (laplace - expected).abs() <= 1e-10 * laplace.abs().max(1.0),
        "{laplace} vs {expected}"
    );
}

#[test]
fn a_mean_dependent_variance_separates_the_expected_curvature_from_the_exact_one() {
    let (plan, population) = fixture("proportional");
    let laplace = value(&plan, &population, MarginalApproximation::LaplaceContinuous);
    let expected = value(&plan, &population, EC);
    assert!((laplace - expected).abs() > 1e-6, "{laplace} vs {expected}");
}

#[test]
fn a_censored_record_fails_its_subject_by_name_and_a_custom_likelihood_is_refused() {
    let (plan, population) = load(
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json"),
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json"),
    );
    let evaluation = evaluate_population_with_approximation(
        &plan,
        &population,
        &RuntimePolicy {
            capture_subject_failures: true,
            ..policy()
        },
        EC,
        None,
        None,
    )
    .unwrap();
    assert!(!evaluation.failures.is_empty());
    assert!(evaluation
        .failures
        .iter()
        .all(|f| f.message.contains("censored") && f.message.contains("issue #222")));
    assert_eq!(
        evaluation.subjects.len() + evaluation.failures.len(),
        evaluation.total_subjects
    );

    let (plan, population) = load(
        include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
        ),
        include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
        ),
    );
    let error =
        evaluate_population_with_approximation(&plan, &population, &policy(), EC, None, None)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("LaplaceExpectedCurvatureContinuous"),
        "{error}"
    );
    let Err(error) = population_expected_curvature_nll_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
        false,
    ) else {
        panic!("a custom likelihood must be refused");
    };
    let error = error.to_string();
    assert!(error.contains("issue #222"), "{error}");
}

#[test]
fn the_closure_is_bitwise_identical_across_thread_counts() {
    let (plan, population) = fixture("combined");
    let run = |threads: usize| {
        let closure = population_expected_curvature_nll_closure_cached(
            &plan,
            &population,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..policy()
            },
            None,
            true,
        )
        .unwrap();
        (
            closure.objective.to_bits(),
            serde_json::to_string(&closure.gradient.gradient.values).unwrap(),
            serde_json::to_string(&closure.hessian.unwrap().information.values).unwrap(),
        )
    };
    assert_eq!(run(1), run(4));
}
