//! A `population_mixture` plan that holds one interior covariance cell (issues #209, #325): the
//! exact class-marginalized Laplace gradient over the held chart against central differences of the
//! objective, and a fit that leaves the held number where the model declared it. The dependent
//! factor entry moves with several coordinates, so a gradient that missed its chain term fails the
//! first whichever optimizer would have read it.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_engine::evaluate_population;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::population_mixture_laplace_nll_implicit_function_theorem_closure_cached;
use mantra_manifolds::CovarianceChart;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::json;
use support::{balanced_truth_population, two_class_mixture_model, CL_FAST, CL_SLOW};

fn held(plan: &ExecutableModelPlan, a: usize, b: usize) -> ExecutableModelPlan {
    held_as(plan, a, b, false)
}

fn held_as(
    plan: &ExecutableModelPlan,
    a: usize,
    b: usize,
    correlation: bool,
) -> ExecutableModelPlan {
    let block = &plan.model.random_effects[0];
    let effects = [block.effects[a].clone(), block.effects[b].clone()];
    let block = block.id.clone();
    let request = HeldParameterRequest::new(vec![if correlation {
        HeldTarget::CorrelationCell { block, effects }
    } else {
        HeldTarget::CovarianceCell { block, effects }
    }]);
    plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap()
}

fn mixture() -> ExecutableModelPlan {
    two_class_mixture_model(
        0.5 * (CL_SLOW + CL_FAST) - 0.4,
        0.5 * (CL_SLOW + CL_FAST) + 0.4,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    )
}

#[test]
fn the_mixture_laplace_gradient_follows_the_held_chart() {
    let population = balanced_truth_population();
    let policy = RuntimePolicy::default();
    for (a, b, correlation) in [
        (1, 0, false),
        (2, 0, false),
        (2, 1, false),
        (1, 0, true),
        (2, 0, true),
    ] {
        let plan = held_as(&mixture(), a, b, correlation);
        let coordinates: Vec<f64> = plan
            .free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(c, x)| x + 0.08 * mantra_types::math::cos(c as f64 + 1.0))
            .collect();
        let point = plan.with_free_omega_coordinates(&coordinates).unwrap();
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &point,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let gradient = &closure.gradient.gradient.values;
        let offset = gradient.len() - coordinates.len();
        let objective = |x: &[f64]| {
            evaluate_population(
                &plan.with_free_omega_coordinates(x).unwrap(),
                &population,
                &policy,
            )
            .unwrap()
            .objective
            .expect("a finite objective")
        };
        let h = 1e-5;
        for c in 0..coordinates.len() {
            let shifted = |delta: f64| {
                let mut x = coordinates.clone();
                x[c] += delta;
                objective(&x)
            };
            let fd = (shifted(h) - shifted(-h)) / (2.0 * h);
            let exact = gradient[offset + c];
            assert!(
                (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
                "cell ({a}, {b}) correlation {correlation}, coordinate {c}: finite difference {fd} against {exact}"
            );
        }
    }
}

#[test]
fn a_mixture_fit_leaves_the_held_cell_where_the_model_declared_it() {
    let plan = held(&mixture(), 1, 0);
    let declared = plan.omega[1][0];
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &balanced_truth_population(),
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 25,
            ..FitConfig::default()
        },
    )
    .expect("a held cell on a mixture fits under the default optimizer");
    let omega = &result.model.random_effects[0].covariance;
    assert_eq!(omega[1][0], declared);
    assert_eq!(omega[0][1], declared);
    assert_eq!(result.held.as_ref().map(|r| r.held.len()), Some(1));
}

/// Held at the cell the all-free mixture fit estimates, the constrained and unconstrained optima
/// coincide: the held fit reaches the free fit's objective with the cell untouched, on the
/// default optimizer. A chart whose derivative missed the dependent entry's chain term would stop
/// elsewhere on the slice.
#[test]
fn a_mixture_held_at_the_free_optimum_reaches_it() {
    let population = balanced_truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let free = fit_with_optimizer(
        OptimizerKind::Rtr,
        &mixture(),
        &population,
        &policy,
        &config,
    )
    .expect("the all-free mixture fits");
    assert!(free.converged, "the control must converge");
    let optimum = free.model.random_effects[0].covariance[1][0];

    let mut start = mixture();
    start.omega[1][0] = optimum;
    start.omega[0][1] = optimum;
    let start = start.with_omega(&start.omega).unwrap();
    let plan = held(&start, 1, 0);
    let result = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config)
        .expect("the held mixture fits");
    assert_eq!(result.model.random_effects[0].covariance[1][0], optimum);
    assert!(result.converged, "the held fit must converge");
    assert!(
        (result.objective - free.objective).abs() <= 1e-4 * free.objective.abs().max(1.0),
        "held objective {} against the free optimum {}",
        result.objective,
        free.objective
    );
}
