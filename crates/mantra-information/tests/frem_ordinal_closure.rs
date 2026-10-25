//! Issue #302: an ordinal FREM covariate's interval term in the single-level Laplace closures.
//!
//! The same checks as `frem_closure.rs` (issue #212) on a linear model with a continuous
//! covariate and two ordinal ones under the latent threshold model, where each subject's term
//! carries the probability of its levels' rectangle (one interval, or a bivariate rectangle)
//! given the response effects: the closures differentiate Genz's quadrature on their own
//! derivative type, the engine's objective evaluates it with closed-form derivatives in the
//! means. The thresholds and the latent rows' factor entries are coordinates.
//!
//! Originally, for issue #212:
//!
//! The dense closure's gradient and Hessian over `[fixed; residual; omega; frem]` against central
//! differences of the population objective (`mantra_engine::evaluate_population`, whose covariate
//! term is a Householder `f64` closed form, not the closures' Givens dual), every FREM coordinate
//! and the Omega and fixed coordinates it couples to included; the adjoint gradient against the
//! dense one; the matrix-free Hessian-vector product against the dense Hessian's columns. The
//! fixture has subjects with every covariate, with one missing and with both missing.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::evaluate_population;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure, HessianVectorScope,
    PopulationLaplaceHessianVectorOperator,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const MODEL: &str = include_str!("../../../fixtures/frem/linear_ordinal.model.json");
const EVENTS: &str = include_str!("../../../fixtures/frem/linear_ordinal.events.json");

fn setup() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(MODEL.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        eta_max_iterations: 500,
        ..RuntimePolicy::default()
    }
}

/// The plan at closure coordinates `theta = [fixed; residual; omega; frem]`.
fn at(plan: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    let m = plan
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap()
        .len();
    let moved = plan.with_free_fixed_coordinates(&theta[..p]).unwrap();
    let moved = moved
        .with_free_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    let moved = moved
        .with_free_omega_coordinates(&theta[p + r..p + r + m])
        .unwrap();
    moved.with_frem_coordinates(&theta[p + r + m..]).unwrap()
}

fn point(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = plan.free_fixed_coordinates();
    theta.extend(plan.free_residual_log_coordinates());
    theta.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta.extend(plan.frem_coordinates());
    theta
}

fn objective(plan: &ExecutableModelPlan, population: &SegmentedPopulation, theta: &[f64]) -> f64 {
    evaluate_population(&at(plan, theta), population, &policy())
        .unwrap()
        .objective
        .unwrap()
}

#[test]
fn the_closure_gradient_and_hessian_match_differences_of_the_joint_objective() {
    let (plan, population) = setup();
    let theta = point(&plan);
    let (gradient, hessian) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy())
            .unwrap();
    let names = &gradient.gradient.parameters;
    assert_eq!(names.len(), theta.len());
    assert!(names.iter().any(|name| name == "frem_threshold_SEV_1"));
    assert!(names
        .iter()
        .any(|name| name == "frem_threshold_log_gap_SEV_2"));
    assert!(names.iter().any(|name| name == "frem_threshold_GRADE_1"));
    let h = 1e-5;
    let mut fd_gradients = Vec::new();
    for i in 0..theta.len() {
        let mut plus = theta.clone();
        let mut minus = theta.clone();
        plus[i] += h;
        minus[i] -= h;
        let fd = (objective(&plan, &population, &plus) - objective(&plan, &population, &minus))
            / (2.0 * h);
        let exact = gradient.gradient.values[i];
        assert!(
            (fd - exact).abs() < 2e-5 * exact.abs().max(1.0),
            "gradient {}: closure {exact} vs difference {fd}",
            names[i]
        );
        // Each Hessian column against the difference of the closure's own gradient.
        let g_plus = population_laplace_nll_implicit_function_theorem_closure(
            &at(&plan, &plus),
            &population,
            &policy(),
        )
        .unwrap()
        .0
        .gradient
        .values;
        let g_minus = population_laplace_nll_implicit_function_theorem_closure(
            &at(&plan, &minus),
            &population,
            &policy(),
        )
        .unwrap()
        .0
        .gradient
        .values;
        fd_gradients.push((g_plus, g_minus));
    }
    let scale = hessian
        .information
        .values
        .iter()
        .flatten()
        .fold(0.0f64, |a, b| a.max(b.abs()));
    for (i, (g_plus, g_minus)) in fd_gradients.iter().enumerate() {
        for j in 0..theta.len() {
            let fd = (g_plus[j] - g_minus[j]) / (2.0 * h);
            let exact = hessian.information.values[j][i];
            assert!(
                (fd - exact).abs() < 1e-5 * scale.max(1.0),
                "hessian ({}, {}): closure {exact} vs difference {fd}",
                names[j],
                names[i]
            );
        }
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_adjoint_gradient_and_the_matrix_free_product_agree_with_the_dense_closure() {
    let (plan, population) = setup();
    let (gradient, hessian) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy())
            .unwrap();
    let adjoint =
        population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy()).unwrap();
    for (a, d) in adjoint
        .gradient
        .gradient
        .values
        .iter()
        .zip(&gradient.gradient.values)
    {
        assert!(
            (a - d).abs() < 1e-8 * d.abs().max(1.0),
            "adjoint {a} vs dense {d}"
        );
    }
    let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
        &plan,
        &population,
        &policy(),
        None,
        HessianVectorScope::JointClosureOrder,
    )
    .unwrap();
    let n = gradient.gradient.values.len();
    for column in 0..n {
        let mut unit = vec![0.0; n];
        unit[column] = 1.0;
        let product = operator
            .apply_with_logdet_directional_trace(&unit)
            .unwrap()
            .hvp;
        for row in 0..n {
            let dense = hessian.information.values[row][column];
            assert!(
                (product[row] - dense).abs() < 1e-7 * dense.abs().max(1.0),
                "H v ({row}, {column}): {} vs dense {dense}",
                product[row]
            );
        }
    }
}
