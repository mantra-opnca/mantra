//! Issue #216: a curve trajectory in the single-level Laplace closures.
//!
//! The curve `q_i(t) = Q0 e^{b0} + D (1 - e^{-K e^{b1} t})` is read by the response's dynamics
//! (clearance) and by its own measurement endpoint (an output port). The dense closure's gradient
//! and Hessian over `[fixed; residual; omega]` are checked against central differences of the
//! population objective. The adjoint gradient and the matrix-free Hessian-vector product are
//! checked against the dense closure. The curve's own coordinates (`Q0`, `D`, `K`, the Omega
//! cells of `b0` and `b1`) and the structural exponent it couples to (`BWCL`) are all included,
//! so a curve whose parameters carry no derivative into the response fails here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure, HessianVectorScope,
    PopulationLaplaceHessianVectorOperator,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};

const MODEL: &str = include_str!(
    "../../../validation/covariate_trajectories/fixtures/exponential_curve_pk.model.json"
);
const EVENTS: &str = include_str!(
    "../../../validation/covariate_trajectories/fixtures/exponential_curve_pk.events.json"
);

fn setup() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(MODEL.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    let mut solver = GenericOdeSolverPolicy::default();
    solver.tolerances.rtol = 1e-12;
    solver.tolerances.atol = 1e-14;
    RuntimePolicy {
        eta_tolerance: 1e-12,
        eta_max_iterations: 500,
        generic_ode_solver: solver,
        ..RuntimePolicy::default()
    }
}

/// The plan at closure coordinates `theta = [fixed; residual; omega]`.
fn at(plan: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    let moved = plan.with_free_fixed_coordinates(&theta[..p]).unwrap();
    let moved = moved
        .with_free_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    moved.with_free_omega_coordinates(&theta[p + r..]).unwrap()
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
    for name in ["Q0", "D", "K", "BWCL"] {
        assert!(
            names.iter().any(|n| n.contains(name)),
            "{name} is a closure coordinate: {names:?}"
        );
    }
    let h = 1e-5;
    let mut gradients = Vec::new();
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
        let closure_gradient = |theta: &[f64]| {
            population_laplace_nll_implicit_function_theorem_closure(
                &at(&plan, theta),
                &population,
                &policy(),
            )
            .unwrap()
            .0
            .gradient
            .values
        };
        gradients.push((closure_gradient(&plus), closure_gradient(&minus)));
    }
    let scale = hessian
        .information
        .values
        .iter()
        .flatten()
        .fold(0.0f64, |a, b| a.max(b.abs()));
    for (i, (plus, minus)) in gradients.iter().enumerate() {
        for j in 0..theta.len() {
            let fd = (plus[j] - minus[j]) / (2.0 * h);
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
