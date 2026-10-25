//! Issue #302: the derivatives of a FREM plan with a categorical covariate.
//!
//! The plan is a mixture over its covariate's cells in which each subject is evaluated only
//! under the cells its observed category allows. The dense class-marginalized closure's gradient
//! and Hessian, over `[fixed (with the response-effect shifts); residual; omega; frem (with the
//! coordinate shifts); cell logits]`, are compared with central differences of the population
//! objective (`mantra_engine::evaluate_population`, the f64 Householder covariate term and the
//! engine's own restricted cell sum); the adjoint gradient with the dense one; the matrix-free
//! Hessian-vector product with the dense Hessian's columns. The fixture has subjects with an
//! observed category and subjects with a missing one.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::evaluate_population;
use mantra_information::{
    mixture_hessian_with_weight_coordinates,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached, MatrixFreeOperator,
    PopulationMixtureLaplaceHessianVectorOperator,
};
use mantra_manifolds::{CovarianceChart, ProbabilitySimplexPoint};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const MODEL: &str =
    include_str!("../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json");
const EVENTS: &str =
    include_str!("../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json");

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

fn dimensions(plan: &ExecutableModelPlan) -> (usize, usize, usize, usize) {
    (
        plan.free_fixed_coordinates().len(),
        plan.free_residual_log_coordinates().len(),
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap()
            .len(),
        plan.frem_coordinate_dimension(),
    )
}

/// The plan at `[fixed; residual; omega; frem; logits]`.
fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let (p, r, m, f) = dimensions(plan);
    let moved = plan.with_free_fixed_coordinates(&x[..p]).unwrap();
    let moved = moved
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap();
    let moved = moved
        .with_free_omega_coordinates(&x[p + r..p + r + m])
        .unwrap();
    let moved = moved
        .with_frem_coordinates(&x[p + r + m..p + r + m + f])
        .unwrap();
    let classes = plan.population_mixture.as_ref().unwrap().classes.len();
    let weights = ProbabilitySimplexPoint::from_coordinates(classes, &x[p + r + m + f..])
        .unwrap()
        .probabilities;
    moved.with_mixture_weights(weights).unwrap()
}

fn point(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x.extend(plan.frem_coordinates());
    let weights = plan.population_mixture.as_ref().unwrap().weights.values();
    x.extend(
        ProbabilitySimplexPoint::new(weights.to_vec())
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn objective(plan: &ExecutableModelPlan, population: &SegmentedPopulation, x: &[f64]) -> f64 {
    evaluate_population(&at(plan, x), population, &policy())
        .unwrap()
        .objective
        .unwrap()
}

/// The dense gradient and Hessian over `[theta; logits]`.
fn dense(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
        plan,
        population,
        &policy(),
        None,
    )
    .unwrap();
    let mut gradient = closure.gradient.gradient.values.clone();
    gradient.extend(closure.weight.as_ref().unwrap().gradient.iter());
    let hessian = mixture_hessian_with_weight_coordinates(plan, population, &closure)
        .unwrap()
        .information
        .values;
    (gradient, hessian)
}

#[test]
fn the_closure_matches_differences_of_the_restricted_cell_sum() {
    let (plan, population) = setup();
    let x = point(&plan);
    let (gradient, hessian) = dense(&plan, &population);
    assert_eq!(gradient.len(), x.len());
    // The shifts are coordinates: two of the fixed block, two of the FREM block.
    assert!(plan
        .frem_coordinate_labels()
        .iter()
        .any(|label| label == "frem_shift_D_RACE_B_WT"));
    let h = 1e-5;
    let mut columns = Vec::new();
    for i in 0..x.len() {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += h;
        minus[i] -= h;
        let fd = (objective(&plan, &population, &plus) - objective(&plan, &population, &minus))
            / (2.0 * h);
        assert!(
            (fd - gradient[i]).abs() < 2e-5 * gradient[i].abs().max(1.0),
            "gradient {i}: closure {} vs difference {fd}",
            gradient[i]
        );
        let (g_plus, _) = dense(&at(&plan, &plus), &population);
        let (g_minus, _) = dense(&at(&plan, &minus), &population);
        columns.push((g_plus, g_minus));
    }
    let scale = hessian.iter().flatten().fold(0.0f64, |a, b| a.max(b.abs()));
    for (i, (g_plus, g_minus)) in columns.iter().enumerate() {
        for j in 0..x.len() {
            let fd = (g_plus[j] - g_minus[j]) / (2.0 * h);
            assert!(
                (fd - hessian[j][i]).abs() < 1e-5 * scale,
                "Hessian ({j}, {i}): closure {} vs difference {fd}",
                hessian[j][i]
            );
        }
    }
}

#[test]
fn the_adjoint_gradient_and_the_hessian_vector_product_agree_with_the_dense_closure() {
    let (plan, population) = setup();
    let (gradient, hessian) = dense(&plan, &population);
    let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
        &plan,
        &population,
        &policy(),
    )
    .unwrap();
    let mut adjoint_gradient = adjoint.gradient.gradient.values.clone();
    adjoint_gradient.extend(adjoint.weight.as_ref().unwrap().gradient.iter());
    for (i, (a, d)) in adjoint_gradient.iter().zip(&gradient).enumerate() {
        assert!(
            (a - d).abs() < 1e-8 * d.abs().max(1.0),
            "{i}: adjoint {a} vs dense {d}"
        );
    }
    // The operator's coordinates are `[fixed; omega and frem; residual; logits]`.
    let (p, r, m, f) = dimensions(&plan);
    let operator =
        PopulationMixtureLaplaceHessianVectorOperator::new(&plan, &population, &policy()).unwrap();
    let n = gradient.len();
    assert_eq!(operator.dimension(), n);
    let closure_index = |i: usize| {
        if i < p {
            i
        } else if i < p + m + f {
            p + r + (i - p)
        } else if i < p + m + f + r {
            p + (i - p - m - f)
        } else {
            i
        }
    };
    let scale = hessian.iter().flatten().fold(0.0f64, |a, b| a.max(b.abs()));
    for i in 0..n {
        let mut unit = vec![0.0; n];
        unit[i] = 1.0;
        let column = operator.apply(&unit).unwrap();
        for (j, value) in column.iter().enumerate() {
            let dense = hessian[closure_index(j)][closure_index(i)];
            assert!(
                (value - dense).abs() < 1e-7 * scale,
                "({j}, {i}): operator {value} vs dense {dense}"
            );
        }
    }
}
