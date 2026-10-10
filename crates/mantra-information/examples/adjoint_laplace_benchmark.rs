use mantra_data::{compile_events, load_event_document};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

fn combinations_with_replacement(n: usize, order: usize) -> usize {
    let mut value = 1usize;
    for k in 1..=order {
        value = value * (n + k - 1) / k;
    }
    value
}

/// Validation-only exact forward differentiation of a fixed scalar Newton trace for
/// Q(eta, theta) = (eta - theta)^2 / 2 + eta^4 / 10. This intentionally does not call the
/// production conditional-mode or adjoint implementation.
fn unrolled_newton_gradient(theta: f64, steps: usize) -> (f64, f64) {
    let mut eta = 0.25;
    let mut eta_theta = 0.0;
    for _ in 0..steps {
        let gradient = eta - theta + 0.4 * eta.powi(3);
        let hessian = 1.0 + 1.2 * eta.powi(2);
        let gradient_theta = hessian * eta_theta - 1.0;
        let hessian_theta = 2.4 * eta * eta_theta;
        eta_theta -= (gradient_theta * hessian - gradient * hessian_theta) / hessian.powi(2);
        eta -= gradient / hessian;
    }
    let gradient = eta - theta + 0.4 * eta.powi(3);
    let hessian = 1.0 + 1.2 * eta.powi(2);
    let profiled_gradient = theta - eta + (gradient + 1.2 * eta / hessian) * eta_theta;
    (profiled_gradient, gradient.abs())
}

fn synthetic_implicit_gradient(theta: f64) -> f64 {
    let mut eta = 0.25;
    for _ in 0..64 {
        let gradient = eta - theta + 0.4 * eta.powi(3);
        let hessian = 1.0 + 1.2 * eta.powi(2);
        eta -= gradient / hessian;
    }
    let hessian = 1.0 + 1.2 * eta.powi(2);
    theta - eta + 1.2 * eta / hessian.powi(2)
}

fn synthetic_steps_for_tolerance(theta: f64, tolerance: f64) -> usize {
    let mut eta = 0.25;
    for steps in 0..64 {
        let gradient = eta - theta + 0.4 * eta.powi(3);
        if gradient.abs() <= tolerance {
            return steps;
        }
        eta -= gradient / (1.0 + 1.2 * eta.powi(2));
    }
    64
}

fn main() {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let model = package.compile().unwrap();
    let events = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    let population = compile_events(&events.records).unwrap();
    let mut repeats = 2u32;
    // The evidence tier this run is labelled as: `--mode` states it, a bare `--repeats` is `custom`.
    let mut mode = String::from("custom");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repeats" => {
                repeats = args
                    .next()
                    .expect("--repeats expects an integer")
                    .parse()
                    .expect("valid integer for --repeats")
            }
            "--mode" => {
                mode = args.next().expect("--mode expects smoke|full");
                assert!(
                    mode == "smoke" || mode == "full",
                    "--mode expects smoke|full, got '{mode}'"
                );
                repeats = if mode == "smoke" { 2 } else { 10 };
            }
            other => panic!("unknown argument '{other}'"),
        }
    }

    let policy = RuntimePolicy::default();
    let full =
        population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)
            .unwrap();
    let adjoint =
        population_laplace_nll_implicit_adjoint_gradient(&model, &population, &policy).unwrap();
    let max_abs_difference = full
        .0
        .gradient
        .values
        .iter()
        .zip(&adjoint.gradient.gradient.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let start = Instant::now();
    for _ in 0..repeats {
        black_box(
            population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)
                .unwrap(),
        );
    }
    let full_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeats);
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(
            population_laplace_nll_implicit_adjoint_gradient(&model, &population, &policy).unwrap(),
        );
    }
    let adjoint_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeats);

    let joint_dimension = model.fixed_parameter_ids.len()
        + model.residual_parameter_ids().len()
        + model.eta_dimension();
    let order3 = combinations_with_replacement(joint_dimension, 3);
    let order4 = combinations_with_replacement(joint_dimension, 4);
    let synthetic_theta = 0.8;
    let synthetic_implicit = synthetic_implicit_gradient(synthetic_theta);
    let unroll_grid: Vec<_> = [1usize, 2, 4, 8, 16]
        .into_iter()
        .map(|steps| {
            let (gradient, stationarity_residual) =
                unrolled_newton_gradient(synthetic_theta, steps);
            json!({
                "newton_steps": steps,
                "gradient": gradient,
                "absolute_error_vs_implicit": (gradient - synthetic_implicit).abs(),
                "mode_stationarity_residual": stationarity_residual
            })
        })
        .collect();
    let unroll_tolerance_grid: Vec<_> = [1e-1_f64, 1e-3, 1e-6, 1e-10]
        .into_iter()
        .map(|tolerance| {
            let steps = synthetic_steps_for_tolerance(synthetic_theta, tolerance);
            let (gradient, stationarity_residual) =
                unrolled_newton_gradient(synthetic_theta, steps);
            json!({
                "mode_tolerance": tolerance,
                "realized_newton_steps": steps,
                "gradient": gradient,
                "absolute_error_vs_implicit": (gradient - synthetic_implicit).abs(),
                "mode_stationarity_residual": stationarity_residual
            })
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": "mantra.validation/adjoint-laplace/v1alpha1",
            "mode": mode,
            "fixture": "one_compartment_oral",
            "subjects": population.subjects.len(),
            "joint_derivative_dimension": joint_dimension,
            "repeats": repeats,
            "full_ift_gradient_hessian_mean_ms": full_ms,
            "implicit_adjoint_gradient_mean_ms": adjoint_ms,
            "gradient_speedup": full_ms / adjoint_ms,
            "max_abs_gradient_difference": max_abs_difference,
            "max_adjoint_solve_relative_residual": adjoint.max_adjoint_solve_relative_residual,
            "canonical_third_order_scalars": order3,
            "canonical_fourth_order_scalars_avoided": order4,
            "highest_derivative_storage_ratio_full_over_adjoint":
                (order3 + order4) as f64 / order3 as f64,
            "validation_only_full_unroll": {
                "fixture": "scalar_quartic_conditional_objective",
                "theta": synthetic_theta,
                "implicit_gradient": synthetic_implicit,
                "iteration_grid": unroll_grid,
                "mode_tolerance_grid": unroll_tolerance_grid,
                "interpretation": "Exact forward differentiation of each frozen Newton trace; disagreement tracks the mode stationarity residual and demonstrates iteration-path dependence."
            },
            "notes": [
                "Both methods differentiate the identical LaplaceContinuous objective.",
                "The adjoint path computes no population Hessian and carries derivatives only through order three.",
                "Timing is fixture evidence, not a universal performance claim."
            ]
        }))
        .unwrap()
    );
}
