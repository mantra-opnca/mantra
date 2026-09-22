//! Step-size error grid for the population-level **full** `laplace_nll` implicit-function-theorem
//! closure (`population_laplace_nll_implicit_function_theorem_closure`, issue #27) against an
//! independent finite-difference oracle, for `validation/derivatives/`.
//!
//! The oracle re-optimizes every subject's conditional mode at each perturbed
//! `theta = [fixed_log; residual_log; omega_log_cholesky]` point and sums `laplace_nll` (the full
//! objective, log-determinant term included — unlike
//! `population_conditional_nll_closure_step_size_grid`'s oracle, which deliberately sums only
//! `conditional_nll`) — the same re-optimization idiom used throughout `validation/derivatives/`,
//! applied here to the full closure this issue completes.
//!
//! Run with `cargo run --release -p mantra-information --example
//! population_laplace_nll_closure_step_size_grid` and commit the regenerated
//! `validation/derivatives/reports/population_laplace_nll_closure_step_size_grid.json` whenever the
//! underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::evaluate_subject;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_manifolds::SpdPoint;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn apply_theta(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let d = model.eta_dimension();
    let (fixed_log, rest) = theta.split_at(p);
    let (residual_log, omega_coordinates) = rest.split_at(r);
    let updated = model
        .with_fixed_log_coordinates(fixed_log)
        .expect("apply fixed-log coordinates")
        .with_residual_log_coordinates(residual_log)
        .expect("apply residual-log coordinates");
    let omega = SpdPoint::from_coordinates(d, omega_coordinates)
        .expect("rebuild Omega from log-Cholesky coordinates")
        .matrix;
    updated.with_omega(&omega).expect("apply Omega")
}

fn main() {
    let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let policy = RuntimePolicy::default();

    let (gradient_decomposition, hessian_decomposition) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .expect("exact implicit-function-theorem closure");
    let exact_gradient = &gradient_decomposition.gradient.values;
    let exact_hessian = &hessian_decomposition.information.values;

    let mut theta0 = plan.fixed_log_coordinates();
    theta0.extend(plan.residual_log_coordinates());
    theta0.extend(
        SpdPoint::new(plan.omega.clone())
            .expect("Omega is SPD")
            .coordinates()
            .expect("Omega log-Cholesky coordinates"),
    );

    let population_laplace_nll = |theta: &[f64]| -> Result<f64, String> {
        let candidate = apply_theta(&plan, theta);
        population
            .subjects
            .iter()
            .map(|subject| {
                evaluate_subject(&candidate, subject, &policy)
                    .map(|evaluation| evaluation.laplace_nll)
                    .map_err(|error| error.to_string())
            })
            .sum()
    };

    let mut mode = String::from("smoke");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full"),
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    let steps = if mode == "smoke" {
        vec![1e-3, 1e-4, 1e-5]
    } else {
        vec![1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    };
    let mut rows = Vec::new();
    for &step in &steps {
        let (fd_gradient, fd_hessian) = mantra_reference::finite_difference_gradient_hessian(
            &theta0,
            step,
            &population_laplace_nll,
        )
        .expect("finite-difference oracle");
        let gradient_max_abs_error = exact_gradient
            .iter()
            .zip(&fd_gradient)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let hessian_max_abs_error = exact_hessian
            .iter()
            .flatten()
            .zip(fd_hessian.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "step={step:e} gradient_max_abs_error={gradient_max_abs_error:e} hessian_max_abs_error={hessian_max_abs_error:e}"
        );
        rows.push(serde_json::json!({
            "step": step,
            "gradient_max_abs_error": gradient_max_abs_error,
            "hessian_max_abs_error": hessian_max_abs_error,
        }));
    }

    let report = serde_json::json!({
        "description": "Step-size error grid: exact population-level full laplace_nll gradient/Hessian (population_laplace_nll_implicit_function_theorem_closure, step-independent) vs. an independent finite-difference oracle that re-optimizes every subject's conditional mode at each perturbed theta = [fixed_log; residual_log; omega_log_cholesky] and sums laplace_nll (conditional_nll plus the log-determinant term).",
        "fixture": "fixtures/one_compartment_oral.model.json + fixtures/one_compartment_oral.events.json",
        "theta_parameters": gradient_decomposition.gradient.parameters,
        "theta": theta0,
        "rows": rows,
    });
    let path = "validation/derivatives/reports/population_laplace_nll_closure_step_size_grid.json";
    fs::create_dir_all("validation/derivatives/reports").expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
