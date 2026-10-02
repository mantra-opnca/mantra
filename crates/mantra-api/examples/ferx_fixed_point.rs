//! MANTRA side of the issue #23 fixed-point comparison against FeRx.
//!
//! `ferx_fixed_point MODEL EVENTS [ETA]` evaluates the model at the parameters declared in MODEL
//! (the runner writes the comparison point into the model package; no fitting happens) and prints
//! one JSON document: per subject the conditional negative log density `Q_i`, its exact score and
//! Hessian in `eta` at the requested `eta` (`zero`, the default, or `mode`), the conditional mode
//! and its Laplace term, plus the population `LaplaceContinuous` objective, the exact
//! implicit-adjoint gradient and the observed negative Hessian of that objective.
//!
//! Run with: `cargo run --release -p mantra-api --example ferx_fixed_point -- MODEL EVENTS [zero|mode]`

use std::fs;

use mantra_data::compile_event_document;
use mantra_data::load_event_document;
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::{conditional_nll_gradient_hessian, evaluate_population};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient, population_observed_hessian,
};
use mantra_model::{
    load_model_package, GenericOdeSolverMethod, GenericOdeSolverPolicy, RuntimePolicy,
};
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: ferx_fixed_point MODEL EVENTS [zero|mode]"
    );
    let eta_at = args.get(2).map_or("zero", String::as_str);
    assert!(
        matches!(eta_at, "zero" | "mode"),
        "eta must be zero or mode"
    );

    let model_bytes = fs::read(&args[0]).expect("read model");
    let plan = load_model_package(&model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = fs::read(&args[1]).expect("read events");
    let document = load_event_document(&events_bytes)
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");

    let mut policy = RuntimePolicy::default();
    // MANTRA_ODE_SOLVER=bdf|tsit45|esdirk34|rodas4 applies one stepper at every derivative order.
    if let Ok(name) = std::env::var("MANTRA_ODE_SOLVER") {
        let method = match name.as_str() {
            "bdf" => GenericOdeSolverMethod::Bdf,
            "tsit45" => GenericOdeSolverMethod::Tsit45,
            "esdirk34" => GenericOdeSolverMethod::Esdirk34,
            "rodas4" => GenericOdeSolverMethod::Rodas4,
            other => panic!("unknown MANTRA_ODE_SOLVER {other}"),
        };
        policy.generic_ode_solver = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
        };
    }
    let evaluation = evaluate_population(&plan, &population, &policy).expect("evaluate population");
    let mut subjects = Vec::new();
    for (subject, evaluated) in population.subjects.iter().zip(&evaluation.subjects) {
        let eta: Vec<f64> = if eta_at == "mode" {
            evaluated.eta.clone()
        } else {
            vec![0.0; evaluated.eta.len()]
        };
        // Time-invariant covariates resolve per subject, as in `evaluate_population`.
        let subject_plan = plan
            .with_covariates(&resolve_subject_covariates(subject))
            .expect("bind subject covariates");
        let (q, score, hessian) = conditional_nll_gradient_hessian(
            &subject_plan,
            subject,
            &eta,
            policy.generic_ode_solver,
        )
        .expect("conditional nll gradient hessian");
        subjects.push(json!({
            "subject": evaluated.subject,
            "n_records": subject.events.len(),
            "eta": eta, "q": q, "score": score, "hessian": hessian,
            "mode": {
                "eta": evaluated.eta, "q": evaluated.conditional_nll,
                "laplace_nll": evaluated.laplace_nll,
                "log_det_hessian": evaluated.hessian_log_determinant,
                "iterations": evaluated.iterations, "converged": evaluated.converged,
                "gradient_norm": evaluated.gradient_norm,
            },
        }));
    }
    let gradient = population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy)
        .map(|g| serde_json::to_value(g).unwrap())
        .map_err(|e| e.to_string());
    let observed = population_observed_hessian(&plan, &population, &policy, 1e-4)
        .map(|h| serde_json::to_value(h).unwrap())
        .map_err(|e| e.to_string());
    let unavailable = |r: std::result::Result<serde_json::Value, String>| match r {
        Ok(v) => v,
        Err(reason) => json!({"value": null, "unavailable_reason": reason}),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "tool": "mantra",
            "objective_id": "laplace_exact_hessian_n1",
            "objective_name": evaluation.objective_name,
            "objective": evaluation.objective,
            "subjects": subjects,
            "population_gradient": unavailable(gradient),
            "observed_negative_hessian": unavailable(observed),
        }))
        .unwrap()
    );
}
