//! MANTRA side of the issue #23 fixed-point comparison against FeRx.
//!
//! `ferx_fixed_point MODEL EVENTS [ETA]` evaluates the model at the parameters declared in MODEL
//! (the runner writes the comparison point into the model package; no fitting happens) and prints
//! one JSON document: per subject the conditional negative log density `Q_i`, its exact score and
//! Hessian in `eta` at the requested `eta` (`zero`, the default, or `mode`), the conditional mode
//! and its Laplace term, plus the population `LaplaceContinuous` objective, the exact
//! implicit-adjoint gradient and the observed negative Hessian of that objective.
//!
//! A model with an occasion-level block takes the occasion-aware path: the latent vector is
//! `[eta; kappa per occasion]`, `eta` in the output is that latent vector, and the population
//! gradient and observed Hessian are reported unavailable (`mantra-information` has no occasion
//! counterpart wired here).
//!
//! Run with: `cargo run --release -p mantra-api --example ferx_fixed_point -- MODEL EVENTS [zero|mode]`

use std::fs;

use mantra_data::compile_event_document;
use mantra_data::load_event_document;
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_joint_gradient_hessian,
    evaluate_subject_occasion_aware_laplace_detailed,
};
use mantra_engine::occasions::build_subject_schedule;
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
    // MANTRA_ODE_SOLVER=bdf|tsit45|esdirk34|rodas4|rodas4_jet applies one stepper at every derivative order;
    // MANTRA_ODE_SOLVER_{VALUE_ONLY,FIRST_ORDER,SECOND_ORDER,HIGHER_ORDER} then override a single order (issue #251).
    let parse_method = |name: &str| match name {
        "bdf" => GenericOdeSolverMethod::Bdf,
        "tsit45" => GenericOdeSolverMethod::Tsit45,
        "esdirk34" => GenericOdeSolverMethod::Esdirk34,
        "rodas4" => GenericOdeSolverMethod::Rodas4,
        "rodas4_jet" => GenericOdeSolverMethod::Rodas4Jet,
        other => panic!("unknown stepper {other}"),
    };
    if let Ok(name) = std::env::var("MANTRA_ODE_SOLVER") {
        let method = parse_method(&name);
        policy.generic_ode_solver = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
            ..GenericOdeSolverPolicy::default()
        };
    }
    for (variable, target) in [
        (
            "MANTRA_ODE_SOLVER_VALUE_ONLY",
            &mut policy.generic_ode_solver.value_only,
        ),
        (
            "MANTRA_ODE_SOLVER_FIRST_ORDER",
            &mut policy.generic_ode_solver.first_order,
        ),
        (
            "MANTRA_ODE_SOLVER_SECOND_ORDER",
            &mut policy.generic_ode_solver.second_order,
        ),
        (
            "MANTRA_ODE_SOLVER_HIGHER_ORDER",
            &mut policy.generic_ode_solver.higher_order,
        ),
    ] {
        if let Ok(name) = std::env::var(variable) {
            *target = parse_method(&name);
        }
    }
    // MANTRA_ODE_RTOL / MANTRA_ODE_ATOL / MANTRA_ODE_DERIV_ATOL_FACTOR override the generic_ode integrator tolerances (issues #251, #256).
    for (variable, target) in [
        (
            "MANTRA_ODE_RTOL",
            &mut policy.generic_ode_solver.tolerances.rtol,
        ),
        (
            "MANTRA_ODE_ATOL",
            &mut policy.generic_ode_solver.tolerances.atol,
        ),
        (
            "MANTRA_ODE_DERIV_ATOL_FACTOR",
            &mut policy.generic_ode_solver.tolerances.deriv_atol_factor,
        ),
    ] {
        if let Ok(text) = std::env::var(variable) {
            *target = text
                .parse()
                .unwrap_or_else(|_| panic!("{variable} must be a number"));
        }
    }
    policy
        .generic_ode_solver
        .tolerances
        .validate()
        .expect("generic_ode tolerances");
    if let Some(block) = plan.occasion_block.as_ref() {
        let mut subjects = Vec::new();
        let mut objective = 0.0;
        let mut ordered: Vec<_> = population.subjects.iter().collect();
        ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
        for subject in ordered {
            let schedule = build_subject_schedule(&block.rule, subject).expect("occasion schedule");
            let detailed = evaluate_subject_occasion_aware_laplace_detailed(
                &plan,
                subject,
                &schedule,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )
            .expect("occasion-aware Laplace");
            let mode = detailed.result.mode.clone();
            let latent = if eta_at == "mode" {
                mode.clone()
            } else {
                vec![0.0; mode.len()]
            };
            let (q, joint_score, joint_hessian) =
                conditional_nll_occasion_aware_joint_gradient_hessian(
                    &plan,
                    subject,
                    &schedule,
                    &latent,
                    policy.generic_ode_solver,
                )
                .expect("occasion-aware conditional nll gradient hessian");
            // The carrier is over [fixed_log; residual_log; eta; kappa...]; the latent block is the trailing
            // `latent.len()` coordinates and is algebraically the latent-only carrier (the engine pins this).
            let offset = joint_score.len() - latent.len();
            let score: Vec<f64> = joint_score[offset..].to_vec();
            let hessian: Vec<Vec<f64>> = joint_hessian[offset..]
                .iter()
                .map(|row| row[offset..].to_vec())
                .collect();
            objective += detailed.result.laplace_nll;
            subjects.push(json!({
                "subject": subject.subject,
                "n_records": subject.events.len(),
                "occasion_groups": schedule.group_count(),
                "eta": latent, "q": q, "score": score, "hessian": hessian,
                "mode": {
                    "eta": mode, "q": detailed.result.conditional_nll,
                    "laplace_nll": detailed.result.laplace_nll,
                    "log_det_hessian": detailed.result.hessian_log_determinant,
                    "iterations": detailed.result.iterations, "converged": detailed.result.converged,
                    "gradient_norm": detailed.result.gradient_norm,
                },
            }));
        }
        let reason = json!({"value": null, "unavailable_reason":
            "occasion-level model: the example reports per-subject quantities only"});
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "tool": "mantra",
                "objective_id": "laplace_exact_hessian_n1",
                "objective_name": "occasion_aware_joint_laplace",
                "objective": objective,
                "subjects": subjects,
                "population_gradient": reason,
                "observed_negative_hessian": reason,
            }))
            .unwrap()
        );
        return;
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
