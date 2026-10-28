//! The preregistered comparison of the `PriorMomentGaussianContinuous` pilot (issue #222,
//! `validation/prior_moment_gaussian/preregistration.json`).
//!
//! `cargo run --release -p mantra-fit --example prior_moment_pilot -- TASK.json`
//!
//! One task is one replicate of one scenario: the true package, the starting package, the fitted
//! cohort's events and the held-out cohort's (all written by `validation/scripts/
//! prior_moment_pilot.py`, which draws the data independently of the engine). It prints one JSON
//! document: each objective's per-subject terms at the truth, the reference marginal and its
//! resolution check, every method's fit from the start (estimates, standard errors, convergence,
//! single-thread time), and the reference marginal of the held-out cohort at each method's
//! estimates. Every fit runs on one thread, so the times compare.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::agq::evaluate_population_with_approximation;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_first_order_gaussian, fit_with_optimizer, FitConfig,
    OptimizerKind, ParameterUncertaintyRequest, PopulationObjective,
};
use mantra_information::first_order_gaussian::{gaussian_law_evaluation, GaussianLaw};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::prior_moment_gaussian::PriorMomentRule;
use mantra_information::{FirstOrderInformationVariant, FirstOrderWant};
use mantra_model::{
    load_model_package, ExecutableModelPlan, MarginalApproximation, ModelPackage, RuntimePolicy,
};
use serde_json::{json, Value};
use std::time::Instant;

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(1),
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    }
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

fn population(path: &str) -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(path).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn laws() -> Vec<(&'static str, GaussianLaw)> {
    vec![
        ("FO", GaussianLaw::Linearized(LinearizationPoint::Zero)),
        (
            "CFO",
            GaussianLaw::Linearized(LinearizationPoint::ConditionalMode),
        ),
        (
            "PM3",
            GaussianLaw::PriorMoment(PriorMomentRule::new(3).unwrap()),
        ),
        (
            "PM5",
            GaussianLaw::PriorMoment(PriorMomentRule::new(5).unwrap()),
        ),
    ]
}

/// Each subject's term of a marginal approximation, `null` for a failed subject.
fn marginal_terms(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    approximation: MarginalApproximation,
) -> Value {
    match evaluate_population_with_approximation(
        plan,
        population,
        &policy(),
        approximation,
        None,
        None,
    ) {
        Ok(evaluation) => json!({
            "objective": evaluation.objective,
            "subjects": evaluation.subjects.iter().map(|s| json!([s.subject.0, s.laplace_nll])).collect::<Vec<_>>(),
            "failed_subjects": evaluation.failures.iter().map(|f| f.subject.0.clone()).collect::<Vec<_>>(),
        }),
        Err(error) => json!({"error": error.to_string()}),
    }
}

fn law_terms(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    law: GaussianLaw,
) -> Value {
    match gaussian_law_evaluation(
        plan,
        population,
        law,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &policy(),
    ) {
        Ok(evaluation) => json!({
            "objective": evaluation.value,
            "subjects": evaluation.subjects.iter().map(|s| json!([s.subject.0, s.value])).collect::<Vec<_>>(),
            "failed_subjects": evaluation.failures.iter().map(|f| json!([f.subject.0, f.message])).collect::<Vec<_>>(),
        }),
        Err(error) => json!({"error": error.to_string()}),
    }
}

/// A fit's estimates and standard errors on the natural scale, read from any uncertainty report
/// that lists `parameter_summaries` (the marginal fit's and the Gaussian laws' share the shape).
fn summaries(report: &impl serde::Serialize) -> Value {
    let value = serde_json::to_value(report).unwrap();
    Value::Array(
        value["parameter_summaries"]
            .as_array()
            .map(|list| {
                list.iter()
                    .map(|s| {
                        json!({
                            "parameter": s["descriptor"]["parameter"],
                            "estimate": s["natural"]["estimate"],
                            "standard_error": s["natural"]["standard_deviation"],
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
    )
}

fn main() {
    let task: Value =
        serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let text = |key: &str| task[key].as_str().unwrap().to_string();
    let truth = package(&text("truth_model")).compile().unwrap();
    let start_package = package(&text("start_model"));
    let start = start_package.compile().unwrap();
    let fitted = population(&text("events"));
    let held_out = population(&text("held_out_events"));
    let n_ref = task["n_ref"].as_u64().unwrap() as usize;
    let reference = MarginalApproximation::from_nodes(n_ref).unwrap();
    let finer = MarginalApproximation::from_nodes(n_ref + 2).unwrap();

    // Per-subject terms at the truth.
    let mut at_truth = serde_json::Map::new();
    at_truth.insert("REF".into(), marginal_terms(&truth, &fitted, reference));
    at_truth.insert("REF_FINER".into(), marginal_terms(&truth, &fitted, finer));
    at_truth.insert(
        "LAP".into(),
        marginal_terms(&truth, &fitted, MarginalApproximation::LaplaceContinuous),
    );
    for (name, law) in laws() {
        at_truth.insert(name.into(), law_terms(&truth, &fitted, law));
    }

    // Fits from the start.
    let mut fits = serde_json::Map::new();
    for (name, law) in laws() {
        let objective = PopulationObjective::of_law(law, FirstOrderInformationVariant::Full);
        let config = FitConfig {
            max_iterations: 300,
            population_objective: objective,
            ..FitConfig::default()
        };
        let clock = Instant::now();
        let fit = fit_first_order_gaussian(&start, &fitted, &policy(), &config);
        let seconds = clock.elapsed().as_secs_f64();
        let entry = match fit {
            Ok(fit) => {
                let held = fit
                    .model
                    .compile()
                    .map(|plan| marginal_terms(&plan, &held_out, reference))
                    .unwrap_or_else(|e| json!({"error": e.to_string()}));
                json!({
                    "converged": fit.converged,
                    "objective": fit.objective,
                    "iterations": fit.iterations.len(),
                    "wall_seconds": seconds,
                    "qualified": fit.uncertainty.as_ref().map(|u| u.qualified),
                    "parameters": fit.uncertainty.as_ref().map(summaries),
                    "values": fit.model.parameters.iter().map(|p| json!([p.id.0, p.value])).collect::<Vec<_>>(),
                    "omega": fit.model.random_effects[0].covariance,
                    "held_out": held,
                })
            }
            Err(error) => json!({"error": error.to_string(), "wall_seconds": seconds}),
        };
        fits.insert(name.into(), entry);
    }
    let config = FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    };
    let clock = Instant::now();
    let laplace = fit_with_optimizer(OptimizerKind::Rtr, &start, &fitted, &policy(), &config);
    let seconds = clock.elapsed().as_secs_f64();
    let entry = match laplace {
        Ok(fit) => {
            let report = estimate_parameter_uncertainty(
                &start_package,
                &fit,
                &fitted,
                &policy(),
                &ParameterUncertaintyRequest::default(),
            );
            let held = fit
                .model
                .compile()
                .map(|plan| marginal_terms(&plan, &held_out, reference))
                .unwrap_or_else(|e| json!({"error": e.to_string()}));
            json!({
                "converged": fit.converged,
                "objective": fit.objective,
                "iterations": fit.iterations.len(),
                "wall_seconds": seconds,
                "qualified": report.as_ref().ok().map(|r| r.qualification.qualified),
                "parameters": report.as_ref().ok().map(summaries),
                "values": fit.model.parameters.iter().map(|p| json!([p.id.0, p.value])).collect::<Vec<_>>(),
                "omega": fit.model.random_effects[0].covariance,
                "held_out": held,
            })
        }
        Err(error) => json!({"error": error.to_string(), "wall_seconds": seconds}),
    };
    fits.insert("LAP".into(), entry);
    println!(
        "{}",
        json!({
            "scenario": task["scenario"],
            "replicate": task["replicate"],
            "n_ref": n_ref,
            "at_truth": at_truth,
            "fits": fits,
        })
    );
}
