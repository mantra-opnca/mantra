//! Issue #256, after gate A: which stage of one `rtr` outer iteration makes which solves.
//!
//! Usage: rtr_stage_solves_bench MODEL EVENTS [--output report.json]
//!
//! Primes a `SubjectModeCache` with every subject's converged conditional mode, then counts the solves by order that each stage makes
//! when it is entered at that mode: a warm population evaluation, the Laplace closure (gradient and Hessian), and the three metric
//! blocks `assemble_metric` builds (fixed-effect eta-zero, Omega, residual). A stage that re-searches a mode it was handed converged pays
//! at least one second-order solve per subject to find that out; the table makes those visible. On-demand only.

use std::fs;

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::telemetry;
use mantra_engine::{evaluate_population_with_cache, SubjectModeCache};
use mantra_information::{
    expected_fim_eta_zero, expected_information_omega_log_cholesky_metric_cached,
    expected_information_residual_log_positive_metric_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn counts() -> Value {
    let mut map = serde_json::Map::new();
    for o in telemetry::snapshot()
        .by_order
        .iter()
        .filter(|o| o.solves > 0)
    {
        map.insert(o.order.clone(), json!(o.solves));
    }
    Value::Object(map)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: rtr_stage_solves_bench MODEL EVENTS [--output FILE]"
    );
    let plan = load_model_package(&fs::read(&args[0]).expect("read model"))
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(&fs::read(&args[1]).expect("read events"))
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");
    // The study measures the integrator, also on a model proved affine in its state (issue #139).
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    let mut cache = SubjectModeCache::new();
    let evaluation = evaluate_population_with_cache(&plan, &population, &policy, Some(&cache))
        .expect("evaluate population");
    cache.record_from_population(&evaluation);
    telemetry::enable();
    let step = 1e-6;
    let mut stages = Vec::new();
    let mut stage = |name: &str, run: &dyn Fn()| {
        telemetry::reset();
        run();
        stages.push(json!({"stage": name, "solves_by_order": counts()}));
    };
    stage("evaluate_population (warm)", &|| {
        evaluate_population_with_cache(&plan, &population, &policy, Some(&cache))
            .expect("evaluate");
    });
    stage("laplace closure (gradient and Hessian)", &|| {
        population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
            &plan,
            &population,
            &policy,
            Some(&cache),
        )
        .expect("closure");
    });
    stage("metric: fixed-effect eta-zero", &|| {
        expected_fim_eta_zero(&plan, &population, step, policy.generic_ode_solver)
            .expect("fixed metric");
    });
    stage("metric: Omega", &|| {
        expected_information_omega_log_cholesky_metric_cached(
            &plan,
            &population,
            &policy,
            step,
            Some(&cache),
        )
        .expect("omega metric");
    });
    stage("metric: residual", &|| {
        expected_information_residual_log_positive_metric_cached(
            &plan,
            &population,
            &policy,
            step,
            Some(&cache),
        )
        .expect("residual metric");
    });
    telemetry::disable();
    let report = json!({"subjects": population.subjects.len(), "stages": stages});
    let text = serde_json::to_string_pretty(&report).unwrap();
    match args.iter().position(|a| a == "--output") {
        Some(i) => fs::write(&args[i + 1], text).expect("write report"),
        None => println!("{text}"),
    }
}
