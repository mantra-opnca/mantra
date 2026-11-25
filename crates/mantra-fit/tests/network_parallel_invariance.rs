//! Issue #103: a fit of a model with networks gives the same bytes at 1, 2 and 8 threads, through
//! both gradient realizations (`network_reverse` for a network of covariates, `network_forward` for
//! one in a `generic_ode` right-hand side) and the parameter uncertainty conditional on the weights.
//!
//! A thread count is runtime policy and changes no bit of a result. What makes that true here is
//! that every per-subject gradient, weight block included, is computed on its own and summed in
//! subject order through `mantra_exec::reduce::Accumulator`; a sum taken in the order workers
//! finish, or chunked by thread, fails every test below (summing the subjects in reverse whenever
//! more than one thread is asked for moves both fits in their last bits).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, GradientRealization,
    OptimizerKind, ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const THREADS: [usize; 3] = [1, 2, 8];

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

/// A result as bytes, without what a thread count or a clock is recorded in (a report records
/// the runtime policy it ran under).
fn bytes(value: &impl serde::Serialize) -> String {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("execution");
                map.remove("wall_seconds");
                map.remove("total_wall_seconds");
                if let Some(Value::Object(policy)) = map.get_mut("runtime_policy") {
                    policy.remove("num_threads");
                }
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(value).unwrap();
    strip(&mut value);
    serde_json::to_string(&value).unwrap()
}

/// A fixture, its events cut to the first `subjects` subjects where given.
fn fixture(stem: &str, subjects: Option<usize>) -> (ModelPackage, SegmentedPopulation) {
    let read = |name: String| {
        std::fs::read(format!(
            "{}/../../fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let package = load_model_package(&read(format!("{stem}.model.json")))
        .unwrap()
        .package;
    let mut events: Value = serde_json::from_slice(&read(format!("{stem}.events.json"))).unwrap();
    if let Some(count) = subjects {
        let records = events["records"].as_array_mut().unwrap();
        let mut kept: Vec<String> = Vec::new();
        records.retain(|record| {
            let id = record["subject"].as_str().unwrap().to_string();
            if !kept.contains(&id) && kept.len() < count {
                kept.push(id.clone());
            }
            kept.contains(&id)
        });
        assert_eq!(kept.len(), count);
    }
    let events = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    (package, compile_event_document(&events.document).unwrap())
}

/// The weight penalty the studies fit under: an independent `normal(0, 1)` on every weight's chart.
fn weight_penalty(package: &ModelPackage) -> PopulationPriorDocument {
    let factors: Vec<Value> = package
        .scientific_model
        .networks
        .iter()
        .flat_map(|network| network.parameters())
        .map(|id| {
            json!({"kind": "scalar", "parameter": id.0, "measure": "chart",
                   "chart": "identity_euclidean",
                   "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}})
        })
        .collect();
    serde_json::from_value(json!({"schema_version": "mantra.population-prior/v1alpha1",
                                  "factors": factors}))
    .unwrap()
}

/// A roughness penalty on the covariate example's network (issue #103): its output's curvature
/// along both inputs, with a ridge on every weight.
fn roughness_penalty() -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [{"kind": "network_roughness", "network": "EFF", "output": "EFFECT",
                     "lines": [{"input": "WT", "from": 45.0, "to": 100.0, "points": 9},
                               {"input": "AGE", "from": 20.0, "to": 75.0, "points": 9}],
                     "tau": 0.3, "weight_sd": 3.0}]
    }))
    .unwrap()
}

/// An L-BFGS fit under `prior` (the weight penalty by default) and its default uncertainty report
/// (conditional on the weights), as bytes, at each thread count; the fit at one thread is
/// returned for its own checks.
fn invariant_fit(stem: &str, subjects: Option<usize>, max_iterations: usize) -> FitResult {
    invariant_fit_under(stem, subjects, max_iterations, None)
}

fn invariant_fit_under(
    stem: &str,
    subjects: Option<usize>,
    max_iterations: usize,
    prior: Option<PopulationPriorDocument>,
) -> FitResult {
    let (package, population) = fixture(stem, subjects);
    let plan = package.compile().unwrap();
    let config = FitConfig {
        max_iterations,
        population_prior: Some(Box::new(prior.unwrap_or_else(|| weight_penalty(&package)))),
        ..FitConfig::default()
    };
    let run = |policy: &RuntimePolicy| {
        let fit =
            fit_with_optimizer(OptimizerKind::Lbfgs, &plan, &population, policy, &config).unwrap();
        let report = estimate_parameter_uncertainty(
            &package,
            &fit,
            &population,
            policy,
            &ParameterUncertaintyRequest::default(),
        )
        .unwrap();
        assert!(report.conditional_on_network_weights.is_some());
        (bytes(&fit), bytes(&report), fit)
    };
    let (fit_bytes, report_bytes, fit) = run(&threads(THREADS[0]));
    for count in &THREADS[1..] {
        let (other_fit, other_report, _) = run(&threads(*count));
        assert_eq!(fit_bytes, other_fit, "{stem}: fit at {count} threads");
        assert_eq!(
            report_bytes, other_report,
            "{stem}: report at {count} threads"
        );
    }
    // The fit moved: an invariant start is no evidence.
    assert!(fit.iterations.len() > 1, "{stem}");
    assert!(fit.objective < fit.iterations[0].objective, "{stem}");
    fit
}

#[test]
fn a_covariate_network_fit_is_thread_invariant() {
    let fit = invariant_fit("neural_covariate", None, 12);
    assert_eq!(
        fit.gradient_realization,
        Some(GradientRealization::NetworkReverse)
    );
}

#[test]
fn a_network_in_the_dynamics_fit_is_thread_invariant() {
    // Four of the example's sixteen subjects: the debug build takes about 20 s per thread count on
    // all of them, and four are enough for a reordered sum to show.
    let fit = invariant_fit("neural_hybrid_ode", Some(4), 2);
    assert_eq!(
        fit.gradient_realization,
        Some(GradientRealization::NetworkForward)
    );
}

#[test]
fn a_covariate_network_fit_under_a_roughness_prior_is_thread_invariant() {
    // The roughness factor is evaluated serially, outside every parallel region; a fit that reads
    // it at every step must still give the same bytes at every thread count.
    let fit = invariant_fit_under("neural_covariate", None, 12, Some(roughness_penalty()));
    let record = fit.population_prior.as_ref().unwrap();
    assert_eq!(record.factors[0].kind, "network_roughness");
    assert!(!record.factors[0].normalized);
    assert!(record.components.population_prior.is_finite());
}
