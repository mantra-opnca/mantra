//! Issue #308: the importance evaluation of a population mixture, against adaptive Gauss-Hermite
//! quadrature of the same marginal, a deterministic rule that shares no draw with it.

#[path = "support/population_mixture.rs"]
mod population_mixture;

use mantra_fit::{
    evaluate_importance_sampling, FitConfig, ImportanceSamplingPolicy, PopulationObjective,
};
use mantra_model::{MarginalApproximation, RuntimePolicy};
use population_mixture::{truth_population, two_class_mixture_model, CL_FAST, CL_SLOW};
use serde_json::json;

#[test]
fn the_estimate_is_the_mixture_marginal_by_quadrature() {
    // Clearances closer than the truth's, so that subjects have two plausible classes.
    let plan = two_class_mixture_model(
        1.6 * CL_SLOW,
        0.7 * CL_FAST,
        json!({"kind": "fixed", "values": [0.3, 0.7]}),
    );
    let mut population = truth_population(3);
    population.subjects.truncate(8);
    let policy = RuntimePolicy::default();
    let quadrature = mantra_engine::agq::evaluate_population_with_approximation(
        &plan,
        &population,
        &policy,
        MarginalApproximation::from_nodes(11).unwrap(),
        None,
        None,
    )
    .unwrap();
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 4000,
            ..ImportanceSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    let found = evaluate_importance_sampling(&plan, &population, &policy, &config).unwrap();
    let exact = quadrature.objective.unwrap();
    let (value, error) = (found.objective, found.standard_error);
    assert!(
        (value - exact).abs() < 4.0 * error + 1e-4,
        "{value} (se {error}) against {exact}"
    );
    for (subject, reference) in found.subjects.iter().zip(&quadrature.subjects) {
        let classes = &reference.mixture.as_ref().unwrap().classes;
        for (class, reference) in subject.classes.iter().zip(classes) {
            assert_eq!(class.class, reference.class);
            let apart = class.posterior_probability - reference.posterior_probability;
            assert!(apart.abs() < 0.05, "{class:?}");
        }
    }
}
