//! A fit of individual records and arm means together, on a model with no group tier: it stops
//! stationary, and the arms move the estimate the way their means say.

use mantra_aggregation::fit::fit;
use mantra_aggregation::objective::Problem;
use mantra_aggregation::population::resolve;
use mantra_aggregation::request::{AggregationRequest, PopulationDescription};
use mantra_data::{compile_event_document, load_event_document};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The fixture's subjects with three arms added, whose means are `factor` times a typical
/// profile.
fn fitted(factor: f64) -> mantra_aggregation::report::FitReport {
    fitted_at(factor, 5)
}

fn fitted_at(factor: f64, order: usize) -> mantra_aggregation::report::FitReport {
    let plan = load_model_package(
        &std::fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let mut document: Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/basic/fixtures/simple_population.events.json"))
            .unwrap(),
    )
    .unwrap();
    document["summary_statistics"] = json!([{
        "id": "n", "value": {"type": "numeric", "unit": "1", "lower": 1.0},
        "missingness": {"policy": "forbidden"}
    }]);
    let records = document["records"].as_array_mut().unwrap();
    let mut row = records
        .iter()
        .map(|record| record["source_row"].as_u64().unwrap())
        .max()
        .unwrap();
    let mut arms = Vec::new();
    for arm in 0..3 {
        let subject = format!("arm-{arm}");
        row += 1;
        records.push(json!({
            "subject": subject, "time": 0.0, "order": 0, "source_row": row,
            "kind": "dose", "administration": "extravascular", "amount": 100.0
        }));
        for (time, mean) in [(1.0, 3.05), (4.0, 2.30), (12.0, 0.46)] {
            row += 1;
            records.push(json!({
                "subject": subject, "time": time, "order": null, "source_row": row,
                "kind": "aggregate_observation", "value": factor * mean,
                "statistics": {"n": 40.0}
            }));
        }
        arms.push(json!({
            "subject": subject,
            "law": {"kind": "none"},
            "provenance": {"kind": "known"},
            "sampling": "random_population",
            "repeated": "same_cohort"
        }));
    }
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let description: PopulationDescription = serde_json::from_value(json!({
        "schema_version": "mantra.population-description/v1alpha1",
        "arms": arms
    }))
    .unwrap();
    let request: AggregationRequest = serde_json::from_value(json!({
        "schema_version": "mantra.aggregation-request/v1alpha1",
        "method": {"kind": "gauss_hermite", "order": 3, "node_budget": 100},
        "sample_size": "n",
        "individual_rule": {"order": order}
    }))
    .unwrap();
    let data = resolve(&plan, &population, &description, &request).unwrap();
    let policy = RuntimePolicy::default();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let outcome = fit(&problem, &problem.start().unwrap()).unwrap();
    let report = &outcome.report;
    assert!(
        report.converged,
        "{} {:?}",
        report.stop, report.newton_decrement
    );
    assert!(report.value < report.start_value);
    assert!(report.newton_decrement.unwrap() < 1e-6);
    assert!(
        report.gradient_consistency.unwrap() < 1e-2,
        "{:?}",
        report.gradient_consistency
    );
    for coordinate in &report.coordinates {
        assert!(
            coordinate.standard_error.is_some_and(|se| se > 0.0),
            "{coordinate:?}"
        );
    }
    outcome.report
}

#[test]
fn a_mixed_fit_is_stationary_and_follows_the_arm_means() {
    let low = fitted(0.8);
    let high = fitted(1.25);
    // Concentrations scale as 1/V at a fixed CL/V and Ka: arms reporting higher means pull the
    // volume down.
    assert!(
        high.estimates.parameters["V"] < 0.9 * low.estimates.parameters["V"],
        "{:?} {:?}",
        high.estimates.parameters,
        low.estimates.parameters
    );
    assert_eq!(low.objective, "AggregateMomentGaussianNestedQuadrature");
    assert_eq!(low.arms, 3);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_estimate_does_not_depend_on_the_individual_rule() {
    let coarse = fitted_at(1.0, 5);
    let fine = fitted_at(1.0, 7);
    for (a, b) in coarse.coordinates.iter().zip(&fine.coordinates) {
        let unit = a.standard_error.unwrap();
        assert!((a.estimate - b.estimate).abs() < 0.01 * unit, "{a:?} {b:?}");
    }
}
