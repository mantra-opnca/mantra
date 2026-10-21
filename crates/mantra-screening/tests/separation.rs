//! The quadratic separation of predicted laws (issue #50) against its own definition computed by
//! hand from the engine's predictions, and its refusal of a law outside the normal family.

mod support;

use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_model::{load_model_package, ModelPackage};
use mantra_screening::separation::separation;
use mantra_screening::StageStatus;
use serde_json::Value;
use support::*;

fn package_with(edit: impl Fn(&mut Value)) -> ModelPackage {
    let mut value: Value = serde_json::from_slice(&base_model_bytes()).unwrap();
    edit(&mut value);
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
}

#[test]
fn the_separation_is_the_sum_of_squared_standardized_mean_differences_under_each_law() {
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let b = package_with(|v| {
        v["scientific_model"]["parameters"][1]["value"] = serde_json::json!(40.0); // V doubled
        v["scientific_model"]["parameters"][3]["value"] = serde_json::json!(0.2);
        // SIGMA_ADD
    });
    let plan_a = a.compile().unwrap();
    let plan_b = b.compile().unwrap();
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let pair = separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");

    // By hand: predictions at eta = 0, the normal family's 1/variance under each law.
    let (mut sum_a, mut sum_b, mut records) = (0.0, 0.0, 0u64);
    for subject in &population.subjects {
        let pa = simulate_subject(&plan_a, subject, &[0.0; 3], solver).unwrap();
        let pb = simulate_subject(&plan_b, subject, &[0.0; 3], solver).unwrap();
        for (x, y) in pa.iter().zip(&pb) {
            assert_eq!(x.source_row, y.source_row);
            if x.record_state != PredictionRecordState::Observed {
                continue;
            }
            let d = x.prediction - y.prediction;
            let var_a = plan_a.endpoint_residual(0).variance(x.prediction, None);
            let var_b = plan_b.endpoint_residual(0).variance(y.prediction, None);
            sum_a += d * d / var_a;
            sum_b += d * d / var_b;
            records += 1;
        }
    }
    assert_eq!(pair.records_summed, records);
    assert!((pair.under_law_of_a.unwrap() - sum_a).abs() <= 1e-9 * sum_a.max(1.0));
    assert!((pair.under_law_of_b.unwrap() - sum_b).abs() <= 1e-9 * sum_b.max(1.0));
    let minimum = pair.minimum.unwrap();
    assert!((minimum - sum_a.min(sum_b)).abs() <= 1e-9 * minimum.max(1.0));
    assert!(sum_a > 0.0 && sum_a != sum_b);
    // Symmetric in the pair up to the law each sum is taken under.
    let swapped = separation("b", "a", &plan_b, &plan_a, &population, solver);
    assert_eq!(swapped.under_law_of_a, pair.under_law_of_b);
    assert_eq!(swapped.minimum, pair.minimum);
    // The same law gives zero.
    let same = separation("a", "a", &plan_a, &plan_a, &population, solver);
    assert_eq!(same.minimum, Some(0.0));
}

#[test]
fn a_law_outside_the_normal_family_is_unsupported_by_name() {
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let log_normal = package_with(|v| {
        v["scientific_model"]["endpoints"][0]["likelihood"] =
            serde_json::json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"});
        v["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "SIGMA_ADD");
    });
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let pair = separation(
        "a",
        "ln",
        &a.compile().unwrap(),
        &log_normal.compile().unwrap(),
        &population,
        solver,
    );
    assert_eq!(pair.status, StageStatus::Unsupported);
    assert_eq!(
        pair.reason.as_deref(),
        Some("observation_law_not_normal_family")
    );
    assert!(pair.minimum.is_none());
}
