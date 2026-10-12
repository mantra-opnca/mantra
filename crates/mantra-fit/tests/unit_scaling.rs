//! Issue #278: a fit does not depend on the units its parameters are written in.
//!
//! Each model below is rescaled by a power of two, so the rescaled model is the same model to
//! the bit wherever its numbers enter the likelihood. The fitters' metric rules used to compare
//! an information entry with one, or with the block's largest entry, whatever the units of the
//! coordinates involved; they are now applied in each coordinate's own chart unit
//! (`mantra_fit::chart_units`). `validation/positive_definiteness/README.md` has the table over
//! every optimizer and a wider range.

use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn population(bytes: &[u8]) -> SegmentedPopulation {
    mantra_data::compile_event_document(&mantra_data::load_event_document(bytes).unwrap().document)
        .unwrap()
}

/// Every `{"op": leaf, "id": id}` under `value` replaced by that leaf times `factor`.
fn scale_leaf(value: &mut Value, leaf: &str, ids: &[&str], factor: f64) {
    match value {
        Value::Object(map) => {
            let hit = map.get("op").and_then(Value::as_str) == Some(leaf)
                && map
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| ids.contains(&id));
            if hit {
                let original = Value::Object(map.clone());
                *value = json!({"op": "multiply", "args": [original, {"op": "constant", "value": factor}]});
            } else {
                for child in map.values_mut() {
                    scale_leaf(child, leaf, ids, factor);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                scale_leaf(item, leaf, ids, factor);
            }
        }
        _ => {}
    }
}

fn fit(package: &Value, people: &SegmentedPopulation, optimizer: OptimizerKind) -> FitResult {
    let plan = load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    fit_with_optimizer(
        optimizer,
        &plan,
        people,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap()
}

/// A `real`-domain covariate coefficient `b`, written as `2^k b` and read as `b * 2^-k`. Its
/// chart coordinate is the number itself, so its information is `4^-k` times what it was. At
/// `k = 30` that is under one, the metric ridge was an absolute `1e-6` beside an entry of
/// `1e-16`, and a default fit ended unconverged 4.1 nats above the same fit at `k = 0`; at
/// `k = -20` every other coordinate of the block was "negligible beside the largest" and the
/// block was replaced. The fit is now the same fit, to the bit of its objective.
#[test]
fn a_fit_does_not_depend_on_the_units_of_a_real_domain_coefficient() {
    let people = population(include_bytes!(
        "../../../validation/omega_sigma_leaves/fixtures/omega_covariate_effect.events.json"
    ));
    let model_in = |k: i32| {
        let mut package: Value = serde_json::from_slice(include_bytes!(
            "../../../validation/omega_sigma_leaves/fixtures/omega_covariate_effect_naive.model.json"
        ))
        .unwrap();
        let scale = 2f64.powi(k);
        let model = &mut package["scientific_model"];
        scale_leaf(
            &mut model["individual_parameters"],
            "fixed",
            &["b"],
            1.0 / scale,
        );
        for parameter in model["parameters"].as_array_mut().unwrap() {
            if parameter["id"] == "b" {
                parameter["value"] = json!(parameter["value"].as_f64().unwrap() * scale);
            }
        }
        package
    };
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Rbfgs] {
        let reference = fit(&model_in(0), &people, optimizer);
        assert!(reference.converged, "{optimizer:?}");
        for k in [-30, 30] {
            let rescaled = fit(&model_in(k), &people, optimizer);
            assert!(rescaled.converged, "{optimizer:?} at 2^{k}");
            assert_eq!(
                rescaled.iterations.len(),
                reference.iterations.len(),
                "{optimizer:?} at 2^{k}"
            );
            assert_eq!(
                rescaled.objective.to_bits(),
                reference.objective.to_bits(),
                "{optimizer:?} at 2^{k}: {} against {}",
                rescaled.objective,
                reference.objective
            );
            assert_eq!(
                rescaled.boundary_diagnostics, reference.boundary_diagnostics,
                "{optimizer:?} at 2^{k}"
            );
        }
    }
}

/// Every random effect written in units `2^-20` as large: Omega's factor is `2^-20 L` and each
/// individual parameter reads `eta * 2^20`. A strict-lower coordinate of the log-Cholesky chart
/// is then `2^-20` as large and its information `2^40` times larger, every logged-diagonal entry
/// fell under `1e-10` of the block's largest, and the Omega metric block was declared degenerate
/// and replaced at every assembly: a default fit ended unconverged, 4.9 nats high. A
/// strict-lower coordinate is in the units of its row's effect, and the comparison is now made
/// there.
///
/// The objective is not the same to the bit: `eta_tolerance` is a tolerance on the gradient with
/// respect to the random effects, in their units (issue #280), so a conditional mode is found
/// more precisely in smaller ones. That convention is the engine's and bounds this test: at
/// `2^-30` the default tolerance is below what that gradient resolves, every mode search stops
/// at the objective's resolution, and the fit says so in its diagnostics.
#[test]
fn a_fit_does_not_depend_on_the_random_effects_being_written_in_smaller_units() {
    let people = population(include_bytes!(
        "../../../validation/basic/fixtures/simple_population.events.json"
    ));
    let model_in = |k: i32| {
        let mut package: Value = serde_json::from_slice(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap();
        let scale = 2f64.powi(k);
        let model = &mut package["scientific_model"];
        scale_leaf(
            &mut model["individual_parameters"],
            "random_effect",
            &["ETA_CL", "ETA_V", "ETA_KA"],
            1.0 / scale,
        );
        let lower = [[0.23, 0.0, 0.0], [0.05, 0.17, 0.0], [0.03, 0.02, 0.27]];
        let block = model["random_effects"][0].as_object_mut().unwrap();
        block.remove("covariance");
        block.insert(
            "covariance_cholesky".into(),
            json!(lower
                .iter()
                .map(|row| row.iter().map(|v| v * scale).collect::<Vec<f64>>())
                .collect::<Vec<_>>()),
        );
        package
    };
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Rbfgs] {
        let reference = fit(&model_in(0), &people, optimizer);
        assert!(reference.converged, "{optimizer:?}");
        for k in [-10, -20] {
            let rescaled = fit(&model_in(k), &people, optimizer);
            assert!(rescaled.converged, "{optimizer:?} at 2^{k}");
            assert_eq!(
                rescaled.iterations.len(),
                reference.iterations.len(),
                "{optimizer:?} at 2^{k}"
            );
            assert!(
                (rescaled.objective - reference.objective).abs() < 1e-6,
                "{optimizer:?} at 2^{k}: {} against {}",
                rescaled.objective,
                reference.objective
            );
            assert!(
                rescaled.boundary_diagnostics.is_empty(),
                "{optimizer:?} at 2^{k}: {:?}",
                rescaled.boundary_diagnostics
            );
        }
    }
}
