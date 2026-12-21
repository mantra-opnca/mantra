//! Issue #22, SDE slice 1: a population fit through the Kalman innovation law, its process- and
//! measurement-noise confounding report, and the record-level objectives that refuse the law by
//! name.

use mantra_data::SegmentedPopulation;
use mantra_engine::sde_simulation::{self, SdeGrid};
use mantra_engine::simulate::SimulationConfig;
use mantra_fit::{
    fit_first_order_gaussian, fit_with_optimizer, FitConfig, OptimizerKind, PopulationObjective,
};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const TIMES: [f64; 8] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0];
const SUBJECTS: usize = 40;

fn parameter(id: &str, value: f64, domain: &str, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn derived(id: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": "1"}, "expression": expression})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// Oral one-compartment, process noise on the central amount, observed as the amount.
fn package(ka: f64, k: f64, sw: f64, se: f64, omega: f64) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "oral-process-noise",
            "parameters": [
                parameter("KA", ka, "positive", "structural"),
                parameter("K", k, "positive", "structural"),
                parameter("SW", sw, "positive", "structural"),
                parameter("SE", se, "positive", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[omega]]}],
            "individual_parameters": [
                derived("KA_i", json!({"op": "fixed", "id": "KA"})),
                derived("K_i", times(
                    json!({"op": "fixed", "id": "K"}),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}))),
                derived("SW_i", json!({"op": "fixed", "id": "SW"})),
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Depot", "Central"],
                "derivatives": [
                    {"op": "negate", "arg": times(individual("KA_i"), state("Depot"))},
                    {"op": "subtract",
                     "left": times(individual("KA_i"), state("Depot")),
                     "right": times(individual("K_i"), state("Central"))},
                ],
                "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}},
                "process_noise": {"drivers": ["w"], "diffusion": {"Central": {"w": individual("SW_i")}}},
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SE"},
            }],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    })
}

fn compile(package: &Value) -> ExecutableModelPlan {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn events(values: Option<&[f64]>) -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for subject in 0..SUBJECTS {
        let id = format!("s{subject}");
        records.push(
            json!({"subject": id, "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "extravascular", "amount": 100.0}),
        );
        row += 1;
        for (index, time) in TIMES.iter().enumerate() {
            let value = values.map_or(0.0, |values| values[subject * TIMES.len() + index]);
            records.push(json!({"subject": id, "time": time, "source_row": row,
                "kind": "observation", "value": value}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document).unwrap()
}

/// A population simulated by Euler-Maruyama under the truth, on a fine grid.
fn simulated() -> SegmentedPopulation {
    let truth = compile(&package(1.2, 0.15, 3.0, 2.0, 0.09));
    let template = events(None);
    let config = SimulationConfig {
        seed: 20_261_222,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy {
        sde_grid: Some(SdeGrid::new(0.5, 6).unwrap()),
        ..RuntimePolicy::default()
    };
    let report =
        sde_simulation::simulate_population(&truth, &template, &config, &policy, "truth").unwrap();
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    let mut records = report.records;
    records.sort_by_key(|record| record.source_row);
    let values: Vec<f64> = records
        .iter()
        .map(|record| record.simulated_observation.unwrap())
        .collect();
    assert_eq!(values.len(), SUBJECTS * TIMES.len());
    events(Some(&values))
}

fn value(plan: &ExecutableModelPlan, id: &str) -> f64 {
    plan.fixed_parameter_values()
        .into_iter()
        .chain(plan.residual_parameter_values())
        .find(|(name, _)| name == id)
        .map(|(_, value)| value)
        .unwrap()
}

/// The Laplace fit through the Kalman law moves every parameter toward the truth from a start
/// away from it, and reports the process/measurement noise confounding by name.
#[test]
fn a_laplace_fit_through_the_kalman_law_reports_the_noise_confounding() {
    let population = simulated();
    let start = compile(&package(0.9, 0.2, 1.5, 3.0, 0.2));
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let fitted = fit.model.compile().unwrap();
    let estimates: Vec<(&str, f64, f64)> = [("KA", 1.2), ("K", 0.15), ("SW", 3.0), ("SE", 2.0)]
        .into_iter()
        .map(|(id, truth)| (id, value(&fitted, id), truth))
        .collect();
    eprintln!("converged {}; estimates {estimates:?}", fit.converged);
    assert!(fit.converged, "{:?}", fit.iterations.last());
    for (id, estimate, truth) in &estimates {
        let tolerance = if *id == "SW" { 0.5 } else { 0.25 };
        assert!(
            ((estimate - truth) / truth).abs() < tolerance,
            "{id}: {estimate} against {truth}"
        );
    }
    assert!(fit.process_noise_confounding_unavailable.is_none());
    let report = fit.process_noise_confounding.as_deref().unwrap();
    eprintln!(
        "confounding: {:?}; condition number {:?}",
        report.correlations, report.condition_number
    );
    assert_eq!(report.process_noise_parameters.len(), 1);
    assert_eq!(report.process_noise_parameters[0].0, "SW");
    assert_eq!(report.measurement_noise_parameters[0].0, "SE");
    assert_eq!(report.subjects, SUBJECTS);
    let correlation = report.correlations[0].correlation.unwrap();
    // Process and measurement noise compete for the same spread: negatively correlated.
    assert!(correlation < 0.0 && correlation > -1.0, "{correlation}");
    assert!(report.condition_number.unwrap() > 1.0);
    assert!(report.information.contains("sensitivity-filter"));
}

/// A fit of a plan without process noise has no confounding report.
#[test]
fn a_fit_without_process_noise_has_no_confounding_report() {
    let mut plain = package(1.2, 0.15, 3.0, 2.0, 0.09);
    plain["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("process_noise");
    let plan = compile(&plain);
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &events(Some(&[10.0; SUBJECTS * TIMES.len()])),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(fit.process_noise_confounding.is_none());
    assert!(fit.process_noise_confounding_unavailable.is_none());
}

/// The first-order laws linearize records independent given eta, so they refuse the law by name.
#[test]
fn first_order_objectives_refuse_the_kalman_law_by_name() {
    let plan = compile(&package(1.2, 0.15, 3.0, 2.0, 0.09));
    let population = events(Some(&[10.0; SUBJECTS * TIMES.len()]));
    for objective in [
        PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
        PopulationObjective::FirstOrderConditionalGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
    ] {
        let config = FitConfig {
            population_objective: objective,
            ..FitConfig::default()
        };
        let error =
            fit_first_order_gaussian(&plan, &population, &RuntimePolicy::default(), &config)
                .unwrap_err()
                .to_string();
        assert!(error.contains("Kalman innovation law"), "{error}");
    }
}
