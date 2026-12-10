//! Issue #387: the trajectory-driven hazard model shared by `time_to_event_recovery` and the
//! `tte_trajectory_evidence` example.
//!
//! A bolus into one compartment eliminating at `K exp(ETA_K)`, observed in its amount with a
//! proportional error, and a hazard affine in the amount, `h = H0 + B A`, declared once as the
//! `EVENT` endpoint's prediction (`time_to_event`, follow-up ended by the subject's `FU`).
#![allow(dead_code)]

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulatedRecord, SimulationConfig};
use mantra_information::construct_replicate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

/// The end of follow-up, h.
pub const FOLLOW_UP: f64 = 48.0;
/// The bolus, mg.
pub const DOSE: f64 = 100.0;
/// The variance of `ETA_K`.
pub const OMEGA: f64 = 0.1;

pub const TRUTH: [(&str, f64); 4] = [("K", 0.3), ("H0", 0.02), ("B", 0.004), ("PROP", 0.1)];

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

/// The package; `trajectory` false holds the hazard constant at `H0`.
pub fn plan(trajectory: bool) -> ExecutableModelPlan {
    let hazard = if trajectory {
        json!({"op": "add", "args": [fixed("H0"),
            {"op": "multiply", "args": [fixed("B"), {"op": "state", "id": "A"}]}]})
    } else {
        fixed("H0")
    };
    let mut parameters = vec![
        json!({"id": "K", "value": 0.3, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "H0", "value": 0.02, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
    ];
    if trajectory {
        parameters.push(json!({"id": "B", "value": 0.004, "unit": {"symbol": "1/(mg.h)"}, "domain": "positive", "role": "structural"}));
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "trajectory-hazard-recovery",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[OMEGA]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [fixed("K"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "multiply", "args": [
                    {"op": "negate", "arg": {"op": "individual", "id": "K_i"}},
                    {"op": "state", "id": "A"}]}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [{"id": "HAZ", "expression": hazard}]},
            "endpoints": [
                {"id": "AMT", "component": "PK", "prediction": {"compartment": {"id": "A"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"}},
                {"id": "EVENT", "component": "PK", "prediction": {"output": {"id": "HAZ"}},
                 "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}}]
        }
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `subjects` subjects: a 100 mg bolus, amounts at 0.5 to 8 h, follow-up to 48 h, and an event
/// record whose time the simulation draws.
pub fn template(subjects: usize) -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    let mut next = || {
        row += 1;
        row
    };
    for subject in 0..subjects {
        let id = format!("s{subject}");
        records.push(
            json!({"subject": id, "time": 0.0, "order": 0, "source_row": next(),
            "kind": "dose", "administration": "iv", "amount": DOSE}),
        );
        records.push(
            json!({"subject": id, "time": 0.0, "order": null, "source_row": next(),
            "kind": "covariate_value", "covariate": "FU", "value": FOLLOW_UP}),
        );
        for time in [0.5, 1.0, 2.0, 4.0, 8.0] {
            records.push(json!({"subject": id, "time": time, "order": null,
                "source_row": next(), "kind": "observation", "value": 1.0, "endpoint": "AMT"}));
        }
        records.push(
            json!({"subject": id, "time": 10.0, "order": null, "source_row": next(),
            "kind": "observation", "value": 10.0, "endpoint": "EVENT"}),
        );
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

/// The simulated records of one replicate of `template(subjects)`.
pub fn simulated_records(
    truth: &ExecutableModelPlan,
    subjects: usize,
    seed: u64,
) -> Vec<SimulatedRecord> {
    simulate_population_stochastic(
        truth,
        &template(subjects),
        &SimulationConfig {
            seed,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "trajectory-hazard",
    )
    .unwrap()
    .records
}

pub fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let template = template(subjects);
    let report = simulate_population_stochastic(
        truth,
        &template,
        &SimulationConfig {
            seed,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "trajectory-hazard",
    )
    .unwrap();
    construct_replicate_population(truth, &template, &report.records).unwrap()
}

/// `plan` with every fixed and residual coordinate moved off its value.
pub fn perturbed(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = plan
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.3 } else { -0.25 })
        .collect();
    let residual: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .map(|c| c + 0.4)
        .collect();
    plan.with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap()
}

pub fn estimate(model: &mantra_model::ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}
