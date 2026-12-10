//! Issue #385: a hidden chain whose transition logit is an expression, shared by
//! `hidden_markov_logit_recovery` and the `hidden_markov_logit_evidence` example.
//!
//! Weekly seizure counts over a declining baseline (`Rate`, a `generic_ode` state from `R0_i` towards
//! `RINF`), emitted by a hidden `calm`/`cluster` chain: a cluster adds `BURST` expected seizures. The
//! calm-to-cluster logit is `TCB + BETA * TRT + ETA_T`: a population intercept, a treatment effect and
//! a random effect, none of them a residual coordinate. `with_treatment` false drops `BETA` (the
//! control), `with_effect` false drops `ETA_T`.
#![allow(dead_code)]

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulatedRecord, SimulationConfig};
use mantra_information::construct_replicate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

/// Weeks of follow-up, one count a week.
pub const WEEKS: usize = 26;
pub const OMEGA_R0: f64 = 0.09;
pub const OMEGA_T: f64 = 0.5;

/// The generating values of the fixed and residual parameters.
pub const TRUTH: [(&str, f64); 7] = [
    ("R0", 6.0),
    ("K", 0.15),
    ("RINF", 2.5),
    ("TCB", -1.4),
    ("BETA", -1.0),
    ("BURST", 6.0),
    ("T_BC", -0.6),
];
pub const PI: f64 = -0.7;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn value(id: &str) -> f64 {
    TRUTH.iter().find(|(i, _)| *i == id).unwrap().1
}

pub fn document(with_treatment: bool, with_effect: bool) -> Value {
    let structural = |id: &str, unit: &str, domain: &str| {
        json!({"id": id, "value": value(id), "unit": {"symbol": unit}, "domain": domain,
            "role": "structural"})
    };
    let residual = |id: &str, v: f64, domain: &str| json!({"id": id, "value": v, "unit": {"symbol": "1"}, "domain": domain, "role": "residual"});
    let mut parameters = vec![
        structural("R0", "1/wk", "positive"),
        structural("K", "1/wk", "positive"),
        structural("RINF", "1/wk", "positive"),
        structural("TCB", "1", "real"),
        residual("BURST", value("BURST"), "positive"),
        residual("PI", PI, "real"),
        residual("T_BC", value("T_BC"), "real"),
    ];
    let mut logit = vec![fixed("TCB")];
    if with_treatment {
        parameters.push(structural("BETA", "1", "real"));
        logit.push(json!({"op": "multiply", "args": [fixed("BETA"),
            {"op": "covariate", "id": "TRT"}]}));
    }
    let (effects, covariance) = if with_effect {
        logit.push(json!({"op": "random_effect", "id": "ETA_T"}));
        (
            json!(["ETA_R0", "ETA_T"]),
            json!([[OMEGA_R0, 0.0], [0.0, OMEGA_T]]),
        )
    } else {
        (json!(["ETA_R0"]), json!([[OMEGA_R0]]))
    };
    let poisson = |shift: Value| {
        json!({"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "identity", "shift": shift}}}})
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "seizure-logit-chain",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": [
                {"id": "R0_i", "unit": {"symbol": "1/wk"}, "expression": {"op": "multiply",
                    "args": [fixed("R0"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_R0"}}]}},
                {"id": "K_i", "unit": {"symbol": "1/wk"}, "expression": fixed("K")},
                {"id": "RINF_i", "unit": {"symbol": "1/wk"}, "expression": fixed("RINF")}],
            "components": [{"kind": "generic_ode", "id": "TREND", "compartments": ["Rate"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"},
                    {"op": "subtract", "left": {"op": "state", "id": "Rate"},
                        "right": {"op": "individual", "id": "RINF_i"}}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Rate"},
                "initial_state": {"Rate": {"source": "individual", "id": "R0_i"}}}],
            "endpoints": [{"id": "SEIZURES", "component": "TREND",
                "prediction": {"compartment": {"id": "Rate"}},
                "likelihood": {"kind": "hidden_markov_likelihood",
                    "states": [{"id": "calm", "emission": poisson(json!({"constant": {"value": 0.0}}))},
                        {"id": "cluster", "emission": poisson(json!({"residual": {"id": "BURST"}}))}],
                    "initial": [{"state": "calm"},
                        {"state": "cluster", "logit": {"residual": {"id": "PI"}}}],
                    "transitions": [
                        {"from": "calm", "to": [{"state": "calm"}, {"state": "cluster",
                            "logit": {"expression": {"op": "add", "args": logit}}}]},
                        {"from": "cluster", "to": [{"state": "calm",
                            "logit": {"residual": {"id": "T_BC"}}}, {"state": "cluster"}]}]}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn plan(with_treatment: bool, with_effect: bool) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document(with_treatment, with_effect)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `subjects` subjects, the second half treated, each with a placeholder count every week.
pub fn template(subjects: usize) -> SegmentedPopulation {
    let mut records = Vec::new();
    for index in 0..subjects {
        let subject = format!("s{:03}", index + 1);
        let row = index * (WEEKS + 1);
        records.push(
            json!({"subject": subject, "time": 0.0, "order": null, "source_row": row,
            "kind": "covariate_value", "covariate": "TRT",
            "value": if index >= subjects / 2 { 1.0 } else { 0.0 }}),
        );
        for week in 1..=WEEKS {
            records.push(
                json!({"subject": subject, "time": week as f64, "order": null,
                "source_row": row + week, "kind": "observation", "value": 0.0}),
            );
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "wk", "amount": "1", "concentration": "1"},
        "covariates": [{"id": "TRT", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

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
        "logit-chain",
    )
    .unwrap()
    .records
}

pub fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let records = simulated_records(truth, subjects, seed);
    construct_replicate_population(truth, &template(subjects), &records).unwrap()
}

/// `plan` with the logit's intercept and treatment effect at zero, the other fixed and residual
/// coordinates moved off their values.
pub fn perturbed(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = plan
        .fixed_parameter_ids
        .iter()
        .zip(plan.fixed_log_coordinates())
        .enumerate()
        .map(|(i, (id, c))| match id.0.as_str() {
            "TCB" => -2.5,
            "BETA" => 0.0,
            _ => c + if i % 2 == 0 { 0.2 } else { -0.15 },
        })
        .collect();
    let residual: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .map(|c| c + 0.3)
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

/// The fitted variance of `ETA_T`.
pub fn omega_t(model: &mantra_model::ScientificModel) -> f64 {
    let block = &model.random_effects[0];
    let index = block.effects.iter().position(|e| e.0 == "ETA_T").unwrap();
    block.covariance[index][index]
}
