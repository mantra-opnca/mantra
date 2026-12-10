//! Issue #386: one hidden chain shared by two endpoints, shared by `hidden_markov_shared_chain_recovery`
//! and the `hidden_markov_shared_chain_evidence` example.
//!
//! Brekkan et al. (2019)'s bivariate COPD model, reduced: weekly FEV1 and a patient-reported outcome
//! (PRO) are emitted by one remission/exacerbation chain, so a visit's state shifts both. Within a
//! state the two are bivariate normal with correlation `RHO_R` or `RHO_E`. Each outcome's remission
//! mean varies between subjects (`ETA_FEV1R`, `ETA_PROR`); the remission-to-exacerbation logit is
//! `TRE - SLP * TRT`, an expression over two fixed effects and the treatment covariate (issue #385).
//! `correlated` false drops the two correlations (the control: the same chain, independent
//! emissions).
#![allow(dead_code)]

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulatedRecord, SimulationConfig};
use mantra_information::construct_replicate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

/// Weeks of follow-up, one visit (FEV1 and PRO) a week.
pub const WEEKS: usize = 26;
pub const OMEGA_FEV1R: f64 = 0.03;
pub const OMEGA_PROR: f64 = 0.09;

/// The generating values (Brekkan et al. 2019, Table 1; `SLP` lowers the exacerbation odds).
pub const TRUTH: [(&str, f64); 12] = [
    ("FEV1R", 2.0),
    ("PROR", 2.5),
    ("TRE", -2.944439),
    ("SLP", 0.5),
    ("SHIFT_F", -0.25),
    ("SHIFT_P", 0.5),
    ("SIG_F", 0.122474),
    ("SIG_P", 0.223607),
    ("PI_E", -2.197225),
    ("T_ER", -1.734601),
    ("RHO_R", -0.33),
    ("RHO_E", -0.33),
];

/// The coordinates the study holds to a criterion: the treatment effect on the transition, the
/// state shifts of both outcomes and the two correlations.
pub const CRITERIA: [(&str, f64); 5] = [
    ("SLP", 0.5),
    ("SHIFT_F", 0.05),
    ("SHIFT_P", 0.1),
    ("RHO_R", 0.1),
    ("RHO_E", 0.15),
];

pub fn value(id: &str) -> f64 {
    TRUTH.iter().find(|(i, _)| *i == id).unwrap().1
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn normal(shift: Value, sigma: &str) -> Value {
    json!({"kind": "distribution", "family": "normal",
        "parameters": {"mu": {"shifted": {"link": "identity", "shift": shift}},
                       "sigma": {"residual": {"id": sigma}}}})
}

fn member(remission: Value, exacerbation: Value) -> Value {
    json!({"kind": "hidden_markov_member", "chain": "copd", "emissions": [
        {"state": "remission", "emission": remission},
        {"state": "exacerbation", "emission": exacerbation}]})
}

pub fn document(correlated: bool) -> Value {
    let structural = |id: &str, unit: &str, domain: &str| {
        json!({"id": id, "value": value(id), "unit": {"symbol": unit}, "domain": domain,
            "role": "structural"})
    };
    let residual = |id: &str, unit: &str, domain: Value| {
        json!({"id": id, "value": value(id), "unit": {"symbol": unit}, "domain": domain,
            "role": "residual"})
    };
    let mut parameters = vec![
        structural("FEV1R", "L", "positive"),
        structural("PROR", "1", "positive"),
        structural("TRE", "1", "real"),
        structural("SLP", "1", "real"),
        residual("SHIFT_F", "L", json!("real")),
        residual("SHIFT_P", "1", json!("real")),
        residual("SIG_F", "L", json!("positive")),
        residual("SIG_P", "1", json!("positive")),
        residual("PI_E", "1", json!("real")),
        residual("T_ER", "1", json!("real")),
    ];
    let mut correlations = Vec::new();
    if correlated {
        let unit_interval = json!({"bounded": {"lower": -1.0, "upper": 1.0}});
        parameters.push(residual("RHO_R", "1", unit_interval.clone()));
        parameters.push(residual("RHO_E", "1", unit_interval));
        correlations.push(json!({"members": ["FEV1", "PRO"], "states": [
            {"state": "remission", "rho": {"residual": {"id": "RHO_R"}}},
            {"state": "exacerbation", "rho": {"residual": {"id": "RHO_E"}}}]}));
    }
    let zero = json!({"constant": {"value": 0.0}});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "copd-shared-chain",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_FEV1R", "ETA_PROR"],
                "covariance": [[OMEGA_FEV1R, 0.0], [0.0, OMEGA_PROR]]}],
            "individual_parameters": [
                {"id": "FEV1R_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply",
                    "args": [fixed("FEV1R"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_FEV1R"}}]}},
                {"id": "PROR_i", "unit": {"symbol": "1"}, "expression": {"op": "add",
                    "args": [fixed("PROR"), {"op": "random_effect", "id": "ETA_PROR"}]}}],
            "components": [{"kind": "generic_ode", "id": "DISEASE", "compartments": ["T"],
                "derivatives": [{"op": "constant", "value": 1.0}],
                "dosing": {"mode": "direct", "dose_compartment": "T"}}],
            "interface": {"outputs": [
                {"id": "FEV1R", "expression": {"op": "individual", "id": "FEV1R_i"}},
                {"id": "PROR", "expression": {"op": "individual", "id": "PROR_i"}}]},
            "endpoints": [
                {"id": "FEV1", "component": "DISEASE", "prediction": {"output": {"id": "FEV1R"}},
                 "unit": {"symbol": "L"},
                 "likelihood": member(normal(zero.clone(), "SIG_F"),
                    normal(json!({"residual": {"id": "SHIFT_F"}}), "SIG_F"))},
                {"id": "PRO", "component": "DISEASE", "prediction": {"output": {"id": "PROR"}},
                 "likelihood": member(normal(zero, "SIG_P"),
                    normal(json!({"residual": {"id": "SHIFT_P"}}), "SIG_P"))}],
            "hidden_markov_chains": [{
                "id": "copd", "states": ["remission", "exacerbation"],
                "initial": [{"state": "remission"},
                    {"state": "exacerbation", "logit": {"residual": {"id": "PI_E"}}}],
                "transitions": [
                    {"from": "remission", "to": [{"state": "remission"}, {"state": "exacerbation",
                        "logit": {"expression": {"op": "subtract", "left": fixed("TRE"),
                            "right": {"op": "multiply", "args": [fixed("SLP"),
                                {"op": "covariate", "id": "TRT"}]}}}}]},
                    {"from": "exacerbation", "to": [{"state": "remission",
                        "logit": {"residual": {"id": "T_ER"}}}, {"state": "exacerbation"}]}],
                "correlations": correlations}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn plan(correlated: bool) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document(correlated)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `subjects` subjects, the second half treated, each with a placeholder FEV1 and PRO every week.
pub fn template(subjects: usize) -> SegmentedPopulation {
    let mut records = Vec::new();
    for index in 0..subjects {
        let subject = format!("s{:03}", index + 1);
        let row = index * (2 * WEEKS + 1);
        records.push(
            json!({"subject": subject, "time": 0.0, "order": null, "source_row": row,
            "kind": "covariate_value", "covariate": "TRT",
            "value": if index >= subjects / 2 { 1.0 } else { 0.0 }}),
        );
        for week in 1..=WEEKS {
            for (k, endpoint) in ["FEV1", "PRO"].into_iter().enumerate() {
                records.push(json!({"subject": subject, "time": week as f64, "order": k,
                    "source_row": row + 2 * week - 1 + k, "kind": "observation", "value": 0.0,
                    "endpoint": endpoint}));
            }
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
        "shared-chain",
    )
    .unwrap()
    .records
}

pub fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let records = simulated_records(truth, subjects, seed);
    construct_replicate_population(truth, &template(subjects), &records).unwrap()
}

/// `plan` with no treatment effect, the transition intercept moved off, the correlations at zero
/// and every other fixed and residual coordinate moved off its value.
pub fn perturbed(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = plan
        .fixed_parameter_ids
        .iter()
        .zip(plan.fixed_log_coordinates())
        .enumerate()
        .map(|(i, (id, c))| match id.0.as_str() {
            "TRE" => -2.2,
            "SLP" => 0.0,
            _ => c + if i % 2 == 0 { 0.1 } else { -0.1 },
        })
        .collect();
    let residual: Vec<f64> = plan
        .residual_parameter_ids()
        .iter()
        .zip(plan.residual_log_coordinates())
        .map(|(id, c)| match id.0.as_str() {
            // The bounded chart's coordinate of a zero correlation.
            "RHO_R" | "RHO_E" => 0.0,
            _ => c + 0.2,
        })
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
