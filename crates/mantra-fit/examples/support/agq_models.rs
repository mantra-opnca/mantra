//! The model family and data simulator the AGQ examples share (issue #252): a one- to
//! three-effect parent -> metabolite chain on a `matrix_exponential` or `generic_ode` kernel with
//! one or two endpoints, exponential random effects on `KE`, `K12`, `KM`, and sparse simulated data.
#![allow(dead_code)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::simulate_subject;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

pub struct Lcg(pub u64);
impl Lcg {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub kernel: &'static str,
    pub q: usize,
    pub endpoints: usize,
    pub subjects: usize,
    pub observations: usize,
    /// The additive residual SD of the parent endpoint (data are simulated with it).
    pub sigma_add: f64,
    /// Multiplier on the random-effect covariance (data are simulated with it).
    pub omega_scale: f64,
}

pub const BASELINE: Config = Config {
    kernel: "matrix_exponential",
    q: 2,
    endpoints: 2,
    subjects: 24,
    observations: 6,
    sigma_add: 5.0,
    omega_scale: 1.0,
};

fn effect_ids(q: usize) -> Vec<String> {
    ["ETA_KE", "ETA_K12", "ETA_KM"][..q]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn covariance(q: usize, scale: f64) -> Value {
    let rows: Vec<Vec<f64>> = (0..q)
        .map(|i| {
            (0..q)
                .map(|j| scale * if i == j { 0.3 + 0.05 * i as f64 } else { 0.08 })
                .collect()
        })
        .collect();
    json!(rows)
}

pub fn plan(config: Config) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package(config)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The model package of a cell, as a document.
pub fn package(config: Config) -> Value {
    let eta = |id: &str| json!({"op": "exp", "arg": {"op": "random_effect", "id": id}});
    let individual = |name: &str, fixed: &str, effect: Option<&str>| match effect {
        Some(id) => json!({"id": name, "unit": {"symbol": "1/h"}, "expression": {"op": "multiply",
            "args": [{"op": "fixed", "id": fixed}, eta(id)]}}),
        None => {
            json!({"id": name, "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": fixed}})
        }
    };
    let effects = effect_ids(config.q);
    let e = |i: usize| effects.get(i).map(String::as_str);
    let mut endpoints = vec![
        json!({"id": "PARENT", "component": "PK", "prediction": {"compartment": {"id": "Parent"}},
               "likelihood": {"kind": "additive_normal", "sigma_add": "SIG_ADD"}}),
    ];
    if config.endpoints == 2 {
        endpoints.push(json!({"id": "METABOLITE", "component": "PK",
            "prediction": {"compartment": {"id": "Metabolite"}},
            "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}));
    }
    let component = match config.kernel {
        "matrix_exponential" => json!({
            "kind": "matrix_exponential", "id": "PK", "compartments": ["Parent", "Metabolite"],
            "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k12"}],
            "eliminations": [{"compartment": "Parent", "rate": "ke"}, {"compartment": "Metabolite", "rate": "km"}],
            "dose_compartment": "Parent"}),
        "generic_ode" => {
            let ind = |id: &str| json!({"op": "individual", "id": id});
            let state = |id: &str| json!({"op": "state", "id": id});
            let mul = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
            json!({
                "kind": "generic_ode", "id": "PK", "compartments": ["Parent", "Metabolite"],
                "derivatives": [
                    {"op": "negate", "arg": mul(json!({"op": "add", "args": [ind("ke"), ind("k12")]}), state("Parent"))},
                    {"op": "subtract", "left": mul(ind("k12"), state("Parent")), "right": mul(ind("km"), state("Metabolite"))}
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Parent"}})
        }
        other => panic!("kernel {other}"),
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-benchmark",
            "parameters": [
                {"id": "KE", "value": 0.22, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "K12", "value": 0.35, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "KM", "value": 0.12, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIG_ADD", "value": config.sigma_add, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIG_PROP", "value": 0.25, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance(config.q, config.omega_scale)}],
            "individual_parameters": [
                individual("ke", "KE", e(0)), individual("k12", "K12", e(1)), individual("km", "KM", e(2))
            ],
            "components": [component],
            "endpoints": endpoints
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn population(config: Config, truth: &ExecutableModelPlan) -> SegmentedPopulation {
    let mut rng = Lcg(0xA9C0 + config.subjects as u64 * 31 + config.observations as u64);
    let omega = [0.3_f64, 0.35, 0.4].map(|v| v * config.omega_scale);
    let mut records = Vec::new();
    for index in 0..config.subjects {
        let name = format!("s{index:03}");
        let eta: Vec<f64> = (0..config.q)
            .map(|k| omega[k].sqrt() * rng.normal())
            .collect();
        let mut skeleton = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.clone()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }];
        let mut row = 1;
        for k in 0..config.observations {
            let time = 1.0 + 14.0 * (k as f64 + rng.uniform()) / config.observations as f64;
            for endpoint in ["PARENT", "METABOLITE"].iter().take(config.endpoints) {
                skeleton.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: Some(SemanticId((*endpoint).into())),
                    subject: SubjectId(name.clone()),
                    time,
                    order: None,
                    source_row: row,
                    event: EventKind::Observation { value: 0.0 },
                });
                row += 1;
            }
        }
        let subject = compile_events(&skeleton).unwrap().subjects.remove(0);
        let predictions =
            simulate_subject(truth, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        records.push(skeleton[0].clone());
        for prediction in predictions {
            let noise = if prediction.endpoint == 0 {
                config.sigma_add * rng.normal()
            } else {
                0.25 * prediction.prediction.abs() * rng.normal()
            };
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId(
                    ["PARENT", "METABOLITE"][prediction.endpoint].into(),
                )),
                subject: SubjectId(name.clone()),
                time: prediction.time,
                order: None,
                source_row: row,
                event: EventKind::Observation {
                    value: (prediction.prediction + noise).max(0.05),
                },
            });
            row += 1;
        }
    }
    compile_events(&records).unwrap()
}
