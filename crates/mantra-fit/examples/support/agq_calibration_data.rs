//! The two simulation-estimation scenarios of the adaptive Gauss-Hermite calibration (issue #252)
//! and their data simulator: a one-compartment model with a lognormal random effect on
//! elimination, *weak/sparse* (two noisy late samples per subject, a posterior far from Gaussian)
//! and a *near-Gaussian control* (rich, precise data). Shared by `agq_calibration` and by the
//! conditional-Hessian threshold study's corpus (issue #271), so both fit the same data sets.
#![allow(dead_code)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::simulate_subject;
use mantra_model::{load_model_package, GenericOdeSolverPolicy, ModelPackage};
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

#[derive(Clone, Copy)]
pub struct Scenario {
    pub name: &'static str,
    pub subjects: usize,
    pub observations: usize,
    pub omega: f64,
    pub sigma: f64,
    pub late_samples: bool,
}

pub const TRUE_KE: f64 = 0.25;

pub const SCENARIOS: [Scenario; 2] = [
    Scenario {
        name: "weak_sparse",
        subjects: 30,
        observations: 2,
        omega: 0.8,
        sigma: 18.0,
        late_samples: true,
    },
    Scenario {
        name: "near_gaussian_control",
        subjects: 30,
        observations: 8,
        omega: 0.05,
        sigma: 2.0,
        late_samples: false,
    },
];

/// The model package of a scenario at the given values, as a document.
pub fn package_document(ke: f64, sigma: f64, omega: f64) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-calibration",
            "parameters": [
                {"id": "KE", "value": ke, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[omega]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "ke"}],
                "dose_compartment": "Central"
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn package(ke: f64, sigma: f64, omega: f64) -> ModelPackage {
    load_model_package(&serde_json::to_vec(&package_document(ke, sigma, omega)).unwrap())
        .unwrap()
        .package
}

/// The values every calibration fit starts from.
pub fn start_values(scenario: Scenario) -> (f64, f64, f64) {
    (0.18, scenario.sigma * 0.7, scenario.omega * 0.6)
}

/// The seed of a scenario's `replicate`-th data set.
pub fn replicate_seed(replicate: usize) -> u64 {
    0xCA11B + 1_000_003 * replicate as u64
}

pub fn simulate(scenario: Scenario, seed: u64) -> SegmentedPopulation {
    let truth = package(TRUE_KE, scenario.sigma, scenario.omega)
        .compile()
        .unwrap();
    let mut rng = Lcg(seed);
    let mut records = Vec::new();
    for index in 0..scenario.subjects {
        let name = format!("s{index:03}");
        let eta = scenario.omega.sqrt() * rng.normal();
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
        for k in 0..scenario.observations {
            let time = if scenario.late_samples {
                // Two noisy late-ish samples per subject.
                [1.0 + 5.0 * rng.uniform(), 6.0 + 8.0 * rng.uniform()][k % 2]
            } else {
                0.5 + 12.0 * (k as f64 + rng.uniform()) / scenario.observations as f64
            };
            skeleton.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.clone()),
                time,
                order: None,
                source_row: k + 1,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        let subject = compile_events(&skeleton).unwrap().subjects.remove(0);
        let predictions =
            simulate_subject(&truth, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
        records.push(skeleton[0].clone());
        for (k, prediction) in predictions.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.clone()),
                time: prediction.time,
                order: None,
                source_row: k + 1,
                event: EventKind::Observation {
                    value: prediction.prediction + scenario.sigma * rng.normal(),
                },
            });
        }
    }
    compile_events(&records).unwrap()
}
