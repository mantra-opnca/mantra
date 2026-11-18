//! The linear-Gaussian fixture of the EM tests (issues #307, #54): `y = A_i + B_i t + e` with
//! `(A_i, B_i) = (A, B) + eta`, whose conditional distributions, EM iterates and marginal score
//! `mantra-reference`'s `em.rs` has in closed form.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_reference::em::{LinearGaussianPoint, LinearGaussianSubject};
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn plan(path: &str) -> ExecutableModelPlan {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn population(path: &str) -> SegmentedPopulation {
    let events = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

pub const LMM_MODEL: &str = "validation/design_information/fixtures/lmm.model.json";
pub const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

/// A deterministic standard normal stream (a 64-bit LCG through Box-Muller).
pub struct Normals(pub u64);

impl Normals {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// `subjects` subjects simulated at the truth `(A, B) = (10, 0.5)`, Omega `[[1, 0.05], [0.05,
/// 0.04]]`, sigma `0.3`.
pub fn lmm_data(subjects: usize) -> (Vec<LinearGaussianSubject>, SegmentedPopulation) {
    let mut normals = Normals(307);
    let mut records = Vec::new();
    let mut reference = Vec::new();
    let mut row = 0;
    for i in 0..subjects {
        let z1 = normals.next();
        let z2 = normals.next();
        let eta_a = z1;
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + eta_a + (0.5 + eta_b) * t + 0.3 * normals.next();
            y.push(value);
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
        reference.push(LinearGaussianSubject {
            design: TIMES.iter().map(|&t| vec![1.0, t]).collect(),
            y,
        });
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (reference, compile_event_document(&events.document).unwrap())
}

/// The stage's reported point as the oracle's.
pub fn point_of(model: &Value) -> LinearGaussianPoint {
    let parameter = |id: &str| {
        model["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let covariance = &model["random_effects"][0]["covariance"];
    let omega = (0..2)
        .map(|i| (0..2).map(|j| covariance[i][j].as_f64().unwrap()).collect())
        .collect();
    LinearGaussianPoint {
        theta: vec![parameter("A"), parameter("B")],
        omega,
        sigma2: parameter("SIGMA_ADD").powi(2),
    }
}
