//! A posterior whose subject proposals reach zero density (issue #304, gate GB): the calibration
//! study's IV bolus (`validation/posterior_sbc`, proportional error) with an identity Omega and a
//! sample at 1200 h, where `k t` is 240 at the typical clearance. A subject's clearance a little
//! over 1.5 times typical (an `ETA_CL` above about 0.44, a third of the prior-independence
//! proposals) puts that sample's prediction below `1e-161`, its proportional variance underflows
//! to zero, and its density is zero to every digit.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/posterior_sbc/fixtures/iv_bolus.model.json"
);
const TIMES: [f64; 4] = [1.0, 4.0, 12.0, 1200.0];
const NOISE: [[f64; 4]; 4] = [
    [0.3, -1.1, 0.6, -0.2],
    [-0.7, 0.4, 1.2, 0.9],
    [1.5, -0.3, -0.8, 0.1],
    [-0.4, 0.8, -1.3, -0.6],
];

pub fn plan() -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    document["scientific_model"]["random_effects"][0]["covariance"] =
        json!([[1.0, 0.0], [0.0, 1.0]]);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Four subjects, 100 mg IV at time zero, each sample the closed form at the subject's clearance
/// times `1 + 0.1 n` for a fixed `n`.
pub fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for (i, noise) in NOISE.iter().enumerate() {
        let subject = format!("s{i}");
        records.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
            "kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        row += 1;
        let k = 4.0 * math::exp(0.1 * (i as f64 - 1.5)) / 20.0;
        for (t, n) in TIMES.iter().zip(noise) {
            let c = 5.0 * math::exp(-k * t);
            records.push(
                json!({"subject": subject, "time": t, "order": null, "source_row": row,
                "kind": "observation", "value": c * (1.0 + 0.1 * n)}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// The calibration study's prior with the inverse-Wishart about the identity.
pub fn prior() -> PopulationPriorDocument {
    let lognormal = |parameter: &str, mu: f64| {
        json!({"kind": "scalar", "parameter": parameter, "measure": "natural",
               "family": {"kind": "lognormal", "mu": mu, "sigma": 0.3}})
    };
    serde_json::from_value(
        json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": [
            lognormal("CL", math::ln(4.0)), lognormal("V", math::ln(20.0)),
            lognormal("SIGMA_PROP", math::ln(0.1)),
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V"],
             "input": {"convention": "mode", "matrix": [[1.0, 0.0], [0.0, 1.0]], "df": 10.0}}
        ]}),
    )
    .unwrap()
}
