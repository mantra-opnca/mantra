//! Shared generator, model builder and fit helper for the `bounded_variability` evidence
//! (issue #109), used by `tests/bounded_variability_recovery.rs` and
//! `examples/bounded_variability_declared_evidence.rs` so the committed evidence and the
//! every-commit test exercise identical code. The generator is deliberately not production
//! simulation: it draws every random number itself and evaluates the truth's own closed form.

#![allow(dead_code)]

use super::omega_sigma::{fit, subject_records, Rng, DOSE, TIMES};
use mantra_data::{compile_events, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math;
use serde_json::{json, Value};

pub const LOWER: f64 = 10.0;
pub const UPPER: f64 = 40.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_CL: f64 = 4.0;
/// Variance of the eta acting on the logit chart: large enough that the log-scale approximation
/// is visibly a different model.
pub const TRUE_OMEGA_V: f64 = 0.6;
pub const TRUE_OMEGA_CL: f64 = 0.09;
pub const SUBJECTS: usize = 100;
pub const SEEDS: [u64; 4] = [1, 2, 3, 4];

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

pub fn cohort(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::seeded(seed);
    let center = math::ln((TRUE_V - LOWER) / (UPPER - TRUE_V));
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let v = LOWER + (UPPER - LOWER) * expit(center + TRUE_OMEGA_V.sqrt() * rng.normal());
        let cl = TRUE_CL * math::exp(TRUE_OMEGA_CL.sqrt() * rng.normal());
        let observations: Vec<(f64, f64)> = TIMES
            .iter()
            .map(|&t| {
                let f = DOSE / v * math::exp(-cl / v * t);
                (
                    t,
                    (f * (1.0 + 0.1 * rng.normal()) + 0.05 * rng.normal()).max(1e-6),
                )
            })
            .collect();
        records.extend(subject_records(&format!("S{index:03}"), &observations));
    }
    compile_events(&records).unwrap()
}

pub fn plan(declared: bool) -> ExecutableModelPlan {
    let v_expression = if declared {
        json!({"op": "fixed", "id": "V"})
    } else {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]})
    };
    let mut scientific = json!({
        "id": "bounded-volume",
        "parameters": [
            {"id": "CL", "value": TRUE_CL * 1.4, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": 15.0, "unit": {"symbol": "L"},
             "domain": {"bounded": {"lower": LOWER, "upper": UPPER}}, "role": "structural"},
            {"id": "SIGMA_ADD", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                            "covariance": [[0.15, 0.0], [0.0, 0.3]]}],
        "individual_parameters": [
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_expression}
        ],
        "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                        "clearance": "CL_i", "volume": "V_i"}],
        "endpoints": [{"id": "conc", "component": "PK", "prediction": "central_concentration",
                       "likelihood": {"kind": "combined_normal",
                                      "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}]
    });
    if declared {
        scientific["bounded_variability"] = json!([
            {"id": "BV_V", "parameter": "V_i", "effects": ["ETA_V"], "form": "inverse_logit"}]);
    }
    let document: Value = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": scientific,
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// One fit's estimates for the bounded-volume scenario.
pub struct Estimate {
    pub seed: u64,
    pub volume: f64,
    pub omega_volume: f64,
    pub objective: f64,
    pub gradient_norm: f64,
    pub converged: bool,
}

pub fn estimate(declared: bool, seed: u64) -> Estimate {
    let fitted = fit(&plan(declared), &cohort(seed));
    Estimate {
        seed,
        volume: fitted.fixed["V"],
        omega_volume: fitted.omega[1][1],
        objective: fitted.objective,
        gradient_norm: fitted.gradient_norm,
        converged: fitted.converged,
    }
}
