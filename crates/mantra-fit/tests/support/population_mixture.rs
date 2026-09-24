//! Shared `population_mixture` generator and model builders for `validation/population_mixture/`
//! (issue #175).
//!
//! This is a **separate, from-scratch copy** of the fixture `crates/mantra-fit/src/rtr.rs`'s own
//! inline `#[cfg(test)]` module builds (`mixture_recovery_fixture`/
//! `mixture_truth_population_with_slow_count`), not a promotion of it: `tests/*.rs` integration
//! tests are a different compilation unit from `src/`, so nothing in that module — `pub(crate)` or
//! not — is reachable from here. The two copies share the same truth constants (`CL_SLOW=2.0`,
//! `CL_FAST=8.0`, `TRUE_V=20.0`, `TRUE_KA=1.2`) by convention; a change to one's generative model
//! should be checked against the other's inline tests in `rtr.rs`.

#![allow(dead_code)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// True typical clearance for the "slow" class.
pub const CL_SLOW: f64 = 2.0;
/// True typical clearance for the "fast" class.
pub const CL_FAST: f64 = 8.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_KA: f64 = 1.2;

/// A 2-class oral one-compartment `population_mixture` model: `CL_i` picks between the two real,
/// independently fittable fixed parameters `CL_SLOW`/`CL_FAST` by mixture class (via
/// `mixture_condition`); `V`/`Ka` and both residual scales are shared and fixed at their
/// generative-truth values, isolating recovery to whether fitting moves the two class-typical
/// clearances. `cl_slow_initial`/`cl_fast_initial` are the fitter's own starting iterate.
pub fn two_class_mixture_model(
    cl_slow_initial: f64,
    cl_fast_initial: f64,
    weights: Value,
) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "population-mixture-two-class-recovery",
            "parameters": [
                {"id": "CL_SLOW", "value": cl_slow_initial, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "CL_FAST", "value": cl_fast_initial, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUE_V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": TRUE_KA, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": [[0.09, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.16]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
                     "then": {"op": "fixed", "id": "CL_SLOW"},
                     "otherwise": {"op": "fixed", "id": "CL_FAST"}},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}
            ],
            "population_mixture": {
                "id": "COHORT",
                "classes": [{"id": "SLOW"}, {"id": "FAST"}],
                "weights": weights
            }
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// The **naive control**: the same oral one-compartment structure, but a single shared `CL` with
/// no `population_mixture` at all — what an analyst who missed the two-class structure would fit.
pub fn naive_one_class_model(cl_initial: f64) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "population-mixture-two-class-recovery-naive",
            "parameters": [
                {"id": "CL", "value": cl_initial, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUE_V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": TRUE_KA, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": [[0.09, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.16]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn dose(subject: &str, row: usize, amount: f64) -> EventRecord {
    EventRecord {
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }
}

fn observation(subject: &str, row: usize, time: f64, value: f64) -> EventRecord {
    EventRecord {
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    }
}

/// Deterministic closed-form one-compartment-oral data for 10 subjects: the first `slow_count` (of
/// 10) are generated under `CL_SLOW`, the rest under `CL_FAST`, at small fixed per-subject etas and
/// a small fixed additive perturbation (noiseless observations would drive the residual scale to a
/// degenerate near-zero optimum). Mirrors `rtr.rs`'s own `mixture_truth_population_with_slow_count`
/// generative model exactly (same truth constants, same etas/noise table) so the two suites'
/// numbers are directly comparable, even though the code is not shared.
pub fn truth_population(slow_count: usize) -> SegmentedPopulation {
    let dose_amount = 100.0;
    let times = [1.0, 2.0, 4.0, 8.0, 12.0];
    let etas: [(f64, f64, f64); 10] = [
        (-0.10, 0.05, -0.05),
        (0.05, -0.05, 0.05),
        (-0.05, 0.10, 0.00),
        (0.10, -0.05, -0.05),
        (0.00, 0.05, 0.05),
        (-0.05, -0.05, 0.05),
        (0.05, 0.10, -0.05),
        (-0.10, 0.00, 0.05),
        (0.10, 0.05, 0.00),
        (0.00, -0.05, -0.05),
    ];
    let noise_units = [-0.6, 0.3, 0.5, -0.3, 0.2];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, (eta_cl, eta_v, eta_ka)) in etas.iter().enumerate() {
        let subject = format!("subject-{subject_index:02}");
        let cl_typical = if subject_index < slow_count {
            CL_SLOW
        } else {
            CL_FAST
        };
        let cl_i = cl_typical * eta_cl.exp();
        let v_i = TRUE_V * eta_v.exp();
        let ka_i = TRUE_KA * eta_ka.exp();
        let k = cl_i / v_i;
        records.push(dose(&subject, source_row, dose_amount));
        source_row += 1;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = (dose_amount * ka_i) / (v_i * (ka_i - k))
                * ((-k * time).exp() - (-ka_i * time).exp());
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(observation(
                &subject,
                source_row,
                *time,
                (prediction + 0.05 * prediction.abs() * noise).max(0.01),
            ));
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

/// The 50/50-split truth population (5 slow, 5 fast) used for class-typical-value recovery.
pub fn balanced_truth_population() -> SegmentedPopulation {
    truth_population(5)
}

pub fn fit(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    optimizer: OptimizerKind,
    max_iterations: usize,
) -> FitResult {
    let config = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    fit_with_optimizer(
        optimizer,
        plan,
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .expect("the fit runs")
}

pub fn fixed_value(result: &FitResult, id: &str) -> f64 {
    result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("fitted model has no parameter {id}"))
        .value
}
