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

// ---- Study I (Krzyzanski 2026, `refs/Krzyzanski-2026-Mixture.pdf`) ---------------------------
//
// MANTRA has no NONMEM and does not reproduce FOCE/IMP/SAEM as named. This reproduces the paper's
// *qualitative* comparison — N-cohort mixture discretization vs. continuous-Omega estimation,
// dense vs. sparse data — substituting MANTRA's own default continuous-Omega `Rtr` population fit
// for the paper's NONMEM reference methods. See `validation/population_mixture/README.md` for the
// full disclaimer; do not describe this as NONMEM/FOCEI-compatible anywhere.

/// True typical clearance (paper's `theta_CL`, Table 1).
pub const STUDY1_TRUE_CL: f64 = 0.3;
/// True typical volume (paper's `theta_V`).
pub const STUDY1_TRUE_V: f64 = 3.0;
/// True log-scale IIV SD for CL (paper's `omega_CL`, `omega_CL^2 = 0.04`).
pub const STUDY1_TRUE_OMEGA_CL: f64 = 0.2;
/// True log-scale IIV SD for V (paper's `omega_V`, `omega_V^2 = 0.09`).
pub const STUDY1_TRUE_OMEGA_V: f64 = 0.3;
/// True proportional residual coefficient of variation (paper's `CV`).
pub const STUDY1_TRUE_CV: f64 = 0.1;
pub const STUDY1_DOSE: f64 = 100.0;
pub const STUDY1_TIMES: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
pub const STUDY1_SUBJECTS: usize = 20;

/// A plain xorshift + Box-Muller RNG, so the generated data owe nothing to production code (same
/// rationale as `tests/support/mbma.rs`'s own `Rng`, duplicated here rather than shared since the
/// two support modules are independent).
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn iv_dose(subject: &str, row: usize, amount: f64) -> EventRecord {
    EventRecord {
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }
}

/// One replicate's dense and sparse datasets — the sparse one is literally the subset of the dense
/// one's own draws that survives at each subject's single assigned timepoint, matching the paper's
/// own construction ("sparse dataset consisted of one observation per subject... selected from the
/// dense dataset") rather than an independently redrawn sample.
pub struct Study1Replicate {
    pub dense: SegmentedPopulation,
    pub sparse: SegmentedPopulation,
}

/// Draws one replicate: `STUDY1_SUBJECTS` subjects, `CL_i`/`V_i` lognormal around the true typical
/// values with the true `omega`s, IV bolus of `STUDY1_DOSE`, observed at `STUDY1_TIMES` with
/// proportional `STUDY1_TRUE_CV` noise. The sparse dataset keeps exactly one observation per
/// subject, with each of the 5 times shared by 4 of the 20 subjects (`subject_index / 4` selects
/// the kept time index) — the paper's exact sparse design.
pub fn generate_study1_replicate(seed: u64) -> Study1Replicate {
    let mut rng = Rng(seed);
    let mut dense_records = Vec::new();
    let mut sparse_records = Vec::new();
    let mut row = 0;
    for subject_index in 0..STUDY1_SUBJECTS {
        let subject = format!("study1-{subject_index:02}");
        let cl_i = STUDY1_TRUE_CL * (STUDY1_TRUE_OMEGA_CL * rng.normal()).exp();
        let v_i = STUDY1_TRUE_V * (STUDY1_TRUE_OMEGA_V * rng.normal()).exp();
        dense_records.push(iv_dose(&subject, row, STUDY1_DOSE));
        sparse_records.push(iv_dose(&subject, row, STUDY1_DOSE));
        row += 1;
        let sparse_time_index = subject_index / 4;
        for (time_index, &time) in STUDY1_TIMES.iter().enumerate() {
            let prediction = (STUDY1_DOSE / v_i) * (-cl_i / v_i * time).exp();
            let observed = (prediction * (1.0 + STUDY1_TRUE_CV * rng.normal())).max(1e-4);
            dense_records.push(observation(&subject, row, time, observed));
            if time_index == sparse_time_index {
                sparse_records.push(observation(&subject, row, time, observed));
            }
            row += 1;
        }
    }
    Study1Replicate {
        dense: compile_events(&dense_records).unwrap(),
        sparse: compile_events(&sparse_records).unwrap(),
    }
}

/// The paper's own "1-cohort" baseline: naive pooled data, no between-subject variability at all
/// (every subject shares one `CL`/`V`, with only the proportional residual explaining the spread).
/// **Not** built via `gauss_hermite_cohort` at `n = 1`: jointly discretizing *two* parameters
/// (`LOG_CL`, `LOG_V`) at order 1 each would produce exactly `1 x 1 = 1` class, and
/// `population_mixture` requires at least 2 (`check_structure`) — the paper's own 1-cohort model is
/// genuinely a different (simpler, non-mixture) structure, not a degenerate case of the N-cohort
/// mechanism, despite `nodes_and_weights(1)` collapsing to a single trivial node in isolation.
pub fn study1_naive_pooled_model() -> ExecutableModelPlan {
    let cl_start = STUDY1_TRUE_CL * 1.5;
    let v_start = STUDY1_TRUE_V * 0.8;
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "population-mixture-study1-naive-pooled",
            "parameters": [
                {"id": "CL", "value": cl_start, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v_start, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.15, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "UNUSED", "effects": ["ETA_UNUSED"], "covariance": [[1e-8]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL"}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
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

/// The `N x N`-cohort mixture model (`n >= 2`): `gauss_hermite_cohort` applied jointly to
/// `LOG_CL`/`LOG_V` (both at quadrature order `n`), desugaring into a `population_mixture` with
/// `n^2` classes and Gauss-Hermite product weights (`crates/mantra-model/src/gauss_hermite.rs`).
/// Starting values are perturbed away from truth so this is a genuine fit, not a no-op.
pub fn study1_cohort_model(n: usize) -> ExecutableModelPlan {
    let log_cl_start = STUDY1_TRUE_CL.ln() + 0.4;
    let log_v_start = STUDY1_TRUE_V.ln() - 0.3;
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "population-mixture-study1-cohort",
            "parameters": [
                {"id": "LOG_CL", "value": log_cl_start, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "OMEGA_CL", "value": 0.3, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "LOG_V", "value": log_v_start, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "OMEGA_V", "value": 0.4, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.15, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            // MANTRA's executable subset always requires exactly one subject-level
            // random-effect block (structural, independent of population_mixture) — unlike the
            // paper's own NONMEM "$OMEGA 0 FIX" for the cohort model, this dummy block is never
            // referenced by CL_i/V_i at all, so it cannot compete with or absorb any of the
            // between-subject spread the N-cohort discretization itself is meant to carry; it
            // exists purely to satisfy the structural requirement, held at a fixed, tiny,
            // never-fit covariance.
            "random_effects": [
                {"id": "UNUSED", "effects": ["ETA_UNUSED"], "covariance": [[1e-8]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "exp", "arg": {"op": "fixed", "id": "LOG_CL"}}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "exp", "arg": {"op": "fixed", "id": "LOG_V"}}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ],
            "gauss_hermite_cohort": {
                "id": "COHORT",
                "parameters": [
                    {"typical_value": "LOG_CL", "spread": "OMEGA_CL", "order": n},
                    {"typical_value": "LOG_V", "spread": "OMEGA_V", "order": n}
                ]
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

/// MANTRA's own default continuous-Omega reference: ordinary lognormal IIV on `CL`/`V`, no mixture
/// at all — the "standard estimation" side of the comparison (substituting for the paper's
/// FOCE/IMP/SAEM, which MANTRA does not implement; see the module doc comment above).
pub fn study1_continuous_model() -> ExecutableModelPlan {
    let cl_start = STUDY1_TRUE_CL * 1.5;
    let v_start = STUDY1_TRUE_V * 0.8;
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "population-mixture-study1-continuous",
            "parameters": [
                {"id": "CL", "value": cl_start, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v_start, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.15, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[0.09, 0.0], [0.0, 0.16]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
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

/// What one (config, design, replicate) cell reports: the paper's own quantities (Tables 1-2).
pub struct Study1Estimate {
    pub cl: f64,
    pub v: f64,
    pub omega_cl: f64,
    pub omega_v: f64,
    pub cv: f64,
    pub converged: bool,
}

pub fn study1_cohort_estimate(result: &FitResult) -> Study1Estimate {
    let log_cl = fixed_value(result, "LOG_CL");
    let log_v = fixed_value(result, "LOG_V");
    Study1Estimate {
        cl: log_cl.exp(),
        v: log_v.exp(),
        omega_cl: fixed_value(result, "OMEGA_CL"),
        omega_v: fixed_value(result, "OMEGA_V"),
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}

/// `omega_cl`/`omega_v` are reported as `0.0` (there is no IIV concept at all in the naive-pooled
/// model, matching the paper's own Table 1/2 "NA" for the 1-cohort omega columns).
pub fn study1_naive_pooled_estimate(result: &FitResult) -> Study1Estimate {
    Study1Estimate {
        cl: fixed_value(result, "CL"),
        v: fixed_value(result, "V"),
        omega_cl: 0.0,
        omega_v: 0.0,
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}

pub fn study1_continuous_estimate(result: &FitResult) -> Study1Estimate {
    let omega = result
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IIV")
        .expect("continuous reference model keeps its IIV block");
    Study1Estimate {
        cl: fixed_value(result, "CL"),
        v: fixed_value(result, "V"),
        omega_cl: omega.covariance[0][0].sqrt(),
        omega_v: omega.covariance[1][1].sqrt(),
        cv: result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_PROP")
            .unwrap()
            .value,
        converged: result.converged,
    }
}
