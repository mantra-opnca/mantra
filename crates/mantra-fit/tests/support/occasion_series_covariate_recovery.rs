//! Shared support for issue #245's parameter recovery through the occasion-aware Laplace fit when a
//! covariate changes *inside* an occasion, with a naive control on the very same data.
//!
//! The model is `CL_i = CL (WT(t)/70)^theta exp(eta + kappa_g)` on a one-compartment IV bolus. The
//! data come from a hand closed form (the exact solution of `dA/dt = -CL(t)/V A` for a piecewise
//! constant `CL`) and a plain xorshift RNG, so neither the kernels nor the fit's own simulator
//! produce what they are then asked to recover. Each subject's weight changes at t = 6, 18 and 30,
//! i.e. in the middle of occasions that open at the doses at 0, 12 and 24, by an independent
//! log-normal step, so the weight series carries real information about `theta` that exists only
//! inside the occasions.
//!
//! Two controls on the same data. The *baseline-frozen* fit reads each subject's weight at t = 0 and
//! never sees a change: the within-occasion weight swing lands in the residual. The *occasion-entry* fit is the
//! behaviour this issue replaces, reseeding at occasion boundaries only, which is built by moving
//! every weight change onto the next dose.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::{json, Value};

pub const SUBJECTS: usize = 40;
pub const DOSE_TIMES: [f64; 3] = [0.0, 12.0, 24.0];
pub const WEIGHT_TIMES: [f64; 3] = [6.0, 18.0, 30.0];
pub const SAMPLE_OFFSETS: [f64; 4] = [1.0, 3.0, 8.0, 11.0];
pub const DOSE: f64 = 400.0;
pub const CL: f64 = 4.0;
pub const V: f64 = 20.0;
pub const THETA: f64 = 0.75;
pub const SIGMA: f64 = 0.15;
pub const OMEGA_VAR: f64 = 0.04;
pub const PI_VAR: f64 = 0.09;
// Kept as is: the committed numbers were generated from this seed.
#[allow(clippy::unusual_byte_groupings)]
pub const SEED: u64 = 0x245_C0DE_245_C0DE;

pub struct Rng(u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

/// How the weight series reaches the fit.
#[derive(Clone, Copy, PartialEq)]
pub enum Weights {
    /// Every change, at its own time.
    Exact,
    /// Only the weight at t = 0: the covariate the model would see if it were time-invariant.
    BaselineFrozen,
    /// Each change moved onto the next dose: reseeded at occasion boundaries only.
    AtOccasionEntry,
}

pub fn model(cl: f64, theta: f64, sigma: f64) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "series-covariate-recovery",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "THETA_ALLO", "value": theta, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA_VAR]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.2]],
                 "level": {"occasion": {"trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "pow",
                        "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                            "denominator": {"op": "constant", "value": 70.0}},
                        "exponent": {"op": "fixed", "id": "THETA_ALLO"}},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "covariates": [{"id": "WT", "imputation": "step_forward"}],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

/// A subject's weight at `t` given its change points `(time, weight)`, sorted by time.
fn weight_at(changes: &[(f64, f64)], t: f64) -> f64 {
    changes.iter().rfind(|(time, _)| *time <= t).unwrap().1
}

/// The event document of the whole cohort for `weights`, and the data-generating truth behind it.
pub fn document(seed: u64, subjects: usize, weights: Weights) -> Value {
    let mut rng = Rng(seed);
    let mut records = Vec::new();
    for s in 0..subjects {
        let id = format!("s{s}");
        let eta = OMEGA_VAR.sqrt() * rng.normal();
        // The baseline weight varies between subjects; each later change is a log-normal step.
        let mut weight = 70.0 * math::exp(0.25 * rng.normal());
        let mut changes = vec![(0.0, weight)];
        for &time in &WEIGHT_TIMES {
            weight = (weight * math::exp(0.35 * rng.normal())).clamp(15.0, 250.0);
            changes.push((time, weight));
        }
        let mut row = 0;
        let mut push = |time: f64, order: i64, rest: Value| {
            let mut record =
                json!({"subject": id, "time": time, "order": order, "source_row": row});
            for (k, v) in rest.as_object().unwrap() {
                record[k] = v.clone();
            }
            row += 1;
            records.push(record);
        };
        // What the fit is told about the weight.
        let declared: Vec<(f64, f64)> = match weights {
            Weights::Exact => changes.clone(),
            Weights::BaselineFrozen => vec![changes[0]],
            Weights::AtOccasionEntry => {
                let mut moved = vec![changes[0]];
                for &(time, value) in &changes[1..] {
                    let next_dose = DOSE_TIMES
                        .iter()
                        .copied()
                        .find(|dose| *dose >= time)
                        .unwrap_or(f64::INFINITY);
                    if next_dose.is_finite() {
                        moved.push((next_dose, value));
                    }
                }
                moved
            }
        };
        for &(time, value) in &declared {
            push(
                time,
                0,
                json!({"kind": "series_event", "series": "WT", "value": value}),
            );
        }
        // The truth, always from the exact weights: exact solution of a piecewise-constant decay.
        let mut amount = 0.0_f64;
        let mut at = 0.0_f64;
        let mut kappa = 0.0_f64;
        let mut timeline: Vec<(f64, u8, f64)> = Vec::new();
        for &dose in &DOSE_TIMES {
            timeline.push((dose, 1, 0.0));
            for &offset in &SAMPLE_OFFSETS {
                timeline.push((dose + offset, 2, 0.0));
            }
        }
        for &(time, _) in &changes[1..] {
            timeline.push((time, 0, 0.0));
        }
        timeline.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut dosed = false;
        for (time, kind, _) in timeline {
            if dosed {
                let cl =
                    CL * math::powf(weight_at(&changes, at) / 70.0, THETA) * math::exp(eta + kappa);
                amount *= math::exp(-cl / V * (time - at));
            }
            at = time;
            match kind {
                1 => {
                    kappa = PI_VAR.sqrt() * rng.normal();
                    dosed = true;
                    amount += DOSE;
                    push(
                        time,
                        1,
                        json!({"kind": "dose", "administration": "iv", "amount": DOSE}),
                    );
                }
                2 => {
                    let value = (amount / V + SIGMA * rng.normal()).max(0.01);
                    push(time, 2, json!({"kind": "observation", "value": value}));
                }
                _ => {}
            }
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    })
}

pub fn population(weights: Weights) -> (SegmentedPopulation, ExecutableModelPlan) {
    population_from(weights, CL, 0.3)
}

pub fn population_from(
    weights: Weights,
    start_cl: f64,
    start_theta: f64,
) -> (SegmentedPopulation, ExecutableModelPlan) {
    let events = document(SEED, SUBJECTS, weights);
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    // The caller picks the start; the residual SD always starts doubled.
    let plan = mantra_model::load_model_package(
        &serde_json::to_vec(&model(start_cl, start_theta, 2.0 * SIGMA)).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (population, plan)
}

pub fn parameter(model: &ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

pub fn variance(model: &ScientificModel, block: &str) -> f64 {
    model
        .random_effects
        .iter()
        .find(|b| b.id.0 == block)
        .unwrap()
        .covariance[0][0]
}

#[derive(Debug, Clone)]
pub struct FitSummary {
    pub converged: bool,
    pub iterations: usize,
    pub objective: f64,
    pub cl: f64,
    pub theta: f64,
    pub sigma: f64,
    pub omega: f64,
    pub occasion_variance: f64,
}

pub fn fit(weights: Weights) -> FitSummary {
    fit_from(weights, CL, 0.3)
}

pub fn fit_from(weights: Weights, start_cl: f64, start_theta: f64) -> FitSummary {
    let (data, plan) = population_from(weights, start_cl, start_theta);
    let fit = fit_trust_region_occasion(
        &plan,
        &data,
        &RuntimePolicy {
            eta_tolerance: 1e-8,
            eta_max_iterations: 100,
            ..RuntimePolicy::default()
        },
        &OccasionFitConfig {
            fit: FitConfig {
                max_iterations: std::env::var("MANTRA_246_ITERS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(400),
                gradient_tolerance: 1e-3,
                ..FitConfig::default()
            },
            inner: OccasionInnerTreatment::WarmStartWithPredictor,
            logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
            metric_density: Default::default(),
        },
    )
    .unwrap_or_else(|e| panic!("the occasion fit failed: {e}"));
    FitSummary {
        converged: fit.converged,
        iterations: fit.iterations.len(),
        objective: fit.objective,
        cl: parameter(&fit.model, "CL"),
        theta: parameter(&fit.model, "THETA_ALLO"),
        sigma: parameter(&fit.model, "SIGMA"),
        omega: variance(&fit.model, "IIV"),
        occasion_variance: variance(&fit.model, "IOV"),
    }
}
