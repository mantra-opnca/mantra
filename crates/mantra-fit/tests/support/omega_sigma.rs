//! Shared generator, model builders and fit helper for the `omega`/`sigma` leaf evidence
//! (issue #97), used by `tests/omega_sigma_recovery.rs` and `examples/omega_sigma_evidence.rs` so
//! the committed evidence and the every-commit test exercise identical code.
//!
//! Two scenarios, each a *mean-scale parameterization* — the situation the leaves exist for.
//! A lognormal individual parameter `P_i = P * exp(eta)` has median `P` and arithmetic mean
//! `P * exp(Omega/2)`; a modeler who wants the population **mean** as the estimated parameter has to
//! write the variance into the expression. Likewise a lognormal residual has median-scale
//! prediction `f` and mean `f * exp(sigma^2/2)`.
//!
//! - **omega**: `k_i = CL_i / V_i` is the quantity with a stated population mean `K_MEAN`. With
//!   `eta_CL` and `eta_V` correlated, `k_i = K_MEAN * exp(eta_CL - eta_V - Var/2)` and
//!   `Var = Omega_CC + Omega_VV - 2 Omega_CV`, which reads a covariance (an off-diagonal cell) and
//!   is written twice, in variance/covariance form and in SD/correlation form.
//! - **sigma**: a lognormal residual with a mean-scale volume, `V_med = V_mean * exp(sigma^2/2)`.
//!
//! The generator is deliberately **not** production simulation: it draws every random number
//! itself, from a plain xorshift, and evaluates the truth's own closed forms.

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const DOSE: f64 = 100.0;
pub const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
pub const SUBJECTS: usize = 80;

/// Omega scenario truth.
pub const TRUE_V: f64 = 20.0;
pub const TRUE_K_MEAN: f64 = 0.20;
/// `[[CL, CL], [CL, V]; [V, CL], [V, V]]`.
pub const TRUE_OMEGA: [[f64; 2]; 2] = [[0.25, 0.04], [0.04, 0.16]];
pub const TRUE_SIGMA_ADD: f64 = 0.05;
pub const TRUE_SIGMA_PROP: f64 = 0.10;

/// Sigma scenario truth: a mean-scale volume and the lognormal residual SD on the log scale.
pub const TRUE_V_MEAN: f64 = 20.0;
pub const TRUE_CL: f64 = 4.0;
pub const TRUE_SIGMA_LN: f64 = 0.50;
pub const TRUE_OMEGA_DIAG: f64 = 0.09;

/// `Var(eta_CL - eta_V)`, the variance the mean-scale rate constant corrects for.
pub fn rate_log_variance(omega: &[[f64; 2]; 2]) -> f64 {
    omega[0][0] + omega[1][1] - 2.0 * omega[0][1]
}

/// A plain xorshift + Box-Muller, so the generated data owe nothing to the production RNG.
pub struct Rng(pub u64);

impl Rng {
    pub fn seeded(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn record(subject: &str, row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time,
        order: if matches!(event, EventKind::BolusDose { .. }) {
            Some(0)
        } else {
            None
        },
        source_row: row,
        event,
    }
}

pub fn subject_records(subject: &str, concentrations: &[(f64, f64)]) -> Vec<EventRecord> {
    let mut records = vec![record(
        subject,
        0,
        0.0,
        EventKind::BolusDose { amount: DOSE },
    )];
    for (row, &(time, value)) in concentrations.iter().enumerate() {
        records.push(record(
            subject,
            row + 1,
            time,
            EventKind::Observation { value },
        ));
    }
    records
}

/// Omega scenario cohort: correlated lognormal etas, a mean-scale rate constant, and a
/// combined additive-plus-proportional residual.
pub fn omega_cohort(seed: u64, subjects: usize) -> SegmentedPopulation {
    let mut rng = Rng::seeded(seed);
    // Cholesky of the true covariance, by hand.
    let l00 = TRUE_OMEGA[0][0].sqrt();
    let l10 = TRUE_OMEGA[1][0] / l00;
    let l11 = (TRUE_OMEGA[1][1] - l10 * l10).sqrt();
    let correction = 0.5 * rate_log_variance(&TRUE_OMEGA);
    let mut records = Vec::new();
    for index in 0..subjects {
        let (z0, z1) = (rng.normal(), rng.normal());
        let (eta_cl, eta_v) = (l00 * z0, l10 * z0 + l11 * z1);
        let v = TRUE_V * math::exp(eta_v);
        let k = TRUE_K_MEAN * math::exp(eta_cl - eta_v - correction);
        let observations: Vec<(f64, f64)> = TIMES
            .iter()
            .map(|&t| {
                let f = DOSE / v * math::exp(-k * t);
                let y = f * (1.0 + TRUE_SIGMA_PROP * rng.normal()) + TRUE_SIGMA_ADD * rng.normal();
                (t, y.max(1e-6))
            })
            .collect();
        records.extend(subject_records(&format!("S{index:03}"), &observations));
    }
    compile_events(&records).unwrap()
}

/// Sigma scenario cohort: a lognormal residual around a median-scale prediction whose volume is
/// the mean-scale `TRUE_V_MEAN * exp(sigma^2 / 2)`.
pub fn sigma_cohort(seed: u64, subjects: usize) -> SegmentedPopulation {
    let mut rng = Rng::seeded(seed);
    let sd = TRUE_OMEGA_DIAG.sqrt();
    let median_volume = TRUE_V_MEAN * math::exp(0.5 * TRUE_SIGMA_LN * TRUE_SIGMA_LN);
    let mut records = Vec::new();
    for index in 0..subjects {
        let (eta_cl, eta_v) = (sd * rng.normal(), sd * rng.normal());
        let (cl, v) = (
            TRUE_CL * math::exp(eta_cl),
            median_volume * math::exp(eta_v),
        );
        let observations: Vec<(f64, f64)> = TIMES
            .iter()
            .map(|&t| {
                let median = DOSE / v * math::exp(-cl / v * t);
                (t, median * math::exp(TRUE_SIGMA_LN * rng.normal()))
            })
            .collect();
        records.extend(subject_records(&format!("S{index:03}"), &observations));
    }
    compile_events(&records).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(serde_json::to_vec(document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn omega_cell(row: &str, col: &str, form: &str) -> Value {
    json!({"op": "omega", "block": "IIV", "row": row, "col": col, "form": form})
}

fn times(factor: f64, node: Value) -> Value {
    json!({"op": "multiply", "args": [{"op": "constant", "value": factor}, node]})
}

/// How the omega scenario's rate-constant model treats the mean scale.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum OmegaModel {
    /// `exp(-Var/2)` written with variance and covariance cells.
    VarianceForm,
    /// The same quantity written with SD and correlation cells: `s_C^2 + s_V^2 - 2 rho s_C s_V`.
    SdForm,
    /// No correction: the estimated `K` is the median-scale rate constant.
    Naive,
    /// The variance-form expression with the SD and correlation forms substituted for the
    /// variance and covariance cells: the confusion a mandatory `form` exists to rule out.
    WrongForm,
}

impl OmegaModel {
    pub fn name(self) -> &'static str {
        match self {
            OmegaModel::VarianceForm => "variance_form",
            OmegaModel::SdForm => "sd_form",
            OmegaModel::Naive => "naive",
            OmegaModel::WrongForm => "wrong_form",
        }
    }

    fn correction(self) -> Option<Value> {
        let variance = |value: Value| json!({"op": "exp", "arg": times(-0.5, value)});
        match self {
            OmegaModel::Naive => None,
            OmegaModel::VarianceForm => Some(variance(json!({"op": "add", "args": [
                omega_cell("ETA_CL", "ETA_CL", "variance"),
                omega_cell("ETA_V", "ETA_V", "variance"),
                times(-2.0, omega_cell("ETA_CL", "ETA_V", "variance"))]}))),
            OmegaModel::SdForm => {
                let (s_c, s_v, rho) = (
                    omega_cell("ETA_CL", "ETA_CL", "sd"),
                    omega_cell("ETA_V", "ETA_V", "sd"),
                    omega_cell("ETA_CL", "ETA_V", "sd"),
                );
                Some(variance(json!({"op": "add", "args": [
                    {"op": "multiply", "args": [s_c.clone(), s_c.clone()]},
                    {"op": "multiply", "args": [s_v.clone(), s_v.clone()]},
                    times(-2.0, json!({"op": "multiply", "args": [rho, s_c, s_v]}))]})))
            }
            OmegaModel::WrongForm => Some(variance(json!({"op": "add", "args": [
                omega_cell("ETA_CL", "ETA_CL", "sd"),
                omega_cell("ETA_V", "ETA_V", "sd"),
                times(-2.0, omega_cell("ETA_CL", "ETA_V", "sd"))]}))),
        }
    }

    /// The model package, with parameters at the given values.
    pub fn document(self, v: f64, k: f64, omega: [[f64; 2]; 2], sigma: (f64, f64)) -> Value {
        let mut cl_args = vec![
            json!({"op": "fixed", "id": "K"}),
            json!({"op": "fixed", "id": "V"}),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}),
        ];
        cl_args.extend(self.correction());
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": format!("omega-mean-scale-{}", self.name()),
                "parameters": [
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "K", "value": k, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                    {"id": "SIGMA_PROP", "value": sigma.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": omega}],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"},
                     "expression": {"op": "multiply", "args": cl_args}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "V"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "conc", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "combined_normal",
                                    "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    /// A start perturbed off the truth on every parameter the fit has to move.
    pub fn start_document(self) -> Value {
        self.document(
            TRUE_V * 0.8,
            TRUE_K_MEAN * 1.5,
            [[0.12, 0.0], [0.0, 0.10]],
            (TRUE_SIGMA_ADD * 2.0, TRUE_SIGMA_PROP * 2.0),
        )
    }

    pub fn start_plan(self) -> ExecutableModelPlan {
        compile(&self.start_document())
    }
}

/// How the sigma scenario's volume treats the lognormal mean scale.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum SigmaModel {
    /// `V_med = V * exp(sigma^2 / 2)`: `sigma` read in its variance form.
    VarianceForm,
    /// No correction: the estimated `V` is the median-scale volume.
    Naive,
    /// `V_med = V * exp(sigma / 2)`: the scale form where the variance form is needed.
    WrongForm,
}

impl SigmaModel {
    pub fn name(self) -> &'static str {
        match self {
            SigmaModel::VarianceForm => "variance_form",
            SigmaModel::Naive => "naive",
            SigmaModel::WrongForm => "wrong_form",
        }
    }

    pub fn document(self, v: f64, cl: f64, omega: f64, sigma_ln: f64) -> Value {
        let mut v_args = vec![
            json!({"op": "fixed", "id": "V"}),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}),
        ];
        let read = |form: &str| json!({"op": "sigma", "id": "SIGMA_LN", "form": form});
        match self {
            SigmaModel::VarianceForm => {
                v_args.push(json!({"op": "exp", "arg": times(0.5, read("variance"))}))
            }
            SigmaModel::WrongForm => {
                v_args.push(json!({"op": "exp", "arg": times(0.5, read("scale"))}))
            }
            SigmaModel::Naive => {}
        }
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": format!("sigma-mean-scale-{}", self.name()),
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_LN", "value": sigma_ln, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[omega, 0.0], [0.0, omega]]}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"},
                     "expression": {"op": "multiply", "args": v_args}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "conc", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "log_normal", "sigma_log": "SIGMA_LN"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    pub fn start_plan(self) -> ExecutableModelPlan {
        compile(&self.document(TRUE_V_MEAN * 0.7, TRUE_CL * 1.4, 0.15, TRUE_SIGMA_LN * 1.6))
    }
}

/// A fit's estimates by parameter id, its final Laplace objective and its stopping state.
pub struct Fitted {
    pub fixed: BTreeMap<String, f64>,
    pub residual: BTreeMap<String, f64>,
    pub omega: Vec<Vec<f64>>,
    pub objective: f64,
    pub converged: bool,
    pub gradient_norm: f64,
}

pub fn fit(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Fitted {
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        plan,
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .expect("the fit runs");
    let fitted = result.model.compile().expect("the fitted model recompiles");
    Fitted {
        fixed: fitted.fixed_parameter_values().into_iter().collect(),
        residual: fitted.residual_parameter_values().into_iter().collect(),
        omega: fitted.omega.clone(),
        objective: result.objective,
        converged: result.converged,
        gradient_norm: result
            .iterations
            .last()
            .map_or(f64::NAN, |iteration| iteration.gradient_norm),
    }
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}
