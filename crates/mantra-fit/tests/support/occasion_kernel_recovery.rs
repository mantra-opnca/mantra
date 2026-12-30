//! Shared support for issue #100's parameter recovery through the occasion-aware Laplace fit on
//! the kernels that gained occasion derivative orders there (Michaelis-Menten, zero-order elimination, `mammillary_linear`
//! and `matrix_exponential`), with a naive control on the very same data.
//!
//! The data are generated here from a model-independent integrator (classical RK4 on the kernel's
//! own ODE with a fixed fine step, doses added to the state, parameters switched at each dose), with
//! a plain xorshift RNG, so neither the kernels nor the fit's own simulator produce the data they
//! are then asked to recover. The true model has a subject effect on one rate parameter and an
//! independent occasion effect on the same parameter. The naive control fits the same data with no
//! occasion effect: its between-occasion variability has nowhere to go but the residual, so the
//! residual SD it reports is inflated, which is the operational reason to fit the occasion block.

#![allow(dead_code)]

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{fit_any, fit_with_optimizer, AnyFitResult, FitConfig, OptimizerKind};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

pub const SUBJECTS: usize = 36;
pub const DOSE_TIMES: [f64; 3] = [0.0, 12.0, 24.0];
pub const SAMPLE_OFFSETS: [f64; 3] = [1.0, 4.0, 9.0];
pub const DOSE: f64 = 400.0;
pub const OMEGA_VAR: f64 = 0.04;
pub const PI_VAR: f64 = 0.09;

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

/// Classical RK4 with a fixed fine step: the integrator the data come from.
pub fn rk4(rhs: &dyn Fn(&[f64]) -> Vec<f64>, state: &mut [f64], span: f64) {
    let steps = (span / 0.005).ceil().max(1.0) as usize;
    let h = span / steps as f64;
    let add = |a: &[f64], b: &[f64], s: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + s * y).collect()
    };
    for _ in 0..steps {
        let k1 = rhs(state);
        let k2 = rhs(&add(state, &k1, h / 2.0));
        let k3 = rhs(&add(state, &k2, h / 2.0));
        let k4 = rhs(&add(state, &k3, h));
        for i in 0..state.len() {
            state[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
}

/// How between-occasion variability is declared: not at all (the naive control), as an
/// occasion-level block, or as lumped group etas.
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Plain,
    Occasion,
    Lumped,
}

#[derive(Clone, Copy)]
pub enum Kernel {
    MichaelisMenten,
    ZeroOrder,
    Mammillary,
    MatrixExponential,
    Transit,
}

impl Kernel {
    pub const ALL: [Kernel; 5] = [
        Kernel::MichaelisMenten,
        Kernel::ZeroOrder,
        Kernel::Mammillary,
        Kernel::MatrixExponential,
        Kernel::Transit,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MichaelisMenten => "michaelis_menten",
            Self::ZeroOrder => "zero_order",
            Self::Mammillary => "mammillary",
            Self::MatrixExponential => "matrix_exponential",
            Self::Transit => "transit",
        }
    }

    /// `(id, true value)` of the structural parameters; the first one carries the subject and
    /// occasion effects.
    pub fn truth(self) -> Vec<(&'static str, f64)> {
        match self {
            Self::MichaelisMenten => vec![("VMAX", 50.0), ("KM", 100.0), ("V", 10.0)],
            Self::ZeroOrder => vec![("K0", 20.0), ("V", 50.0)],
            Self::Mammillary => vec![("CL", 4.0), ("V", 20.0), ("Q", 3.0), ("V2", 30.0)],
            // Rate constants directly: the model reads compartment amounts, from which only the
            // rates (not a volume scale) are identifiable.
            Self::MatrixExponential => vec![("K10", 0.2), ("K12", 0.15), ("K21", 0.1)],
            // Three transit stages; the occasion effect is on ktr, and the doses are close enough
            // that amounts are still in the chain at every boundary.
            Self::Transit => vec![("KTR", 1.5), ("CL", 4.0), ("V", 20.0)],
        }
    }

    /// The residual SD in the units the endpoint is read in.
    pub fn sigma(self) -> f64 {
        match self {
            Self::MatrixExponential => 6.0,
            _ => 0.3,
        }
    }

    /// Concentration read at `t` after the last boundary: the state is advanced with RK4 under the
    /// occasion's own rate-parameter multiplier.
    pub fn concentration(
        self,
        truth: &[(&str, f64)],
        multiplier: f64,
        state: &mut [f64],
        dt: f64,
    ) -> f64 {
        let p = |i: usize| truth[i].1;
        match self {
            Self::MichaelisMenten => {
                let vmax = p(0) * multiplier;
                let km = p(1);
                rk4(&|s| vec![-vmax * s[0] / (km + s[0])], state, dt);
                state[0] / p(2)
            }
            Self::ZeroOrder => {
                let k0 = p(0) * multiplier;
                state[0] = (state[0] - k0 * dt).max(0.0);
                state[0] / p(1)
            }
            Self::Mammillary => {
                let (cl, v, q, v2) = (p(0) * multiplier, p(1), p(2), p(3));
                rk4(
                    &|s| {
                        vec![
                            -(cl / v + q / v) * s[0] + q / v2 * s[1],
                            q / v * s[0] - q / v2 * s[1],
                        ]
                    },
                    state,
                    dt,
                );
                state[0] / v
            }
            Self::Transit => {
                let (ktr, cl, v) = (p(0) * multiplier, p(1), p(2));
                rk4(
                    &|s| {
                        vec![
                            -ktr * s[0],
                            ktr * (s[0] - s[1]),
                            ktr * (s[1] - s[2]),
                            ktr * s[2] - cl / v * s[3],
                        ]
                    },
                    state,
                    dt,
                );
                state[3] / v
            }
            Self::MatrixExponential => {
                let (k10, k12, k21) = (p(0) * multiplier, p(1), p(2));
                rk4(
                    &|s| vec![-(k10 + k12) * s[0] + k21 * s[1], k12 * s[0] - k21 * s[1]],
                    state,
                    dt,
                );
                state[0]
            }
        }
    }

    pub fn state_width(self) -> usize {
        match self {
            Self::MichaelisMenten | Self::ZeroOrder => 1,
            Self::Transit => 4,
            _ => 2,
        }
    }

    /// Dose times: one occasion per dose. The transit doses are close together so a dose is still
    /// being absorbed when the next occasion opens.
    pub fn dose_times(self) -> [f64; 3] {
        match self {
            Self::Transit => [0.0, 4.0, 8.0],
            _ => DOSE_TIMES,
        }
    }

    pub fn sample_offsets(self) -> [f64; 3] {
        match self {
            Self::Transit => [0.75, 1.75, 3.5],
            _ => SAMPLE_OFFSETS,
        }
    }

    /// The model document: `mode` adds the occasion effects on the same rate parameter.
    pub fn model(self, values: &[(&str, f64)], pi_var: f64, sigma: f64, mode: Mode) -> Value {
        let rate = match self {
            Self::MichaelisMenten => "VMAX",
            Self::ZeroOrder => "K0",
            Self::MatrixExponential => "K10",
            Self::Mammillary => "CL",
            Self::Transit => "KTR",
        };
        let eta = format!("ETA_{rate}");
        let kappa = format!("KAPPA_{rate}");
        let mut effects = vec![json!({"op": "random_effect", "id": eta})];
        match mode {
            Mode::Plain => {}
            Mode::Occasion => effects.push(json!({"op": "random_effect", "id": kappa})),
            Mode::Lumped => {
                for g in 1..=3 {
                    effects.push(json!({"op": "random_effect", "id": format!("ETA_OCC{g}")}));
                }
            }
        }
        let with_effects = json!({"op": "multiply", "args": [{"op": "fixed", "id": rate},
            {"op": "exp", "arg": if effects.len() == 1 { effects[0].clone() }
                else { json!({"op": "add", "args": effects}) }}]});
        let fixed = |id: &str| json!({"op": "fixed", "id": id});
        let structural: Vec<Value> = values
            .iter()
            .map(|(id, v)| {
                json!({"id": id, "value": v, "unit": {"symbol": unit_of(id)}, "domain": "positive",
                    "role": "structural"})
            })
            .collect();
        let mut parameters = structural;
        parameters.push(json!({"id": "SIGMA", "value": sigma,
            "unit": {"symbol": if matches!(self, Self::MatrixExponential) { "mg" } else { "mg/L" }},
            "domain": "nonnegative", "role": "residual"}));
        let mut random_effects =
            vec![json!({"id": "IIV", "effects": [eta], "covariance": [[OMEGA_VAR]]})];
        let mut iov_lumped = json!([]);
        match mode {
            Mode::Plain => {}
            Mode::Occasion => random_effects.push(
                json!({"id": "IOV", "effects": [kappa], "covariance": [[pi_var]],
                    "level": {"occasion": {"trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"}}}),
            ),
            Mode::Lumped => {
                let mut covariance = vec![vec![0.0; 4]; 4];
                covariance[0][0] = OMEGA_VAR;
                for (g, row) in covariance.iter_mut().enumerate().skip(1) {
                    row[g] = pi_var;
                }
                // `same` ties the three group etas to one fitted variance, which is exactly the
                // occasion block's single variance.
                random_effects = vec![json!({"id": "IIV",
                    "effects": [eta, "ETA_OCC1", "ETA_OCC2", "ETA_OCC3"],
                    "covariance": covariance,
                    "same": [{"source": ["ETA_OCC1"],
                        "replicas": [["ETA_OCC2"], ["ETA_OCC3"]]}],
                    "structure": {"kind": "block_diagonal",
                        "blocks": [[eta], ["ETA_OCC1"], ["ETA_OCC2"], ["ETA_OCC3"]]}})];
                iov_lumped = json!([{
                    "id": "IOV_LUMPED",
                    "parameter": match self {
                        Self::MichaelisMenten => "Vmax_i",
                        Self::ZeroOrder => "K0_i",
                        Self::Mammillary => "CL_i",
                        Self::MatrixExponential => "K10_i",
                        Self::Transit => "KTR_i",
                    },
                    "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"},
                    "max_groups": 3, "group_etas": ["ETA_OCC1", "ETA_OCC2", "ETA_OCC3"]}]);
            }
        }
        let (components, individual, prediction) = match self {
            Self::MichaelisMenten => (
                json!([{"kind": "one_compartment_michaelis_menten", "id": "PK",
                    "vmax": "Vmax_i", "km": "Km_i", "volume": "V_i"}]),
                json!([{"id": "Vmax_i", "unit": {"symbol": unit_of("Vmax_i")}, "expression": with_effects},
                    {"id": "Km_i", "unit": {"symbol": unit_of("Km_i")}, "expression": fixed("KM")},
                    {"id": "V_i", "unit": {"symbol": unit_of("V_i")}, "expression": fixed("V")}]),
                json!("central_concentration"),
            ),
            Self::ZeroOrder => (
                json!([{"kind": "one_compartment_zero_order_elimination", "id": "PK",
                    "k0": "K0_i", "volume": "V_i"}]),
                json!([{"id": "K0_i", "unit": {"symbol": unit_of("K0_i")}, "expression": with_effects},
                    {"id": "V_i", "unit": {"symbol": unit_of("V_i")}, "expression": fixed("V")}]),
                json!("central_concentration"),
            ),
            Self::Mammillary => (
                json!([{"kind": "mammillary_linear", "id": "PK",
                    "dosing": {"mode": "direct", "route": "iv_bolus"},
                    "central_clearance": "CL_i", "central_volume": "V_i",
                    "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}]}]),
                json!([{"id": "CL_i", "unit": {"symbol": unit_of("CL_i")}, "expression": with_effects},
                    {"id": "V_i", "unit": {"symbol": unit_of("V_i")}, "expression": fixed("V")},
                    {"id": "Q_i", "unit": {"symbol": unit_of("Q_i")}, "expression": fixed("Q")},
                    {"id": "V2_i", "unit": {"symbol": unit_of("V2_i")}, "expression": fixed("V2")}]),
                json!("central_concentration"),
            ),
            Self::Transit => (
                json!([{"kind": "transit_absorption_linear", "id": "PK",
                    "central_clearance": "CL_i", "central_volume": "V_i", "peripherals": [],
                    "absorption": {"model": "transit", "rate": "KTR_i", "n": 3.0}}]),
                json!([{"id": "KTR_i", "unit": {"symbol": unit_of("KTR_i")}, "expression": with_effects},
                    {"id": "CL_i", "unit": {"symbol": unit_of("CL_i")}, "expression": fixed("CL")},
                    {"id": "V_i", "unit": {"symbol": unit_of("V_i")}, "expression": fixed("V")}]),
                json!("central_concentration"),
            ),
            Self::MatrixExponential => (
                json!([{"kind": "matrix_exponential", "id": "PK",
                    "compartments": ["Central", "Peripheral"],
                    "transfers": [{"from": "Central", "to": "Peripheral", "rate": "K12_i"},
                        {"from": "Peripheral", "to": "Central", "rate": "K21_i"}],
                    "eliminations": [{"compartment": "Central", "rate": "K10_i"}],
                    "dose_compartment": "Central"}]),
                json!([{"id": "K10_i", "unit": {"symbol": unit_of("K10_i")}, "expression": with_effects},
                    {"id": "K12_i", "unit": {"symbol": unit_of("K12_i")}, "expression": fixed("K12")},
                    {"id": "K21_i", "unit": {"symbol": unit_of("K21_i")}, "expression": fixed("K21")}]),
                json!({"compartment": {"id": "Central"}}),
            ),
        };
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": format!("{}-recovery", self.label()),
                "parameters": parameters,
                "random_effects": random_effects,
                "iov_lumped": iov_lumped,
                "individual_parameters": individual,
                "components": components,
                "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }
}

/// The unit a parameter (or its individual value, `<id>_i`) must carry for the kernels' unit check.
pub fn unit_of(id: &str) -> &'static str {
    match id.trim_end_matches("_i") {
        "CL" | "Q" => "L/h",
        "V" | "V2" => "L",
        "VMAX" | "K0" | "Vmax" => "mg/h",
        "KM" | "Km" => "mg",
        "K10" | "K12" | "K21" | "KTR" => "1/h",
        other => panic!("no unit for {other}"),
    }
}

pub fn plan(document: &Value) -> ExecutableModelPlan {
    mantra_model::load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn population(kernel: Kernel, seed: u64, subjects: usize) -> SegmentedPopulation {
    let truth = kernel.truth();
    let mut rng = Rng(seed);
    let mut cohort = Vec::new();
    for s in 0..subjects {
        let id = format!("s{s}");
        let eta = OMEGA_VAR.sqrt() * rng.normal();
        let mut events = Vec::new();
        let mut row = 0;
        let mut state = vec![0.0; kernel.state_width()];
        let dose_times = kernel.dose_times();
        for (occasion, &dose_time) in dose_times.iter().enumerate() {
            let kappa = PI_VAR.sqrt() * rng.normal();
            let multiplier = math::exp(eta + kappa);
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.clone()),
                time: dose_time,
                order: None,
                source_row: row,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(DOSE),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            });
            row += 1;
            state[0] += DOSE;
            let mut last = dose_time;
            for &offset in &kernel.sample_offsets() {
                let t = dose_time + offset;
                let observed = kernel.concentration(&truth, multiplier, &mut state, t - last)
                    + kernel.sigma() * rng.normal();
                last = t;
                events.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId(id.clone()),
                    time: t,
                    order: None,
                    source_row: row,
                    event: EventKind::Observation {
                        value: observed.max(0.01),
                    },
                });
                row += 1;
            }
            // The rest of the interval runs under this occasion's own multiplier.
            if let Some(next) = dose_times.get(occasion + 1) {
                kernel.concentration(&truth, multiplier, &mut state, next - last);
            }
        }
        cohort.push(SubjectEvents {
            subject: SubjectId(id),
            events,
        });
    }
    let total_records = cohort.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects: cohort,
        total_records,
        declarations: Default::default(),
    }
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

pub fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-8,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    }
}

/// One fit's headline numbers, in the units of the model it was fitted to.
#[derive(Debug, Clone)]
pub struct FitSummary {
    pub converged: bool,
    pub iterations: usize,
    pub objective: f64,
    pub parameters: Vec<(String, f64)>,
    pub sigma: f64,
    pub omega: f64,
    /// The between-occasion variance: the occasion block's, or the mean of the three lumped group
    /// variances; `None` for the naive control, which has none.
    pub occasion_variance: Option<f64>,
}

pub const SEED: u64 = 0x100_0C0D_E100_0C0D;

pub fn start_of(kernel: Kernel) -> Vec<(&'static str, f64)> {
    // A start 30% off on every structural parameter.
    kernel
        .truth()
        .iter()
        .map(|(id, v)| (*id, v * 1.3))
        .collect()
}

fn structural(model: &ScientificModel, kernel: Kernel) -> Vec<(String, f64)> {
    kernel
        .truth()
        .iter()
        .map(|(id, _)| (id.to_string(), parameter(model, id)))
        .collect()
}

pub fn fit_occasion(kernel: Kernel, subjects: usize) -> FitSummary {
    let data = population(kernel, SEED, subjects);
    let fit = fit_trust_region_occasion(
        &plan(&kernel.model(&start_of(kernel), 0.2, 2.0 * kernel.sigma(), Mode::Occasion)),
        &data,
        &policy(),
        &OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 400,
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
    .unwrap_or_else(|e| panic!("{}: the occasion fit failed: {e}", kernel.label()));
    FitSummary {
        converged: fit.converged,
        iterations: fit.iterations.len(),
        objective: fit.objective,
        parameters: structural(&fit.model, kernel),
        sigma: parameter(&fit.model, "SIGMA"),
        omega: variance(&fit.model, "IIV"),
        occasion_variance: Some(variance(&fit.model, "IOV")),
    }
}

/// The same data with no occasion effect at all.
pub fn fit_naive(kernel: Kernel, subjects: usize) -> FitSummary {
    let data = population(kernel, SEED, subjects);
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan(&kernel.model(&start_of(kernel), 0.2, 2.0 * kernel.sigma(), Mode::Plain)),
        &data,
        &policy(),
        &FitConfig {
            max_iterations: 80,
            ..FitConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("{}: the naive fit failed: {e}", kernel.label()));
    FitSummary {
        converged: fit.converged,
        iterations: fit.iterations.len(),
        objective: fit.objective,
        parameters: structural(&fit.model, kernel),
        sigma: parameter(&fit.model, "SIGMA"),
        omega: variance(&fit.model, "IIV"),
        occasion_variance: None,
    }
}

/// The same data through three lumped group etas tied to one variance, and the default `Rtr`.
pub fn fit_lumped(kernel: Kernel, subjects: usize) -> FitSummary {
    let data = population(kernel, SEED, subjects);
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan(&kernel.model(&start_of(kernel), 0.2, 2.0 * kernel.sigma(), Mode::Lumped)),
        &data,
        &policy(),
        &FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-3,
            ..FitConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("{}: the lumped fit failed: {e}", kernel.label()));
    let covariance = &fit
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IIV")
        .unwrap()
        .covariance;
    FitSummary {
        converged: fit.converged,
        iterations: fit.iterations.len(),
        objective: fit.objective,
        parameters: structural(&fit.model, kernel),
        sigma: parameter(&fit.model, "SIGMA"),
        omega: covariance[0][0],
        occasion_variance: Some((1..4).map(|g| covariance[g][g]).sum::<f64>() / 3.0),
    }
}

/// The Michaelis-Menten model `Kernel::MichaelisMenten.model` writes, as a `generic_ode` (issue
/// #185): the same dynamics written for the central concentration, `dC/dt = -(Vmax/V) C /
/// (Km/V + C)`, with each bolus scaled by `1/V` through a bioavailability so the state is the
/// concentration the analytical kernel reads. A bioavailability must be dimensionless, so this
/// model declares `V` without a unit; it is the volume in litres all the same. Nonlinear in its
/// state, it executes on the integrator.
pub fn generic_ode_michaelis_menten(document: &Value) -> Value {
    let mut document = document.clone();
    let model = &mut document["scientific_model"];
    for parameter in model["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "V" {
            parameter["unit"] = json!({"symbol": "1"});
        }
    }
    let individual = model["individual_parameters"].as_array_mut().unwrap();
    for parameter in individual.iter_mut() {
        if parameter["id"] == "V_i" {
            parameter["unit"] = json!({"symbol": "1"});
        }
    }
    let read = |id: &str| json!({"op": "individual", "id": id});
    individual.push(json!({"id": "F_i", "unit": {"symbol": "1"},
        "expression": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
            "denominator": read("V_i")}}));
    model["dose_values"] = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    let central = json!({"op": "state", "id": "Central"});
    model["components"] = json!([{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "dosing": {"mode": "direct", "dose_compartment": "Central"},
        "derivatives": [{"op": "negate", "arg": {"op": "divide",
            "numerator": {"op": "multiply", "args": [
                {"op": "divide", "numerator": read("Vmax_i"), "denominator": read("V_i")},
                central.clone()]},
            "denominator": {"op": "add", "args": [
                {"op": "divide", "numerator": read("Km_i"), "denominator": read("V_i")},
                central]}}}]}]);
    model["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    document
}

/// An occasion-level fit through `mantra_fit::fit_any` (`rtr`, its default settings) of `plan`
/// on `data`, and its headline numbers.
pub fn fit_any_occasion(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    kernel: Kernel,
) -> FitSummary {
    let fit = match fit_any(
        OptimizerKind::Rtr,
        plan,
        data,
        policy,
        config,
        &Default::default(),
    )
    .unwrap_or_else(|e| panic!("{}: the occasion fit failed: {e}", kernel.label()))
    {
        AnyFitResult::Occasion(fit) => fit,
        other => panic!("an occasion plan was fitted as {}", other.optimizer()),
    };
    FitSummary {
        converged: fit.converged,
        iterations: fit.iterations.len(),
        objective: fit.objective,
        parameters: structural(&fit.model, kernel),
        sigma: parameter(&fit.model, "SIGMA"),
        omega: variance(&fit.model, "IIV"),
        occasion_variance: Some(variance(&fit.model, "IOV")),
    }
}
