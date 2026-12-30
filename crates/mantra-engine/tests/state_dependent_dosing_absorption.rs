//! Issue #99 (Part B): model-sourced dose quantities and readable absorption stages for the
//! absorption-history kernels.
//!
//! `mammillary_linear` `absorption` dosing and `transit_absorption_linear` keep a dose *history*;
//! every dose's quantities are resolved once at its nominal time from the pre-dose amounts —
//! the disposition compartments and the absorption stages — and stored in that dose's entry.
//!
//! The oracle is an explicit ODE chain integrated with fixed-step RK4, its dose events applied by
//! hand from the oracle's *own* state: every dose owns its stage compartments (a first-order
//! depot, or a zero-order reservoir that feeds central at a constant rate while active), and the
//! test code evaluates each dose's F/lag/amount/duration/fractions from that state. Nothing is
//! shared with the closed-form spectral kernels, the history superposition, or the scheduler
//! under test. Each scenario reads a *different* amount for a *different* quantity, and a probe
//! parameter per readable name reports every compartment and stage at each observation (through
//! `simulate_subject_with_event_scoped_values`), so a wrong stage formula, a stale read, a
//! mis-timed lag, or a dropped derivative fails a specific assertion.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_event_scoped_values,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 3.0;
const V: f64 = 15.0;
const Q1: f64 = 2.0;
const V2: f64 = 30.0;
const Q2: f64 = 0.8;
const V3: f64 = 20.0;
const KA: f64 = 0.9;
const TK0: f64 = 2.0;
const TLAG: f64 = 0.4;
const F0: f64 = 0.75;
const D50: f64 = 40.0;
const L0: f64 = 0.3;
const A0: f64 = 100.0;

/// `[ETA_CL, ETA_KA, ETA_LAG, ETA_TK0, ETA_F]`.
const ETA: [f64; 5] = [0.10, -0.15, 0.20, -0.10, 0.12];

const DOSE_TIMES: [f64; 4] = [0.0, 4.0, 8.0, 8.5];
const RECORDED_AMOUNTS: [f64; 4] = [100.0, 80.0, 120.0, 60.0];
const OBS_TIMES: [f64; 14] = [
    0.5, 1.0, 1.7, 2.5, 3.5, 5.0, 6.0, 7.0, 8.25, 9.0, 10.3, 12.0, 15.0, 20.0,
];

// --------------------------------------------------------------------------------------------
// Model documents
// --------------------------------------------------------------------------------------------

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn eta(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}
fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn add(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}
fn multiply(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}
fn divide(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}
fn subtract(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}
fn exp(arg: Value) -> Value {
    json!({"op": "exp", "arg": arg})
}
fn scaled_exp(base: &str, effect: &str) -> Value {
    multiply(vec![fixed(base), exp(eta(effect))])
}
/// `1 + state(name)/D50`.
fn crowding(name: &str) -> Value {
    add(vec![constant(1.0), divide(state(name), fixed("D50"))])
}
fn source_event() -> Value {
    json!({"source": "event"})
}
fn source_individual(id: &str) -> Value {
    json!({"source": "individual", "id": id})
}
fn source_literal(value: f64) -> Value {
    json!({"source": "literal", "value": value})
}
fn individual_parameter(id: &str, unit: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": unit}, "expression": expression})
}
fn parameter(id: &str, value: f64, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit},
           "domain": "positive", "role": "structural"})
}

/// The probe parameter names of a model: every readable amount, reported at each observation.
fn probe_id(name: &str) -> String {
    format!("P_{name}")
}

/// A `mammillary_linear` absorption model with `peripherals` peripheral compartments (0..=2),
/// the disposition individuals, the scenario's own `individuals` and `absorption` model, and one
/// probe per name in `probes` (each reads that amount).
fn document(
    absorption: Value,
    individuals: Vec<Value>,
    peripherals: usize,
    probes: &[&str],
) -> Value {
    let mut parameters = vec![
        parameter("CL", CL, "L/h"),
        parameter("V", V, "L"),
        parameter("Q1", Q1, "L/h"),
        parameter("V2", V2, "L"),
        parameter("Q2", Q2, "L/h"),
        parameter("V3", V3, "L"),
        parameter("KA", KA, "1/h"),
        parameter("TK0", TK0, "h"),
        parameter("TLAG", TLAG, "h"),
        parameter("F0", F0, "1"),
        parameter("D50", D50, "mg"),
        parameter("L0", L0, "h"),
        parameter("A0", A0, "mg"),
        json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg/L"},
               "domain": "nonnegative", "role": "residual"}),
    ];
    parameters.retain(|_| true);
    let mut individual_parameters = vec![
        individual_parameter("CL_i", "L/h", scaled_exp("CL", "ETA_CL")),
        individual_parameter("V_i", "L", fixed("V")),
        individual_parameter("Q1_i", "L/h", fixed("Q1")),
        individual_parameter("V2_i", "L", fixed("V2")),
        individual_parameter("Q2_i", "L/h", fixed("Q2")),
        individual_parameter("V3_i", "L", fixed("V3")),
    ];
    individual_parameters.extend(individuals);
    for name in probes {
        individual_parameters.push(individual_parameter(&probe_id(name), "mg", state(name)));
    }
    let peripheral_list: Vec<Value> = [("Q1_i", "V2_i"), ("Q2_i", "V3_i")]
        .iter()
        .take(peripherals)
        .map(|(q, v)| json!({"clearance": q, "volume": v}))
        .collect();
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "absorption-state-dependent",
            "parameters": parameters,
            "random_effects": [{
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_KA", "ETA_LAG", "ETA_TK0", "ETA_F"],
                "covariance": [[0.09, 0.0, 0.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.04, 0.0, 0.0], [0.0, 0.0, 0.0, 0.03, 0.0],
                               [0.0, 0.0, 0.0, 0.0, 0.02]]}],
            "individual_parameters": individual_parameters,
            "components": [{
                "kind": "mammillary_linear", "id": "PK",
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": peripheral_list,
                "dosing": {"mode": "absorption", "model": absorption}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn plan(document: &Value) -> ExecutableModelPlan {
    compile(document).unwrap()
}

// --------------------------------------------------------------------------------------------
// Events
// --------------------------------------------------------------------------------------------

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// Four doses (0, 4, 8, 8.5 h) and the observations. `recorded_amount` says whether the events
/// carry the amount; `recorded_lag` an event-supplied lag per dose.
fn subject(recorded_amount: bool, recorded_lag: Option<[f64; 4]>) -> SubjectEvents {
    subject_on(&OBS_TIMES, recorded_amount, recorded_lag)
}

fn subject_on(
    observation_times: &[f64],
    recorded_amount: bool,
    recorded_lag: Option<[f64; 4]>,
) -> SubjectEvents {
    let mut records = Vec::new();
    let mut timeline: Vec<(f64, Option<usize>)> = DOSE_TIMES
        .iter()
        .enumerate()
        .map(|(index, time)| (*time, Some(index)))
        .collect();
    timeline.extend(observation_times.iter().map(|time| (*time, None)));
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (row, (time, dose)) in timeline.into_iter().enumerate() {
        let event = match dose {
            Some(index) => EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: recorded_amount.then_some(RECORDED_AMOUNTS[index]),
                rate: None,
                duration: None,
                lag: recorded_lag.map(|lags| lags[index]),
                bioavailability: None,
                tags: Default::default(),
            },
            None => EventKind::Observation { value: 1.0 },
        };
        records.push(record(row, time, event));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

// --------------------------------------------------------------------------------------------
// Independent oracle: an explicit ODE chain with hand-applied dose events
// --------------------------------------------------------------------------------------------

/// What the oracle reads at a dose's nominal time or an observation.
#[derive(Clone, Debug)]
struct Reads {
    central: f64,
    peripherals: Vec<f64>,
    /// One value per named stage of the scenario (`Scenario::stage_names`).
    stages: Vec<f64>,
}

impl Reads {
    fn unabsorbed(&self) -> f64 {
        self.stages.iter().sum()
    }
    fn get(&self, name: &str, stage_names: &[&str]) -> f64 {
        match name {
            "central" => self.central,
            "unabsorbed" => self.unabsorbed(),
            other if other.starts_with("peripheral_") => {
                self.peripherals[other["peripheral_".len()..].parse::<usize>().unwrap() - 1]
            }
            other => {
                self.stages[stage_names
                    .iter()
                    .position(|n| *n == other)
                    .unwrap_or_else(|| panic!("no stage {other}"))]
            }
        }
    }
}

/// One stage compartment of a dose: it starts at `lag` after the dose's nominal time holding
/// `amount`, decays first-order at `k`, and while a zero-order phase is active drains at `z`
/// into central.
#[derive(Clone, Debug)]
struct StagePlan {
    /// Index into the scenario's stage names.
    name: usize,
    lag: f64,
    amount: f64,
    k: f64,
    z: f64,
    /// Zero-order phase length (`0` for none).
    z_duration: f64,
    /// A first-order rate that takes effect this long after the stage starts.
    k_switch: Option<(f64, f64)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    FirstOrder,
    ZeroOrderDuration,
    Parallel,
    K0ka,
    K0kaStar,
}

impl Scenario {
    fn stage_names(self) -> &'static [&'static str] {
        match self {
            Self::FirstOrder | Self::ZeroOrderDuration => &["absorption"],
            Self::Parallel => &["absorption_1", "absorption_2"],
            Self::K0ka | Self::K0kaStar => &["absorption_zero", "absorption_first"],
        }
    }

    fn peripherals(self) -> usize {
        match self {
            Self::FirstOrder | Self::ZeroOrderDuration => 1,
            Self::Parallel => 2,
            Self::K0ka | Self::K0kaStar => 0,
        }
    }

    /// The model document: each scenario reads a different amount for a different quantity.
    fn document(self) -> Value {
        let mut probes: Vec<&str> = vec!["central", "unabsorbed"];
        probes.extend(self.stage_names());
        let peripheral_names = ["peripheral_1", "peripheral_2"];
        probes.extend(peripheral_names.iter().take(self.peripherals()));
        // F = F0·exp(eta_F) / (1 + <amount>/D50); the amount read differs per scenario.
        let bioavailability = |reads: &str| {
            individual_parameter(
                "F_i",
                "1",
                divide(scaled_exp("F0", "ETA_F"), crowding(reads)),
            )
        };
        let lag = |reads: &str| {
            individual_parameter(
                "LAG_i",
                "h",
                multiply(vec![scaled_exp("L0", "ETA_LAG"), crowding(reads)]),
            )
        };
        let plain_ka = individual_parameter("KA_i", "1/h", scaled_exp("KA", "ETA_KA"));
        let plain_duration = individual_parameter("TK0_i", "h", scaled_exp("TK0", "ETA_TK0"));
        let plain_lag = individual_parameter("TLAG_i", "h", scaled_exp("TLAG", "ETA_LAG"));
        match self {
            Self::FirstOrder => document(
                json!({"model": "first_order", "amount": source_event(),
                       "rate": source_individual("KAS_i"),
                       "lag": source_individual("LAG_i"),
                       "bioavailability": source_individual("F_i")}),
                vec![
                    individual_parameter(
                        "KAS_i",
                        "1/h",
                        divide(scaled_exp("KA", "ETA_KA"), crowding("unabsorbed")),
                    ),
                    lag("central"),
                    bioavailability("absorption"),
                ],
                1,
                &probes,
            ),
            Self::ZeroOrderDuration => document(
                json!({"model": "zero_order", "amount": source_individual("AMT_i"),
                       "duration": source_individual("DUR_i"),
                       "lag": source_literal(0.3),
                       "bioavailability": source_individual("F_i")}),
                vec![
                    individual_parameter(
                        "AMT_i",
                        "mg",
                        divide(fixed("A0"), crowding("peripheral_1")),
                    ),
                    individual_parameter(
                        "DUR_i",
                        "h",
                        multiply(vec![scaled_exp("TK0", "ETA_TK0"), crowding("unabsorbed")]),
                    ),
                    bioavailability("absorption"),
                ],
                1,
                &probes,
            ),
            Self::Parallel => document(
                json!({"model": "parallel", "amount": source_event(),
                       "bioavailability": source_individual("F_i"),
                       "pathways": [
                           {"kind": "zero_order", "fraction": source_individual("FZ_i"),
                            "duration": source_individual("TK0_i"), "lag": source_literal(0.2)},
                           {"kind": "first_order", "fraction": source_individual("FO_i"),
                            "rate": source_individual("KA_i"), "lag": source_individual("LAG_i")}]}),
                vec![
                    plain_ka,
                    plain_duration,
                    bioavailability("unabsorbed"),
                    lag("central"),
                    individual_parameter(
                        "FZ_i",
                        "1",
                        divide(constant(0.7), crowding("absorption_1")),
                    ),
                    individual_parameter("FO_i", "1", subtract(constant(1.0), individual("FZ_i"))),
                ],
                2,
                &probes,
            ),
            Self::K0ka => document(
                json!({"model": "k0ka", "amount": source_event(),
                       "zero_order_fraction": source_individual("FK_i"),
                       "duration": source_individual("DK_i"),
                       "rate": source_individual("KA_i"),
                       "lag": source_individual("TLAG_i"),
                       "bioavailability": source_individual("F_i")}),
                vec![
                    plain_ka,
                    plain_lag,
                    bioavailability("unabsorbed"),
                    individual_parameter(
                        "FK_i",
                        "1",
                        add(vec![
                            constant(0.3),
                            divide(constant(0.4), crowding("absorption_zero")),
                        ]),
                    ),
                    individual_parameter(
                        "DK_i",
                        "h",
                        multiply(vec![
                            scaled_exp("TK0", "ETA_TK0"),
                            crowding("absorption_first"),
                        ]),
                    ),
                ],
                0,
                &probes,
            ),
            Self::K0kaStar => document(
                json!({"model": "k0ka_star", "amount": source_event(),
                       "zero_order_fraction": source_individual("FK_i"),
                       "duration": source_individual("DK_i"),
                       "lag": source_event(),
                       "bioavailability": source_individual("F_i")}),
                vec![
                    bioavailability("unabsorbed"),
                    individual_parameter(
                        "FK_i",
                        "1",
                        add(vec![
                            constant(0.3),
                            divide(constant(0.4), crowding("absorption_zero")),
                        ]),
                    ),
                    individual_parameter(
                        "DK_i",
                        "h",
                        multiply(vec![
                            scaled_exp("TK0", "ETA_TK0"),
                            crowding("absorption_first"),
                        ]),
                    ),
                ],
                0,
                &probes,
            ),
        }
    }

    /// The scenario's dose resolution, in plain `f64`, from what the oracle's own state holds.
    fn resolve(self, dose: usize, reads: &Reads, eta: &[f64]) -> Vec<StagePlan> {
        let names = self.stage_names();
        let crowd = |name: &str| 1.0 + reads.get(name, names) / D50;
        let f_from = |name: &str| F0 * math::exp(eta[4]) / crowd(name);
        let recorded = RECORDED_AMOUNTS[dose];
        let ka_plain = KA * math::exp(eta[1]);
        let dur_plain = TK0 * math::exp(eta[3]);
        match self {
            Self::FirstOrder => {
                let ka = KA * math::exp(eta[1]) / crowd("unabsorbed");
                let lag = L0 * math::exp(eta[2]) * crowd("central");
                let delivered = recorded * f_from("absorption");
                vec![StagePlan {
                    name: 0,
                    lag,
                    amount: delivered,
                    k: ka,
                    z: 0.0,
                    z_duration: 0.0,
                    k_switch: None,
                }]
            }
            Self::ZeroOrderDuration => {
                let amount = A0 / crowd("peripheral_1");
                let duration = TK0 * math::exp(eta[3]) * crowd("unabsorbed");
                let delivered = amount * f_from("absorption");
                vec![StagePlan {
                    name: 0,
                    lag: 0.3,
                    amount: delivered,
                    k: 0.0,
                    z: delivered / duration,
                    z_duration: duration,
                    k_switch: None,
                }]
            }
            Self::Parallel => {
                let delivered = recorded * f_from("unabsorbed");
                let fz = 0.7 / crowd("absorption_1");
                let fo = 1.0 - fz;
                let lag = L0 * math::exp(eta[2]) * crowd("central");
                let zero_amount = delivered * fz;
                vec![
                    StagePlan {
                        name: 0,
                        lag: 0.2,
                        amount: zero_amount,
                        k: 0.0,
                        z: zero_amount / dur_plain,
                        z_duration: dur_plain,
                        k_switch: None,
                    },
                    StagePlan {
                        name: 1,
                        lag,
                        amount: delivered * fo,
                        k: ka_plain,
                        z: 0.0,
                        z_duration: 0.0,
                        k_switch: None,
                    },
                ]
            }
            Self::K0ka | Self::K0kaStar => {
                let delivered = recorded * f_from("unabsorbed");
                let f0 = 0.3 + 0.4 / crowd("absorption_zero");
                let duration = TK0 * math::exp(eta[3]) * crowd("absorption_first");
                let (ka, lag) = if self == Self::K0ka {
                    (ka_plain, TLAG * math::exp(eta[2]))
                } else {
                    (f0 / ((1.0 - f0) * duration), RECORDED_LAGS[dose])
                };
                let zero_amount = delivered * f0;
                vec![
                    StagePlan {
                        name: 0,
                        lag,
                        amount: zero_amount,
                        k: 0.0,
                        z: zero_amount / duration,
                        z_duration: duration,
                        k_switch: None,
                    },
                    StagePlan {
                        name: 1,
                        lag,
                        amount: delivered * (1.0 - f0),
                        k: 0.0,
                        z: 0.0,
                        z_duration: 0.0,
                        k_switch: Some((duration, ka)),
                    },
                ]
            }
        }
    }
}

/// The event-recorded lags of the `k0ka_star` scenario (its lag source is `event`).
const RECORDED_LAGS: [f64; 4] = [0.5, 0.35, 0.6, 0.45];

/// A stage compartment as the integrator holds it.
struct LiveStage {
    name: usize,
    state: usize,
    k: f64,
    z: f64,
    started: bool,
}

enum Action {
    /// Resolve dose `usize` from the current state.
    Nominal(usize),
    Start {
        stage: usize,
        amount: f64,
        k: f64,
        z: f64,
    },
    EndZero {
        stage: usize,
    },
    SetK {
        stage: usize,
        k: f64,
    },
    Observe(usize),
}

impl Action {
    /// Applied actions run before a nominal read at the same instant (a dose that has started is
    /// visible), and observations last.
    fn order(&self) -> u8 {
        match self {
            Self::Start { .. } | Self::EndZero { .. } | Self::SetK { .. } => 0,
            Self::Nominal(_) => 1,
            Self::Observe(_) => 2,
        }
    }
}

struct Chain {
    /// Disposition matrix over `[central, peripherals...]`.
    a: Vec<Vec<f64>>,
    x: Vec<f64>,
    stages: Vec<LiveStage>,
    disposition: usize,
}

impl Chain {
    fn new(peripherals: usize, cl: f64) -> Self {
        let n = 1 + peripherals;
        let mut a = vec![vec![0.0; n]; n];
        let pairs = [(Q1, V2), (Q2, V3)];
        let mut central_out = cl / V;
        for (index, (q, vp)) in pairs.iter().take(peripherals).enumerate() {
            central_out += q / V;
            a[0][index + 1] = q / vp;
            a[index + 1][0] = q / V;
            a[index + 1][index + 1] = -q / vp;
        }
        a[0][0] = -central_out;
        Self {
            a,
            x: vec![0.0; n],
            stages: Vec::new(),
            disposition: n,
        }
    }

    fn rhs(&self, x: &[f64]) -> Vec<f64> {
        let n = self.disposition;
        let mut dx = vec![0.0; x.len()];
        for (i, row) in self.a.iter().enumerate().take(n) {
            dx[i] = (0..n).map(|j| row[j] * x[j]).sum();
        }
        for stage in &self.stages {
            if !stage.started {
                continue;
            }
            let outflow = stage.k * x[stage.state] + stage.z;
            dx[stage.state] -= outflow;
            dx[0] += outflow;
        }
        dx
    }

    fn advance(&mut self, from: f64, to: f64) {
        let n = ((to - from) / 1e-3).ceil().max(1.0) as usize;
        let h = (to - from) / n as f64;
        for _ in 0..n {
            let k1 = self.rhs(&self.x);
            let x2: Vec<f64> = self
                .x
                .iter()
                .zip(&k1)
                .map(|(a, k)| a + 0.5 * h * k)
                .collect();
            let k2 = self.rhs(&x2);
            let x3: Vec<f64> = self
                .x
                .iter()
                .zip(&k2)
                .map(|(a, k)| a + 0.5 * h * k)
                .collect();
            let k3 = self.rhs(&x3);
            let x4: Vec<f64> = self.x.iter().zip(&k3).map(|(a, k)| a + h * k).collect();
            let k4 = self.rhs(&x4);
            for i in 0..self.x.len() {
                self.x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
    }

    fn reads(&self, scenario: Scenario) -> Reads {
        let mut stages = vec![0.0; scenario.stage_names().len()];
        for stage in self.stages.iter().filter(|s| s.started) {
            stages[stage.name] += self.x[stage.state];
        }
        Reads {
            central: self.x[0],
            peripherals: self.x[1..self.disposition].to_vec(),
            stages,
        }
    }
}

/// The oracle's observations: central concentration and every readable amount at each
/// observation time, after a full reset at `reset_at` when given.
fn oracle(scenario: Scenario, eta: &[f64], reset_at: Option<f64>) -> Vec<(f64, Reads)> {
    oracle_on(&OBS_TIMES, scenario, eta, reset_at)
}

fn oracle_on(
    observation_times: &[f64],
    scenario: Scenario,
    eta: &[f64],
    reset_at: Option<f64>,
) -> Vec<(f64, Reads)> {
    let mut chain = Chain::new(scenario.peripherals(), CL * math::exp(eta[0]));
    let mut queue: Vec<(f64, u64, Action)> = Vec::new();
    let mut sequence = 0;
    let mut push = |queue: &mut Vec<(f64, u64, Action)>, time: f64, action: Action| {
        queue.push((time, sequence, action));
        sequence += 1;
    };
    for (index, time) in DOSE_TIMES.iter().enumerate() {
        push(&mut queue, *time, Action::Nominal(index));
    }
    for (index, time) in observation_times.iter().enumerate() {
        push(&mut queue, *time, Action::Observe(index));
    }
    let mut out: Vec<Option<(f64, Reads)>> = vec![None; observation_times.len()];
    let mut now = 0.0;
    let mut reset_pending = reset_at;
    loop {
        queue.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.2.order().cmp(&b.2.order()))
                .then(a.1.cmp(&b.1))
        });
        if queue.is_empty() {
            break;
        }
        if let Some(reset) = reset_pending {
            if queue[0].0 >= reset {
                reset_pending = None;
                if reset > now {
                    chain.advance(now, reset);
                    now = reset;
                }
                // A full reset discards every earlier dose, including one still in its lag,
                // and restarts the disposition from zero.
                chain.x = vec![0.0; chain.disposition];
                chain.stages.clear();
                queue.retain(|(_, _, a)| matches!(a, Action::Nominal(_) | Action::Observe(_)));
                continue;
            }
        }
        let (time, _, action) = queue.remove(0);
        if time > now {
            chain.advance(now, time);
            now = time;
        }
        match action {
            Action::Nominal(dose) => {
                let reads = chain.reads(scenario);
                for plan in scenario.resolve(dose, &reads, eta) {
                    let stage = chain.stages.len();
                    let state = chain.x.len();
                    chain.x.push(0.0);
                    chain.stages.push(LiveStage {
                        name: plan.name,
                        state,
                        k: 0.0,
                        z: 0.0,
                        started: false,
                    });
                    let start = time + plan.lag;
                    push(
                        &mut queue,
                        start,
                        Action::Start {
                            stage,
                            amount: plan.amount,
                            k: plan.k,
                            z: plan.z,
                        },
                    );
                    if plan.z_duration > 0.0 {
                        push(
                            &mut queue,
                            start + plan.z_duration,
                            Action::EndZero { stage },
                        );
                    }
                    if let Some((offset, k)) = plan.k_switch {
                        push(&mut queue, start + offset, Action::SetK { stage, k });
                    }
                }
            }
            Action::Start {
                stage,
                amount,
                k,
                z,
            } => {
                let live = &mut chain.stages[stage];
                live.started = true;
                live.k = k;
                live.z = z;
                let state = live.state;
                chain.x[state] = amount;
            }
            Action::EndZero { stage } => {
                let live = &mut chain.stages[stage];
                live.z = 0.0;
                let state = live.state;
                chain.x[state] = 0.0;
            }
            Action::SetK { stage, k } => chain.stages[stage].k = k,
            Action::Observe(index) => out[index] = Some((time, chain.reads(scenario))),
        }
    }
    out.into_iter().map(|o| o.expect("observed")).collect()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "{what}: got {actual}, want {expected}"
    );
}

fn subject_for(scenario: Scenario) -> SubjectEvents {
    subject_for_on(&OBS_TIMES, scenario)
}

fn subject_for_on(observation_times: &[f64], scenario: Scenario) -> SubjectEvents {
    match scenario {
        Scenario::ZeroOrderDuration => subject_on(observation_times, false, None),
        Scenario::K0kaStar => subject_on(observation_times, true, Some(RECORDED_LAGS)),
        _ => subject_on(observation_times, true, None),
    }
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    simulate_subject(plan, subject, eta, GenericOdeSolverPolicy::default())
        .unwrap()
        .into_iter()
        .map(|prediction| prediction.prediction)
        .collect()
}

const ALL: [Scenario; 5] = [
    Scenario::FirstOrder,
    Scenario::ZeroOrderDuration,
    Scenario::Parallel,
    Scenario::K0ka,
    Scenario::K0kaStar,
];

fn name_of(scenario: Scenario) -> &'static str {
    match scenario {
        Scenario::FirstOrder => "first_order",
        Scenario::ZeroOrderDuration => "zero_order",
        Scenario::Parallel => "parallel",
        Scenario::K0ka => "k0ka",
        Scenario::K0kaStar => "k0ka_star",
    }
}

// --------------------------------------------------------------------------------------------
// Predictions and stage reads against the oracle
// --------------------------------------------------------------------------------------------

#[test]
fn predictions_match_the_ode_chain_when_doses_read_the_pre_dose_amounts() {
    for scenario in ALL {
        let plan = plan(&scenario.document());
        let subject = subject_for(scenario);
        let actual = values(&plan, &subject, &ETA);
        let expected = oracle(scenario, &ETA, None);
        assert_eq!(actual.len(), expected.len());
        for (index, (a, (time, reads))) in actual.iter().zip(&expected).enumerate() {
            assert_close(
                *a,
                reads.central / V,
                2e-6,
                &format!(
                    "{} prediction at t = {time} (record {index})",
                    name_of(scenario)
                ),
            );
        }
    }
}

#[test]
fn every_readable_amount_agrees_with_the_chain_state_at_each_observation() {
    for scenario in ALL {
        let plan = plan(&scenario.document());
        let subject = subject_for(scenario);
        let (_, rows) = simulate_subject_with_event_scoped_values(
            &plan,
            &subject,
            &ETA,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let expected = oracle(scenario, &ETA, None);
        let observation_rows: Vec<_> = rows
            .iter()
            .filter(|row| OBS_TIMES.iter().any(|t| (t - row.time).abs() < 1e-12))
            .collect();
        assert_eq!(
            observation_rows.len(),
            OBS_TIMES.len(),
            "{}",
            name_of(scenario)
        );
        let stage_names = scenario.stage_names();
        let mut names: Vec<String> = vec!["central".into(), "unabsorbed".into()];
        names.extend(stage_names.iter().map(|n| n.to_string()));
        names.extend((1..=scenario.peripherals()).map(|k| format!("peripheral_{k}")));
        for (row, (time, reads)) in observation_rows.iter().zip(&expected) {
            for name in &names {
                let got = row.values[&probe_id(name)];
                let want = reads.get(name, stage_names);
                assert_close(
                    got,
                    want,
                    2e-5,
                    &format!("{}: {name} at t = {time}", name_of(scenario)),
                );
            }
        }
        // The stages are non-trivially populated (a read of zero everywhere would prove nothing).
        let peak = expected
            .iter()
            .map(|(_, reads)| reads.unabsorbed())
            .fold(0.0, f64::max);
        assert!(peak > 10.0, "{}: unabsorbed peak {peak}", name_of(scenario));
    }
}

#[test]
fn a_full_reset_discards_the_history_and_the_next_dose_reads_the_baseline() {
    for scenario in [Scenario::FirstOrder, Scenario::K0ka] {
        let plan = plan(&scenario.document());
        // A reset at t = 6.5 (after the doses at 0 and 4, before those at 8 and 8.5).
        let mut records = Vec::new();
        for record_ in subject_for(scenario).events {
            if record_.time > 6.5 && records.iter().all(|r: &EventRecord| r.time <= 6.5) {
                records.push(EventRecord {
                    endpoint: None,
                    time: 6.5,
                    source_row: 1000,
                    event: EventKind::Reset {
                        compartments: Vec::new(),
                        assignment: None,
                        steady_state: None,
                    },
                    ..record_.clone()
                });
            }
            records.push(record_);
        }
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let actual = values(&plan, &subject, &ETA);
        let expected = oracle(scenario, &ETA, Some(6.5));
        for (index, (a, (time, reads))) in actual.iter().zip(&expected).enumerate() {
            assert_close(
                *a,
                reads.central / V,
                2e-6,
                &format!(
                    "{} after reset, t = {time} (record {index})",
                    name_of(scenario)
                ),
            );
        }
        let without = oracle(scenario, &ETA, None);
        let gap = expected
            .iter()
            .zip(&without)
            .map(|((_, a), (_, b))| (a.central - b.central).abs())
            .fold(0.0, f64::max);
        assert!(gap > 1.0, "{}: the reset must matter", name_of(scenario));
    }
}

// --------------------------------------------------------------------------------------------
// Derivatives
// --------------------------------------------------------------------------------------------

fn central_difference(
    f: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &[f64],
    index: usize,
    step: f64,
) -> Vec<f64> {
    let (mut up, mut down) = (x.to_vec(), x.to_vec());
    up[index] += step;
    down[index] -= step;
    f(&up)
        .into_iter()
        .zip(f(&down))
        .map(|(u, d)| (u - d) / (2.0 * step))
        .collect()
}

#[test]
fn sensitivities_flow_through_the_state_dependent_quantities() {
    let solver = GenericOdeSolverPolicy::default();
    for scenario in ALL {
        let plan = plan(&scenario.document());
        let subject = subject_for(scenario);
        let first = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
        let second =
            simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, solver)
                .unwrap();
        let value_path = |x: &[f64]| values(&plan, &subject, x);
        for index in 0..ETA.len() {
            let fd = central_difference(&value_path, &ETA, index, 1e-6);
            for (record, expected) in fd.iter().enumerate() {
                let got = first[record].eta_derivatives[index];
                assert!(
                    (got - expected).abs() < 2e-6 * (1.0 + expected.abs()),
                    "{}: d prediction[{record}]/d eta[{index}]: got {got}, fd {expected}",
                    name_of(scenario)
                );
                assert!(
                    (second[record].eta_gradient[index] - got).abs() < 1e-9 * (1.0 + got.abs()),
                    "{}: second-order gradient disagrees with first order",
                    name_of(scenario)
                );
            }
        }
        // The Hessian is the finite difference of the gradient.
        let gradient_path = |x: &[f64]| -> Vec<f64> {
            simulate_subject_with_second_order_sensitivities(&plan, &subject, x, solver)
                .unwrap()
                .into_iter()
                .flat_map(|row| row.eta_gradient)
                .collect()
        };
        for j in 0..ETA.len() {
            let fd = central_difference(&gradient_path, &ETA, j, 1e-5);
            for (record, row) in second.iter().enumerate() {
                for i in 0..ETA.len() {
                    let expected = fd[record * ETA.len() + i];
                    let got = row.eta_hessian[i][j];
                    assert!(
                        (got - expected).abs() < 2e-4 * (1.0 + expected.abs()),
                        "{}: hessian[{record}][{i}][{j}]: got {got}, fd {expected}",
                        name_of(scenario)
                    );
                }
            }
        }
    }
}

// --------------------------------------------------------------------------------------------
// Compile-time rules
// --------------------------------------------------------------------------------------------

#[test]
fn a_stage_name_is_readable_but_not_resettable_or_declarable_as_an_initial_amount() {
    let plan = plan(&Scenario::K0ka.document());
    let readable = plan.kernel.state_read_names();
    let addressable = plan.kernel.compartment_names();
    for name in ["absorption_zero", "absorption_first", "unabsorbed"] {
        assert!(readable.iter().any(|n| n == name), "{name} is readable");
        assert!(
            !addressable.iter().any(|n| n == name),
            "{name} is not a compartment"
        );
    }
    assert_eq!(addressable, ["central"]);
    // The declared (grammar-side) authority agrees with the compiled one.
    let declared = plan.model.components[0].declared_state_read_names();
    assert_eq!(declared, readable);
    // A reset that names a stage is an unknown-compartment error.
    let mut records = vec![
        record(
            0,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        record(
            1,
            1.0,
            EventKind::Reset {
                compartments: vec!["absorption_zero".into()],
                assignment: None,
                steady_state: None,
            },
        ),
        record(2, 2.0, EventKind::Observation { value: 1.0 }),
    ];
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    let error = simulate_subject(&plan, &subject, &ETA, GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("absorption_zero"), "{error}");
    records.clear();
}

#[test]
fn an_unknown_stage_name_lists_the_readable_amounts() {
    let mut document = Scenario::FirstOrder.document();
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "F_i" {
            parameter["expression"] = divide(scaled_exp("F0", "ETA_F"), crowding("absorption_9"));
        }
    }
    let error = compile(&document).unwrap_err();
    assert!(error.contains("absorption_9"), "{error}");
    assert!(error.contains("unabsorbed"), "{error}");
}

#[test]
fn an_event_scoped_value_is_rejected_where_the_kernel_reads_it_continuously() {
    // The transit-free mammillary disposition parameters are read continuously.
    let mut document = Scenario::FirstOrder.document();
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "V_i" {
            parameter["expression"] = add(vec![fixed("V"), state("central")]);
        }
    }
    let error = compile(&document).unwrap_err();
    assert!(error.contains("event-scoped"), "{error}");
}

#[test]
fn model_sourced_values_still_cannot_combine_with_the_absorption_models_own_slots() {
    let mut document = Scenario::K0ka.document();
    document["scientific_model"]["dose_values"] =
        json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    let error = compile(&document).unwrap_err();
    assert!(error.contains("own absorption model"), "{error}");
}

#[test]
fn pathway_fractions_that_do_not_sum_to_one_for_a_dose_are_an_error_not_a_renormalization() {
    let mut document = Scenario::Parallel.document();
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "FO_i" {
            // Not the complement of FZ_i.
            parameter["expression"] = subtract(constant(0.9), individual("FZ_i"));
        }
    }
    let plan = plan(&document);
    let error = simulate_subject(
        &plan,
        &subject_for(Scenario::Parallel),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fractions sum to"), "{error}");
}

#[test]
fn a_dose_map_lookup_is_deterministic_across_scenarios() {
    // Cheap regression on the probe naming used above.
    let mut seen = BTreeMap::new();
    for scenario in ALL {
        for name in scenario.stage_names() {
            *seen.entry(*name).or_insert(0) += 1;
        }
    }
    assert!(seen.contains_key("absorption") && seen.contains_key("absorption_first"));
}

// --------------------------------------------------------------------------------------------
// transit_absorption_linear
// --------------------------------------------------------------------------------------------

const KTR: f64 = 1.2;
const NN: f64 = 2.5;

#[derive(Clone, Copy, PartialEq)]
enum Transit {
    /// Integer `N = 3`: explicit stages `transit_1..3`. The dose amount and lag come from the
    /// top-level `dose_values`; F reads the middle stage.
    Chain3,
    /// A non-integer literal `N = 2.5`: only the aggregate is readable.
    Literal25,
    /// A Savic (estimated) shape: only the aggregate, differentiable in `N`.
    Savic,
}

impl Transit {
    fn shape(self) -> Value {
        match self {
            Self::Chain3 => json!(3.0),
            Self::Literal25 => json!(2.5),
            Self::Savic => json!("NN_i"),
        }
    }

    fn stage_names(self) -> &'static [&'static str] {
        match self {
            Self::Chain3 => &["transit_1", "transit_2", "transit_3"],
            _ => &[],
        }
    }

    fn document(self) -> Value {
        let mut probes = vec!["central", "unabsorbed", "peripheral_1"];
        probes.extend(self.stage_names());
        let f_reads = if self == Self::Chain3 {
            "transit_2"
        } else {
            "unabsorbed"
        };
        let mut individuals = vec![
            individual_parameter("CL_i", "L/h", scaled_exp("CL", "ETA_CL")),
            individual_parameter("V_i", "L", fixed("V")),
            individual_parameter("Q1_i", "L/h", fixed("Q1")),
            individual_parameter("V2_i", "L", fixed("V2")),
            individual_parameter("KTR_i", "1/h", scaled_exp("KTR", "ETA_KA")),
            individual_parameter("NN_i", "1", scaled_exp("NN", "ETA_TK0")),
            individual_parameter(
                "F_i",
                "1",
                divide(scaled_exp("F0", "ETA_F"), crowding(f_reads)),
            ),
        ];
        let mut dose_values = json!({});
        match self {
            Self::Chain3 => {
                individuals.push(individual_parameter(
                    "AMT_i",
                    "mg",
                    divide(fixed("A0"), crowding("peripheral_1")),
                ));
                individuals.push(individual_parameter(
                    "LAG_i",
                    "h",
                    multiply(vec![scaled_exp("L0", "ETA_LAG"), crowding("unabsorbed")]),
                ));
                dose_values = json!({"amount": source_individual("AMT_i"),
                                     "lag": source_individual("LAG_i")});
            }
            Self::Literal25 => {}
            Self::Savic => {
                individuals.push(individual_parameter(
                    "LAG_i",
                    "h",
                    multiply(vec![scaled_exp("L0", "ETA_LAG"), crowding("unabsorbed")]),
                ));
                dose_values = json!({"lag": source_individual("LAG_i")});
            }
        }
        for name in &probes {
            individuals.push(individual_parameter(&probe_id(name), "mg", state(name)));
        }
        let parameters = vec![
            parameter("CL", CL, "L/h"),
            parameter("V", V, "L"),
            parameter("Q1", Q1, "L/h"),
            parameter("V2", V2, "L"),
            parameter("KTR", KTR, "1/h"),
            parameter("NN", NN, "1"),
            parameter("F0", F0, "1"),
            parameter("D50", D50, "mg"),
            parameter("L0", L0, "h"),
            parameter("A0", A0, "mg"),
            json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg/L"},
                   "domain": "nonnegative", "role": "residual"}),
        ];
        let mut scientific = json!({
            "id": "transit-state-dependent",
            "parameters": parameters,
            "random_effects": [{
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_KA", "ETA_LAG", "ETA_TK0", "ETA_F"],
                "covariance": [[0.09, 0.0, 0.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.04, 0.0, 0.0], [0.0, 0.0, 0.0, 0.03, 0.0],
                               [0.0, 0.0, 0.0, 0.0, 0.02]]}],
            "individual_parameters": individuals,
            "components": [{
                "kind": "transit_absorption_linear", "id": "PK",
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "Q1_i", "volume": "V2_i"}],
                "absorption": {"model": "transit", "rate": "KTR_i", "n": self.shape(),
                               "bioavailability": "F_i"}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        });
        if dose_values != json!({}) {
            scientific["dose_values"] = dose_values;
        }
        json!({"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific,
               "data_bindings": [], "capability_requirements": [], "extensions": {}})
    }

    fn subject(self) -> SubjectEvents {
        self.subject_on(&OBS_TIMES)
    }

    fn subject_on(self, observation_times: &[f64]) -> SubjectEvents {
        match self {
            Self::Chain3 => subject_on(observation_times, false, None),
            Self::Literal25 => subject_on(observation_times, true, Some(RECORDED_LAGS)),
            Self::Savic => subject_on(observation_times, true, None),
        }
    }
}

/// What the transit oracle reads: the disposition amounts, the explicit stages (integer `N`), and
/// the unabsorbed total.
struct TransitReads {
    central: f64,
    peripheral: f64,
    stages: Vec<f64>,
    unabsorbed: f64,
}

/// One resolved dose of the oracle: it starts absorbing at `start` and delivers `delivered`.
#[derive(Clone, Copy)]
struct OracleDose {
    start: f64,
    delivered: f64,
}

/// The oracle's resolution of a dose from its own reads (plain `f64`).
fn transit_resolve(kind: Transit, dose: usize, reads: &TransitReads, eta: &[f64]) -> (f64, f64) {
    let crowd = |amount: f64| 1.0 + amount / D50;
    let f_read = if kind == Transit::Chain3 {
        reads.stages[1]
    } else {
        reads.unabsorbed
    };
    let f = F0 * math::exp(eta[4]) / crowd(f_read);
    match kind {
        Transit::Chain3 => {
            let amount = A0 / crowd(reads.peripheral);
            let lag = L0 * math::exp(eta[2]) * crowd(reads.unabsorbed);
            (lag, amount * f)
        }
        Transit::Literal25 => (RECORDED_LAGS[dose], RECORDED_AMOUNTS[dose] * f),
        Transit::Savic => (
            L0 * math::exp(eta[2]) * crowd(reads.unabsorbed),
            RECORDED_AMOUNTS[dose] * f,
        ),
    }
}

/// `1 − ∫₀^e ktr^N τ^{N−1} e^{−ktr τ} / Γ(N) dτ`, by adaptive Simpson quadrature.
fn survival(n: f64, ktr: f64, elapsed: f64) -> f64 {
    if elapsed <= 0.0 {
        return 1.0;
    }
    let log_prefactor = n * math::ln(ktr) - mantra_reference::independent_lgamma(n);
    let integrand = |tau: f64| {
        if tau <= 0.0 {
            0.0
        } else {
            math::exp(log_prefactor + (n - 1.0) * math::ln(tau) - ktr * tau)
        }
    };
    1.0 - mantra_reference::adaptive_simpson(&integrand, 0.0, elapsed, 1e-14, 50)
}

fn transit_oracle(kind: Transit, eta: &[f64], reset_at: Option<f64>) -> Vec<(f64, TransitReads)> {
    transit_oracle_on(&OBS_TIMES, kind, eta, reset_at)
}

fn transit_oracle_on(
    observation_times: &[f64],
    kind: Transit,
    eta: &[f64],
    reset_at: Option<f64>,
) -> Vec<(f64, TransitReads)> {
    let cl = CL * math::exp(eta[0]);
    let ktr = KTR * math::exp(eta[1]);
    let n = match kind {
        Transit::Chain3 => 3.0,
        Transit::Literal25 => 2.5,
        Transit::Savic => NN * math::exp(eta[3]),
    };
    let mut doses: Vec<OracleDose> = Vec::new();
    let mut observations = Vec::new();
    let mut events: Vec<(f64, Option<usize>, Option<usize>)> = DOSE_TIMES
        .iter()
        .enumerate()
        .map(|(i, t)| (*t, Some(i), None))
        .collect();
    events.extend(
        observation_times
            .iter()
            .enumerate()
            .map(|(i, t)| (*t, None, Some(i))),
    );
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut reset_pending = reset_at;

    // The reads at time `t`: explicit chain for integer `N`, quadrature otherwise.
    let reads_at = |t: f64, doses: &[OracleDose]| -> TransitReads {
        if kind == Transit::Chain3 {
            // A fixed-step RK4 chain over the resolved doses, restarted from zero each call.
            let (central, peripheral, stages) = chain_state(cl, ktr, doses, t);
            let unabsorbed = stages.iter().sum();
            TransitReads {
                central,
                peripheral,
                stages,
                unabsorbed,
            }
        } else {
            let peripherals = [(Q1, V2)];
            let central: f64 = doses
                .iter()
                .filter(|d| t > d.start)
                .map(|d| {
                    V * mantra_reference::transit_absorption_quadrature(
                        d.delivered,
                        None,
                        ktr,
                        n,
                        cl,
                        V,
                        &peripherals,
                        t - d.start,
                    )
                })
                .sum();
            let unabsorbed = doses
                .iter()
                .filter(|d| t >= d.start)
                .map(|d| d.delivered * survival(n, ktr, t - d.start))
                .sum();
            TransitReads {
                central,
                peripheral: f64::NAN,
                stages: Vec::new(),
                unabsorbed,
            }
        }
    };
    for (time, dose, observation) in events {
        if let Some(reset) = reset_pending {
            if reset <= time {
                reset_pending = None;
                doses.clear();
            }
        }
        if let Some(index) = dose {
            let reads = reads_at(time, &doses);
            let (lag, delivered) = transit_resolve(kind, index, &reads, eta);
            doses.push(OracleDose {
                start: time + lag,
                delivered,
            });
        }
        if let Some(index) = observation {
            observations.push((index, time, reads_at(time, &doses)));
        }
    }
    observations.sort_by_key(|(index, _, _)| *index);
    observations
        .into_iter()
        .map(|(_, time, reads)| (time, reads))
        .collect()
}

/// `(central, peripheral, [transit_1..3])` at `t` for doses entering `transit_1`: fixed-step RK4 of
/// the explicit chain.
fn chain_state(cl: f64, ktr: f64, doses: &[OracleDose], t: f64) -> (f64, f64, Vec<f64>) {
    // [central, peripheral, T1, T2, T3]
    let rhs = |x: &[f64]| -> Vec<f64> {
        let k10 = cl / V;
        vec![
            -(k10 + Q1 / V) * x[0] + (Q1 / V2) * x[1] + ktr * x[4],
            (Q1 / V) * x[0] - (Q1 / V2) * x[1],
            -ktr * x[2],
            ktr * (x[2] - x[3]),
            ktr * (x[3] - x[4]),
        ]
    };
    let mut x = vec![0.0; 5];
    let mut starts: Vec<&OracleDose> = doses.iter().filter(|d| d.start <= t).collect();
    starts.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut now = 0.0;
    let advance = |x: &mut Vec<f64>, from: f64, to: f64| {
        let n = ((to - from) / 1e-3).ceil().max(1.0) as usize;
        let h = (to - from) / n as f64;
        for _ in 0..n {
            let k1 = rhs(x);
            let x2: Vec<f64> = x.iter().zip(&k1).map(|(a, k)| a + 0.5 * h * k).collect();
            let k2 = rhs(&x2);
            let x3: Vec<f64> = x.iter().zip(&k2).map(|(a, k)| a + 0.5 * h * k).collect();
            let k3 = rhs(&x3);
            let x4: Vec<f64> = x.iter().zip(&k3).map(|(a, k)| a + h * k).collect();
            let k4 = rhs(&x4);
            for i in 0..x.len() {
                x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
    };
    for dose in starts {
        if dose.start > now {
            advance(&mut x, now, dose.start);
            now = dose.start;
        }
        x[2] += dose.delivered;
    }
    if t > now {
        advance(&mut x, now, t);
    }
    (x[0], x[1], x[2..5].to_vec())
}

fn transit_plan(kind: Transit) -> ExecutableModelPlan {
    plan(&kind.document())
}

const TRANSITS: [Transit; 3] = [Transit::Chain3, Transit::Literal25, Transit::Savic];

fn transit_name(kind: Transit) -> &'static str {
    match kind {
        Transit::Chain3 => "transit N=3",
        Transit::Literal25 => "transit N=2.5",
        Transit::Savic => "transit Savic N",
    }
}

#[test]
fn transit_predictions_match_the_independent_oracle_when_doses_read_the_pre_dose_amounts() {
    for kind in TRANSITS {
        let plan = transit_plan(kind);
        let subject = kind.subject();
        let actual = values(&plan, &subject, &ETA);
        let expected = transit_oracle(kind, &ETA, None);
        assert_eq!(actual.len(), expected.len());
        for (index, (a, (time, reads))) in actual.iter().zip(&expected).enumerate() {
            assert_close(
                *a,
                reads.central / V,
                5e-6,
                &format!(
                    "{} prediction at t = {time} (record {index})",
                    transit_name(kind)
                ),
            );
        }
    }
}

#[test]
fn transit_stage_and_aggregate_reads_agree_with_the_oracle() {
    for kind in TRANSITS {
        let plan = transit_plan(kind);
        let subject = kind.subject();
        let (_, rows) = simulate_subject_with_event_scoped_values(
            &plan,
            &subject,
            &ETA,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let expected = transit_oracle(kind, &ETA, None);
        let observation_rows: Vec<_> = rows
            .iter()
            .filter(|row| OBS_TIMES.iter().any(|t| (t - row.time).abs() < 1e-12))
            .collect();
        assert_eq!(
            observation_rows.len(),
            OBS_TIMES.len(),
            "{}",
            transit_name(kind)
        );
        for (row, (time, reads)) in observation_rows.iter().zip(&expected) {
            let check = |name: &str, want: f64| {
                assert_close(
                    row.values[&probe_id(name)],
                    want,
                    2e-5,
                    &format!("{}: {name} at t = {time}", transit_name(kind)),
                );
            };
            check("central", reads.central);
            check("unabsorbed", reads.unabsorbed);
            if kind == Transit::Chain3 {
                check("peripheral_1", reads.peripheral);
                for (stage, name) in reads.stages.iter().zip(kind.stage_names()) {
                    check(name, *stage);
                }
            }
        }
        let peak = expected
            .iter()
            .map(|(_, reads)| reads.unabsorbed)
            .fold(0.0, f64::max);
        assert!(
            peak > 10.0,
            "{}: unabsorbed peak {peak}",
            transit_name(kind)
        );
    }
}

#[test]
fn transit_sensitivities_flow_through_the_state_dependent_quantities_including_the_shape() {
    let solver = GenericOdeSolverPolicy::default();
    for kind in TRANSITS {
        let plan = transit_plan(kind);
        let subject = kind.subject();
        let first = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
        let second =
            simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, solver)
                .unwrap();
        let value_path = |x: &[f64]| values(&plan, &subject, x);
        for index in 0..ETA.len() {
            let fd = central_difference(&value_path, &ETA, index, 1e-6);
            for (record, expected) in fd.iter().enumerate() {
                let got = first[record].eta_derivatives[index];
                assert!(
                    (got - expected).abs() < 5e-6 * (1.0 + expected.abs()),
                    "{}: d prediction[{record}]/d eta[{index}]: got {got}, fd {expected}",
                    transit_name(kind)
                );
                assert!(
                    (second[record].eta_gradient[index] - got).abs() < 1e-9 * (1.0 + got.abs()),
                    "{}: second-order gradient disagrees with first order",
                    transit_name(kind)
                );
            }
        }
        let gradient_path = |x: &[f64]| -> Vec<f64> {
            simulate_subject_with_second_order_sensitivities(&plan, &subject, x, solver)
                .unwrap()
                .into_iter()
                .flat_map(|row| row.eta_gradient)
                .collect()
        };
        for j in 0..ETA.len() {
            let fd = central_difference(&gradient_path, &ETA, j, 1e-5);
            for (record, row) in second.iter().enumerate() {
                for i in 0..ETA.len() {
                    let expected = fd[record * ETA.len() + i];
                    let got = row.eta_hessian[i][j];
                    assert!(
                        (got - expected).abs() < 5e-4 * (1.0 + expected.abs()),
                        "{}: hessian[{record}][{i}][{j}]: got {got}, fd {expected}",
                        transit_name(kind)
                    );
                }
            }
        }
    }
}

#[test]
fn transit_full_reset_discards_the_history_and_a_partial_reset_stays_rejected() {
    let kind = Transit::Chain3;
    let plan = transit_plan(kind);
    let base = kind.subject();
    let mut records = Vec::new();
    for record_ in base.events {
        if record_.time > 6.5 && records.iter().all(|r: &EventRecord| r.time <= 6.5) {
            records.push(EventRecord {
                endpoint: None,
                time: 6.5,
                source_row: 1000,
                event: EventKind::Reset {
                    compartments: Vec::new(),
                    assignment: None,
                    steady_state: None,
                },
                ..record_.clone()
            });
        }
        records.push(record_);
    }
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    let actual = values(&plan, &subject, &ETA);
    let expected = transit_oracle(kind, &ETA, Some(6.5));
    for (index, (a, (time, reads))) in actual.iter().zip(&expected).enumerate() {
        assert_close(
            *a,
            reads.central / V,
            5e-6,
            &format!("transit after reset, t = {time} (record {index})"),
        );
    }
    let without = transit_oracle(kind, &ETA, None);
    let gap = expected
        .iter()
        .zip(&without)
        .map(|((_, a), (_, b))| (a.central - b.central).abs())
        .fold(0.0, f64::max);
    assert!(gap > 1.0, "the reset must matter");

    // A reset naming a compartment is rejected, as before.
    let mut partial = records.clone();
    for record_ in &mut partial {
        if let EventKind::Reset { compartments, .. } = &mut record_.event {
            *compartments = vec!["central".into()];
        }
    }
    let subject = compile_events(&partial).unwrap().subjects.remove(0);
    let error = simulate_subject(&plan, &subject, &ETA, GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("every compartment"), "{error}");
}

#[test]
fn transit_stage_reads_follow_the_shape_and_the_readable_names_are_pinned() {
    // Integer literal N: explicit stages; any other shape: the aggregate only.
    let chain = transit_plan(Transit::Chain3);
    let names = chain.kernel.state_read_names();
    assert_eq!(
        names,
        [
            "central",
            "peripheral_1",
            "transit_1",
            "transit_2",
            "transit_3",
            "unabsorbed"
        ]
    );
    assert_eq!(chain.model.components[0].declared_state_read_names(), names);
    for kind in [Transit::Literal25, Transit::Savic] {
        let plan = transit_plan(kind);
        let names = plan.kernel.state_read_names();
        assert_eq!(names, ["central", "peripheral_1", "unabsorbed"]);
        assert_eq!(plan.model.components[0].declared_state_read_names(), names);
        // A stage name that does not exist for this shape is an error naming the readable ones.
        let mut document = kind.document();
        for parameter in document["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap()
        {
            if parameter["id"] == "F_i" {
                parameter["expression"] = divide(scaled_exp("F0", "ETA_F"), crowding("transit_2"));
            }
        }
        let error = compile(&document).unwrap_err();
        assert!(
            error.contains("transit_2") && error.contains("unabsorbed"),
            "{error}"
        );
    }
}

#[test]
fn transit_dose_values_admit_only_amount_and_lag() {
    let mut document = Transit::Savic.document();
    document["scientific_model"]["dose_values"] =
        json!({"bioavailability": source_individual("F_i")});
    let error = compile(&document).unwrap_err();
    assert!(error.contains("dose_values.bioavailability"), "{error}");
    assert!(error.contains("only amount and lag"), "{error}");
}

#[test]
fn a_recorded_amount_for_a_model_sourced_transit_amount_is_an_error_not_a_merge() {
    let plan = transit_plan(Transit::Chain3);
    // The Chain3 model sources the amount; the events below record one.
    let error = simulate_subject(
        &plan,
        &subject(true, None),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no override precedence"), "{error}");
}

// --------------------------------------------------------------------------------------------
// mammillary_linear's transit submodel with model-sourced amount and lag (issue #197)
// --------------------------------------------------------------------------------------------

/// `kind`'s model with its `transit_absorption_linear` component rewritten as a
/// `mammillary_linear` whose `absorption` dosing is the same transit submodel. `routed` declares
/// it as a route set's extravascular `absorption` route, the model-level `dose_values` moved onto
/// the route.
fn mammillary_transit_document(kind: Transit, routed: bool) -> Value {
    let mut document = kind.document();
    let scientific = &mut document["scientific_model"];
    let component = scientific["components"][0].take();
    let dose_values = scientific.as_object_mut().unwrap().remove("dose_values");
    let mut dosing = json!({"mode": "absorption", "model": component["absorption"].clone()});
    if routed {
        let mut route = json!({"kind": "absorption", "model": component["absorption"].clone()});
        if let Some(values) = &dose_values {
            route["dose_values"] = values.clone();
        }
        dosing = json!({"mode": "routes", "extravascular": route});
    } else if let Some(values) = dose_values {
        scientific["dose_values"] = values;
    }
    scientific["components"][0] = json!({
        "kind": "mammillary_linear", "id": "PK",
        "central_clearance": component["central_clearance"],
        "central_volume": component["central_volume"],
        "peripherals": component["peripherals"],
        "dosing": dosing});
    document
}

#[test]
fn a_mammillary_transit_submodel_takes_model_sourced_amount_and_lag_like_the_transit_kernel() {
    // The independent transit oracle (an explicit chain or a quadrature of the Gamma input)
    // against the mammillary kernel's own transit-submodel history, legacy and route-set forms.
    for kind in TRANSITS {
        let subject = kind.subject();
        let expected = transit_oracle(kind, &ETA, None);
        for routed in [false, true] {
            let plan = plan(&mammillary_transit_document(kind, routed));
            let actual = values(&plan, &subject, &ETA);
            assert_eq!(actual.len(), expected.len());
            for (index, (a, (time, reads))) in actual.iter().zip(&expected).enumerate() {
                assert_close(
                    *a,
                    reads.central / V,
                    5e-6,
                    &format!(
                        "mammillary {} (routed {routed}) prediction at t = {time} (record {index})",
                        transit_name(kind)
                    ),
                );
            }
        }
    }
}

#[test]
fn a_mammillary_transit_submodels_model_sourced_lag_and_amount_carry_their_sensitivities() {
    let solver = GenericOdeSolverPolicy::default();
    for kind in [Transit::Chain3, Transit::Savic] {
        let plan = plan(&mammillary_transit_document(kind, false));
        let subject = kind.subject();
        let first = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
        let second =
            simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, solver)
                .unwrap();
        let value_path = |x: &[f64]| values(&plan, &subject, x);
        for index in 0..ETA.len() {
            let fd = central_difference(&value_path, &ETA, index, 1e-6);
            for (record, expected) in fd.iter().enumerate() {
                let got = first[record].eta_derivatives[index];
                assert!(
                    (got - expected).abs() < 5e-6 * (1.0 + expected.abs()),
                    "mammillary {}: d prediction[{record}]/d eta[{index}]: got {got}, fd {expected}",
                    transit_name(kind)
                );
                assert!(
                    (second[record].eta_gradient[index] - got).abs() < 1e-9 * (1.0 + got.abs()),
                    "mammillary {}: second-order gradient disagrees with first order",
                    transit_name(kind)
                );
            }
        }
    }
}

#[test]
fn a_mammillary_transit_submodel_takes_only_amount_and_lag_from_dose_values() {
    for routed in [false, true] {
        let mut document = mammillary_transit_document(Transit::Savic, routed);
        let block = json!({"lag": source_individual("LAG_i"),
                           "bioavailability": source_individual("F_i")});
        if routed {
            document["scientific_model"]["components"][0]["dosing"]["extravascular"]
                ["dose_values"] = block;
        } else {
            document["scientific_model"]["dose_values"] = block;
        }
        let error = compile(&document).unwrap_err();
        assert!(error.contains("dose_values.bioavailability"), "{error}");
        assert!(error.contains("own absorption model"), "{error}");
        assert!(error.contains("only amount and lag"), "{error}");
    }
}

#[test]
fn a_recorded_value_beside_a_model_sourced_absorption_slot_is_an_error_not_a_merge() {
    // The `dose_values` block's amount on the transit submodel...
    let plan_transit = plan(&mammillary_transit_document(Transit::Chain3, false));
    let error = simulate_subject(
        &plan_transit,
        &subject(true, None),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no override precedence"), "{error}");
    // ...and a slot the submodel declares itself (the zero-order amount), which used to take the
    // model's value and ignore the record's silently.
    let plan_zero = plan(&Scenario::ZeroOrderDuration.document());
    let error = simulate_subject(
        &plan_zero,
        &subject(true, None),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("declares its own amount"), "{error}");
    assert!(error.contains("no override precedence"), "{error}");
}

// --------------------------------------------------------------------------------------------
// Boundaries, joint derivatives, exactness, rejected entry points
// --------------------------------------------------------------------------------------------

/// A one-compartment `first_order` absorption model whose `F` reads `absorption` (no lag, no
/// peripheral), so a closed form is available.
fn simple_first_order_document() -> Value {
    document(
        json!({"model": "first_order", "amount": source_event(), "rate": source_literal(0.9),
               "lag": source_event(), "bioavailability": source_individual("F_i")}),
        vec![individual_parameter(
            "F_i",
            "1",
            divide(fixed("F0"), crowding("absorption")),
        )],
        0,
        &[],
    )
}

fn two_doses_at_the_same_time(orders: [i32; 2]) -> SubjectEvents {
    let dose = |row: usize, order: i32, amount: f64| EventRecord {
        endpoint: None,
        order: Some(order),
        ..record(
            row,
            8.0,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(amount),
                rate: None,
                duration: None,
                lag: Some(0.0),
                bioavailability: None,
                tags: Default::default(),
            },
        )
    };
    compile_events(&[
        // The recorded amounts differ so that the order of the two doses is observable.
        dose(0, orders[0], 100.0),
        dose(1, orders[1], 50.0),
        record(2, 10.0, EventKind::Observation { value: 1.0 }),
        record(3, 14.0, EventKind::Observation { value: 1.0 }),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

#[test]
fn doses_at_the_same_time_see_each_other_in_order_because_a_started_dose_is_visible_at_e_zero() {
    // Neither dose has a lag, so the first is already absorbing (e = 0) when the second is
    // resolved: the second reads `absorption = F1·amount1` and its F is reduced accordingly.
    // Closed form (one compartment, first-order input): C(t) = Σ Δ ka/(ka − k) (e^{-kτ} − e^{-ka τ})/V.
    let plan = plan(&simple_first_order_document());
    let (ka, k) = (0.9_f64, CL * math::exp(ETA[0]) / V);
    let concentration = |t: f64, deliveries: &[(f64, f64)]| -> f64 {
        deliveries
            .iter()
            .map(|(time, delivered)| {
                let tau = t - time;
                delivered * ka / (ka - k) * (math::exp(-k * tau) - math::exp(-ka * tau)) / V
            })
            .sum()
    };
    for (orders, amounts) in [([0, 1], [100.0, 50.0]), ([1, 0], [50.0, 100.0])] {
        let subject = two_doses_at_the_same_time(orders);
        let actual = values(&plan, &subject, &ETA);
        // `amounts` is the order in which the doses are resolved.
        let delivered_first = amounts[0] * F0;
        let delivered_second = amounts[1] * F0 / (1.0 + delivered_first / D50);
        let expected: Vec<f64> = [10.0, 14.0]
            .iter()
            .map(|t| concentration(*t, &[(8.0, delivered_first), (8.0, delivered_second)]))
            .collect();
        for (a, e) in actual.iter().zip(&expected) {
            assert_close(*a, *e, 1e-9, &format!("order {orders:?}"));
        }
        // The plausible wrong implementations disagree: a first dose invisible at e = 0 would give
        // the second an unreduced F.
        let invisible = amounts[1] * F0;
        let wrong = concentration(10.0, &[(8.0, delivered_first), (8.0, invisible)]);
        assert!((actual[0] - wrong).abs() > 1e-3 * actual[0].abs());
    }
    // Swapping the order changes the result (the reduced-F dose is the other one).
    let a = values(&plan, &two_doses_at_the_same_time([0, 1]), &ETA);
    let b = values(&plan, &two_doses_at_the_same_time([1, 0]), &ETA);
    assert!((a[0] - b[0]).abs() > 1e-4 * a[0].abs());
}

#[test]
fn transit_doses_at_the_same_time_also_see_each_other() {
    // The unabsorbed total of a dose that has just started (elapsed exactly 0) is its delivered
    // amount; the second dose's F reads it. Closed form through the independent quadrature oracle.
    let mut document = Transit::Literal25.document();
    document["scientific_model"]["dose_values"] = json!({"lag": source_literal(0.0)});
    let plan = plan(&document);
    let dose = |row: usize, order: i32, amount: f64| EventRecord {
        endpoint: None,
        order: Some(order),
        ..record(
            row,
            8.0,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(amount),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        )
    };
    let subject = compile_events(&[
        dose(0, 0, 100.0),
        dose(1, 1, 50.0),
        record(2, 10.0, EventKind::Observation { value: 1.0 }),
    ])
    .unwrap()
    .subjects
    .remove(0);
    let actual = values(&plan, &subject, &ETA);
    let f = |unabsorbed: f64| F0 * math::exp(ETA[4]) / (1.0 + unabsorbed / D50);
    let first = 100.0 * f(0.0);
    let second = 50.0 * f(first);
    let (ktr, cl) = (KTR * math::exp(ETA[1]), CL * math::exp(ETA[0]));
    let expected: f64 = [first, second]
        .iter()
        .map(|delivered| {
            mantra_reference::transit_absorption_quadrature(
                *delivered,
                None,
                ktr,
                2.5,
                cl,
                V,
                &[(Q1, V2)],
                10.0 - 8.0,
            )
        })
        .sum();
    assert_close(actual[0], expected, 1e-8, "same-time transit doses");
    // A first dose invisible at elapsed 0 would leave the second unreduced.
    let unreduced: f64 = [first, 50.0 * f(0.0)]
        .iter()
        .map(|delivered| {
            mantra_reference::transit_absorption_quadrature(
                *delivered,
                None,
                ktr,
                2.5,
                cl,
                V,
                &[(Q1, V2)],
                2.0,
            )
        })
        .sum();
    assert!((actual[0] - unreduced).abs() > 1e-4 * actual[0].abs());
}

#[test]
fn a_savic_shape_that_is_exactly_an_integer_still_differentiates_through_the_tail() {
    // NN·exp(ETA_TK0) = 3 exactly: the continued fraction's terms vanish at an integer shape, the
    // case whose derivative needs the tail carried past the point the value has converged.
    let mut document = Transit::Savic.document();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "NN" {
            parameter["value"] = json!(3.0);
        }
    }
    let plan = plan(&document);
    let subject = Transit::Savic.subject();
    let eta = [0.10, -0.15, 0.20, 0.0, 0.12];
    let solver = GenericOdeSolverPolicy::default();
    let first = simulate_subject_with_sensitivities(&plan, &subject, &eta, solver).unwrap();
    let value_path = |x: &[f64]| values(&plan, &subject, x);
    let fd = central_difference(&value_path, &eta, 3, 1e-6);
    let mut worst: f64 = 0.0;
    for (record, expected) in fd.iter().enumerate() {
        let got = first[record].eta_derivatives[3];
        worst = worst.max(expected.abs());
        assert!(
            (got - expected).abs() < 5e-6 * (1.0 + expected.abs()),
            "d prediction[{record}]/d eta_shape at an integer shape: got {got}, fd {expected}"
        );
    }
    assert!(worst > 1e-3, "the shape must matter here");
}

#[test]
fn both_transit_paths_are_exact_where_ktr_is_far_below_the_elimination_rate() {
    // A slow transit rate (ktr = 0.1 × the elimination rate) keeps mass unabsorbed long after the
    // old pruning cutoff (32.23 / μ_min), which left the statically lowered path 7%-24% off here
    // (issue #196). Both the lowered path and a model that resolves doses at execution time must
    // now match the oracle.
    let (cl, ktr) = (1.0, 0.01);
    let document = |sourced: bool| {
        let mut scientific = json!({
            "id": "flip-flop",
            "parameters": [
                parameter("CL", cl, "L/h"), parameter("V", 10.0, "L"), parameter("KTR", ktr, "1/h"),
                json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg/L"},
                       "domain": "nonnegative", "role": "residual"})],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                individual_parameter("CL_i", "L/h", scaled_exp("CL", "ETA_CL")),
                individual_parameter("V_i", "L", fixed("V")),
                individual_parameter("KTR_i", "1/h", fixed("KTR"))],
            "components": [{"kind": "transit_absorption_linear", "id": "PK",
                "central_clearance": "CL_i", "central_volume": "V_i", "peripherals": [],
                "absorption": {"model": "transit", "rate": "KTR_i", "n": 3.0}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        });
        if sourced {
            // A literal amount takes the resolving path with F = 1 and the same doses.
            scientific["dose_values"] = json!({"amount": source_literal(100.0)});
        }
        json!({"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific,
               "data_bindings": [], "capability_requirements": [], "extensions": {}})
    };
    let subject = |recorded: bool| {
        let mut records = Vec::new();
        for d in 0..14 {
            records.push(record(
                d,
                24.0 * d as f64,
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: recorded.then_some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            ));
        }
        for (i, t) in [340.0, 400.0].iter().enumerate() {
            records.push(record(100 + i, *t, EventKind::Observation { value: 1.0 }));
        }
        compile_events(&records).unwrap().subjects.remove(0)
    };
    let oracle = |t: f64| -> f64 {
        (0..14)
            .map(|d| {
                mantra_reference::transit_absorption_matrix_exponential(
                    100.0,
                    None,
                    ktr,
                    3,
                    cl,
                    10.0,
                    &[],
                    t - 24.0 * d as f64,
                )
            })
            .sum()
    };
    let resolving = values(&plan(&document(true)), &subject(false), &[0.0]);
    let lowered = values(&plan(&document(false)), &subject(true), &[0.0]);
    for (index, t) in [340.0, 400.0].iter().enumerate() {
        assert_close(
            resolving[index],
            oracle(*t),
            1e-9,
            &format!("resolving path at {t}"),
        );
        assert_close(
            lowered[index],
            oracle(*t),
            1e-9,
            &format!("lowered path at {t}"),
        );
    }
}

#[test]
fn joint_derivative_styles_agree_for_state_dependent_absorption() {
    use mantra_engine::{
        simulate_subject_with_joint_second_order_sensitivities,
        simulate_subject_with_joint_third_order_sensitivities,
    };
    use mantra_model::GradingPolicy;
    let solver = GenericOdeSolverPolicy::default();
    for (label, built, subject) in [
        (
            "k0ka",
            plan(&Scenario::K0ka.document()),
            subject_for(Scenario::K0ka),
        ),
        (
            "transit (Savic N)",
            transit_plan(Transit::Savic),
            Transit::Savic.subject(),
        ),
    ] {
        let p = built.fixed_parameter_ids.len();
        let first = simulate_subject_with_sensitivities(&built, &subject, &ETA, solver).unwrap();
        let joint =
            simulate_subject_with_joint_second_order_sensitivities(&built, &subject, &ETA, solver)
                .unwrap();
        let third = simulate_subject_with_joint_third_order_sensitivities(
            &built,
            &subject,
            &ETA,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        for (record, row) in first.iter().enumerate() {
            for i in 0..ETA.len() {
                let eta_derivative = row.eta_derivatives[i];
                assert!(
                    (joint[record].gradient[p + i] - eta_derivative).abs()
                        < 1e-8 * (1.0 + eta_derivative.abs()),
                    "{label}: joint second-order eta gradient"
                );
                assert!(
                    (third[record].dual.d1[p + i] - eta_derivative).abs()
                        < 1e-8 * (1.0 + eta_derivative.abs()),
                    "{label}: joint third-order eta gradient"
                );
            }
            for j in 0..p {
                assert!(
                    (joint[record].gradient[j] - row.fixed_log_derivatives[j]).abs()
                        < 1e-8 * (1.0 + row.fixed_log_derivatives[j].abs()),
                    "{label}: joint second-order fixed gradient"
                );
            }
        }
        // The fixed-effect block against finite differences of the log parameter, for the two
        // parameters that shape the state-dependent quantities (F0 and D50).
        for id in ["F0", "D50"] {
            let index = built
                .fixed_parameter_ids
                .iter()
                .position(|x| x.0 == id)
                .unwrap();
            let base_document = if label == "k0ka" {
                Scenario::K0ka.document()
            } else {
                Transit::Savic.document()
            };
            let value = built
                .model
                .parameters
                .iter()
                .find(|x| x.id.0 == id)
                .unwrap()
                .value;
            let run = |scale: f64| {
                let mut shifted = base_document.clone();
                for parameter in shifted["scientific_model"]["parameters"]
                    .as_array_mut()
                    .unwrap()
                {
                    if parameter["id"] == id {
                        parameter["value"] = json!(value * scale);
                    }
                }
                values(&plan(&shifted), &subject, &ETA)
            };
            let h: f64 = 1e-6;
            let (up, down) = (run(math::exp(h)), run(math::exp(-h)));
            for (record, row) in joint.iter().enumerate() {
                let fd = (up[record] - down[record]) / (2.0 * h);
                assert!(
                    (row.gradient[index] - fd).abs() < 2e-5 * (1.0 + fd.abs()),
                    "{label}: d prediction[{record}]/d log {id}: got {}, fd {fd}",
                    row.gradient[index]
                );
            }
        }
    }
}

#[test]
fn entry_points_that_cannot_resolve_doses_stay_explicit_for_these_kernels() {
    let solver = GenericOdeSolverPolicy::default();
    for (plan, subject) in [
        (
            plan(&Scenario::FirstOrder.document()),
            subject_for(Scenario::FirstOrder),
        ),
        (transit_plan(Transit::Chain3), Transit::Chain3.subject()),
    ] {
        let error = mantra_engine::simulate_subject_with_directional_sensitivities(
            &plan,
            &subject,
            &ETA,
            &[vec![1.0; plan.fixed_parameter_ids.len() + ETA.len()]],
            solver,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("generic_ode"), "{error}");
    }
}

// --------------------------------------------------------------------------------------------
// Evidence for validation/state_dependent_dosing (MANTRA_STATE_DEPENDENT_TABLE_DIR)
// --------------------------------------------------------------------------------------------

fn evidence_dir() -> Option<std::path::PathBuf> {
    std::env::var("MANTRA_STATE_DEPENDENT_TABLE_DIR")
        .ok()
        .map(std::path::PathBuf::from)
}

/// Observation times that never coincide with a dose or a stage start: 0.1, 0.35, ... 23.85.
fn dense_grid() -> Vec<f64> {
    (0..96).map(|k| 0.1 + 0.25 * k as f64).collect()
}

fn eta_deviation_rows(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    labels: &[(&str, usize)],
) -> Vec<Value> {
    let solver = GenericOdeSolverPolicy::default();
    let first = simulate_subject_with_sensitivities(plan, subject, &ETA, solver).unwrap();
    let value_path = |x: &[f64]| values(plan, subject, x);
    labels
        .iter()
        .map(|(label, index)| {
            let step = 1e-6;
            let fd = central_difference(&value_path, &ETA, *index, step);
            let (mut max_abs, mut scale) = (0.0_f64, 0.0_f64);
            for (row, expected) in first.iter().zip(&fd) {
                max_abs = max_abs.max((row.eta_derivatives[*index] - expected).abs());
                scale = scale.max(expected.abs());
            }
            json!({"label": label, "max_abs_deviation": max_abs, "max_abs_derivative": scale,
                   "finite_difference_step": step, "points": first.len()})
        })
        .collect()
}

/// `(name, engine, oracle)` per stage read on the dense grid, from the probe parameters.
type StageReads = Vec<(String, Vec<f64>, Vec<f64>)>;

#[allow(clippy::too_many_arguments)]
fn write_report(
    name: &str,
    kernel: &str,
    description: &str,
    tolerance: f64,
    times: &[f64],
    engine: &[f64],
    oracle: &[f64],
    sensitivities: Vec<Value>,
    stage_reads: StageReads,
) {
    let Some(directory) = evidence_dir() else {
        return;
    };
    let stages: Vec<Value> = stage_reads
        .iter()
        .map(|(stage, engine, oracle)| json!({"name": stage, "engine": engine, "oracle": oracle}))
        .collect();
    let report = json!({
        "name": name, "kernel": kernel, "description": description, "tolerance": tolerance,
        "dose_times": DOSE_TIMES, "times": times, "engine": engine, "oracle": oracle,
        "sensitivities": sensitivities, "stage_reads": stages,
    });
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join(format!("{name}.json")),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
}

#[test]
fn write_absorption_evidence_reports() {
    if evidence_dir().is_none() {
        return;
    }
    let times = dense_grid();
    let solver = GenericOdeSolverPolicy::default();
    let mammillary = [
        (
            Scenario::FirstOrder,
            "absorption_first_order",
            "mammillary_linear absorption: first_order (F reads the unabsorbed stage, lag reads central)",
        ),
        (
            Scenario::ZeroOrderDuration,
            "absorption_zero_order",
            "mammillary_linear absorption: zero_order (duration, amount and F read the state)",
        ),
        (
            Scenario::Parallel,
            "absorption_parallel",
            "mammillary_linear absorption: parallel (pathway fractions read a stage; FR2 = 1 - FR1)",
        ),
        (
            Scenario::K0ka,
            "absorption_k0ka",
            "mammillary_linear absorption: k0ka (fraction and duration read the two stages)",
        ),
        (
            Scenario::K0kaStar,
            "absorption_k0ka_star",
            "mammillary_linear absorption: k0ka_star (derived first-order rate)",
        ),
    ];
    for (scenario, name, description) in mammillary {
        let plan = plan(&scenario.document());
        let subject = subject_for_on(&times, scenario);
        let engine = values(&plan, &subject, &ETA);
        let expected = oracle_on(&times, scenario, &ETA, None);
        let oracle: Vec<f64> = expected.iter().map(|(_, r)| r.central / V).collect();
        let (_, rows) =
            simulate_subject_with_event_scoped_values(&plan, &subject, &ETA, solver).unwrap();
        let rows: Vec<_> = rows
            .iter()
            .filter(|row| times.iter().any(|t| (t - row.time).abs() < 1e-12))
            .collect();
        let stage_names = scenario.stage_names();
        let mut stage_reads: StageReads = Vec::new();
        let mut names: Vec<String> = stage_names.iter().map(|n| n.to_string()).collect();
        names.push("unabsorbed".into());
        for stage in names {
            let engine_values = rows
                .iter()
                .map(|row| row.values[&probe_id(&stage)])
                .collect();
            let oracle_values = expected
                .iter()
                .map(|(_, reads)| reads.get(&stage, stage_names))
                .collect();
            stage_reads.push((stage, engine_values, oracle_values));
        }
        let sensitivities = eta_deviation_rows(
            &plan,
            &subject,
            &[
                ("d prediction / d eta_KA", 1),
                ("d prediction / d eta_F", 4),
            ],
        );
        write_report(
            name,
            description,
            "each dose resolves its own quantities from the pre-dose amounts",
            1e-4,
            &times,
            &engine,
            &oracle,
            sensitivities,
            stage_reads,
        );
    }
    let transits = [
        (
            Transit::Chain3,
            "transit_integer_n",
            "transit_absorption_linear, N = 3 (explicit stages; amount and lag from dose_values)",
            "ODE chain of three transit compartments",
        ),
        (
            Transit::Literal25,
            "transit_continuous_n",
            "transit_absorption_linear, N = 2.5 (aggregate read through the incomplete gamma)",
            "adaptive Simpson quadrature",
        ),
        (
            Transit::Savic,
            "transit_savic",
            "transit_absorption_linear, Savic N (aggregate read, differentiable in N)",
            "adaptive Simpson quadrature",
        ),
    ];
    for (kind, name, description, _) in transits {
        let plan = transit_plan(kind);
        let subject = kind.subject_on(&times);
        let engine = values(&plan, &subject, &ETA);
        let expected = transit_oracle_on(&times, kind, &ETA, None);
        let oracle: Vec<f64> = expected.iter().map(|(_, r)| r.central / V).collect();
        let (_, rows) =
            simulate_subject_with_event_scoped_values(&plan, &subject, &ETA, solver).unwrap();
        let rows: Vec<_> = rows
            .iter()
            .filter(|row| times.iter().any(|t| (t - row.time).abs() < 1e-12))
            .collect();
        let mut stage_reads: StageReads = Vec::new();
        let mut names: Vec<String> = kind.stage_names().iter().map(|n| n.to_string()).collect();
        names.push("unabsorbed".into());
        for stage in names {
            let engine_values = rows
                .iter()
                .map(|row| row.values[&probe_id(&stage)])
                .collect();
            let oracle_values = expected
                .iter()
                .map(|(_, reads)| {
                    if stage == "unabsorbed" {
                        reads.unabsorbed
                    } else {
                        let j: usize = stage["transit_".len()..].parse().unwrap();
                        reads.stages[j - 1]
                    }
                })
                .collect();
            stage_reads.push((stage, engine_values, oracle_values));
        }
        let sensitivities = eta_deviation_rows(
            &plan,
            &subject,
            &[
                ("d prediction / d eta_KTR", 1),
                ("d prediction / d eta_shape", 3),
            ],
        );
        write_report(
            name,
            description,
            "each dose resolves its own quantities from the pre-dose amounts",
            1e-4,
            &times,
            &engine,
            &oracle,
            sensitivities,
            stage_reads,
        );
    }
}

#[test]
fn a_stage_that_starts_at_an_observation_instant_is_visible_at_that_instant() {
    // The third dose (nominal 8.0 h) has a recorded lag of 0.6 h, so it starts absorbing at
    // exactly 8.6 h. An observation at 8.6 h must already see it, in every stage and in the
    // aggregate (the start is formed as `dose_time + lag`, not as `(t - dose_time) - lag`, which
    // can come out one ulp negative).
    let times = [8.6, 12.0];
    let solver = GenericOdeSolverPolicy::default();
    let plan = plan(&Scenario::K0kaStar.document());
    let subject = subject_for_on(&times, Scenario::K0kaStar);
    let (_, rows) =
        simulate_subject_with_event_scoped_values(&plan, &subject, &ETA, solver).unwrap();
    let rows: Vec<_> = rows
        .iter()
        .filter(|row| times.iter().any(|t| (t - row.time).abs() < 1e-12))
        .collect();
    let expected = oracle_on(&times, Scenario::K0kaStar, &ETA, None);
    let names = Scenario::K0kaStar.stage_names();
    for name in names.iter().copied().chain(["unabsorbed"]) {
        assert_close(
            rows[0].values[&probe_id(name)],
            expected[0].1.get(name, names),
            2e-5,
            &format!("k0ka_star {name} at the start instant"),
        );
    }
    // The freshly started dose really is in the stages (the read is not trivially empty).
    assert!(expected[0].1.unabsorbed() > 50.0);

    let plan = transit_plan(Transit::Literal25);
    let subject = Transit::Literal25.subject_on(&times);
    let (_, rows) =
        simulate_subject_with_event_scoped_values(&plan, &subject, &ETA, solver).unwrap();
    let rows: Vec<_> = rows
        .iter()
        .filter(|row| times.iter().any(|t| (t - row.time).abs() < 1e-12))
        .collect();
    let expected = transit_oracle_on(&times, Transit::Literal25, &ETA, None);
    assert_close(
        rows[0].values[&probe_id("unabsorbed")],
        expected[0].1.unabsorbed,
        2e-5,
        "transit unabsorbed at the start instant",
    );
}
