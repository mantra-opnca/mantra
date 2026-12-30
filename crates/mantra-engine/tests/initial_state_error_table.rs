//! Issue #105 evidence tables: per-kernel x derivative-order error against independent oracles, and
//! the checkpointed adjoint against the forward-mode gradient.
//!
//! Every kernel is run on a scenario with a parameter-valued baseline, doses, a full reset, and (for
//! the two-compartment kernels) a partial reset, and compared with an oracle that shares no code
//! with the engine: the `mantra_reference` jet oracles (`Jet3`, `expm_jet`,
//! `michaelis_menten_state_jet`, `zero_order_elimination_jet`). The comparison covers the
//! prediction and its derivatives through third order in the joint `[fixed_log; eta]` coordinate.
//!
//! The assertions gate every `cargo test` run. When `MANTRA_INITIAL_STATE_TABLE_DIR` is set, the
//! measured errors are also written there as JSON
//! (`kernel_error_table.json`, `adjoint_vs_forward.json`) for
//! `validation/scripts/verify_initial_state_error_tables.py`, which renders the README tables.
//!
//! `generic_ode_error_by_derivative_atol_factor` is the one test here that asserts nothing about the
//! bounds: it measures how the `generic_ode` error against the same oracle grows with the policy's
//! `deriv_atol_factor` (issue #256, gate C), including the factors that leave the bounds. It runs
//! only when `MANTRA_DERIV_ATOL_FACTOR_REPORT_DIR` is set and then writes
//! `deriv_atol_oracle_error.json` there, stamped with the revision it ran at.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    simulate_subject_with_joint_higher_order_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GradingPolicy};
use mantra_reference::jet::{expm_jet, jet_mat_vec, Jet3, JetMat};
use mantra_reference::nonlinear_ode::michaelis_menten_state_jet;
use mantra_reference::zero_order_elimination::zero_order_elimination_jet;
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

/// The integrator, also for a `generic_ode` compilation proves affine in its state: the tests that
/// call it exercise the integrator's own primitives (the checkpointed adjoint, the directional
/// solves, its batching and tolerances), which the matrix-exponential backend refuses by name
/// (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

const CL: f64 = 4.0;
const V: f64 = 20.0;
const Q: f64 = 3.0;
const V2: f64 = 30.0;
const A0: f64 = 60.0;
const ETA: [f64; 2] = [0.1, -0.15];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kernel {
    OneCompartment,
    Mammillary,
    MatrixExponential,
    GenericOde,
    MichaelisMenten,
    ZeroOrder,
    Transit,
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Kernel::OneCompartment => "one_compartment_linear",
            Kernel::Mammillary => "mammillary_linear",
            Kernel::MatrixExponential => "matrix_exponential",
            Kernel::GenericOde => "generic_ode",
            Kernel::MichaelisMenten => "one_compartment_michaelis_menten",
            Kernel::ZeroOrder => "one_compartment_zero_order_elimination",
            Kernel::Transit => "transit_absorption_linear",
        }
    }

    fn two_compartment(self) -> bool {
        matches!(
            self,
            Kernel::Mammillary | Kernel::MatrixExponential | Kernel::GenericOde | Kernel::Transit
        )
    }

    /// Compartment names as this kernel spells them: (central, peripheral).
    fn names(self) -> (&'static str, &'static str) {
        match self {
            Kernel::MatrixExponential | Kernel::GenericOde => ("Central", "Peripheral"),
            _ => ("central", "peripheral_1"),
        }
    }

    fn oracle(self) -> &'static str {
        match self {
            Kernel::OneCompartment => "Jet3 closed form A0 exp(-k t)",
            Kernel::Mammillary | Kernel::MatrixExponential | Kernel::GenericOde => {
                "Jet3 matrix exponential (expm_jet)"
            }
            Kernel::MichaelisMenten => "Jet3 Lambert-W closed form (michaelis_menten_state_jet)",
            Kernel::ZeroOrder => "Jet3 clamped linear decay (zero_order_elimination_jet)",
            Kernel::Transit => "Jet3 matrix exponential of the disposition (baseline only)",
        }
    }
}

fn param(id: &str, value: f64, unit: &str, role: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn eta(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}

fn with_eta(id: &str, eta_id: &str) -> Value {
    json!({"op": "multiply", "args": [fixed(id), {"op": "exp", "arg": eta(eta_id)}]})
}

fn ratio(numerator: &str, denominator: &str) -> Value {
    json!({"op": "divide",
           "numerator": {"op": "individual", "id": numerator},
           "denominator": {"op": "individual", "id": denominator}})
}

fn individual(id: &str, unit: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": unit}, "expression": expression})
}

fn model_document(kernel: Kernel, zero_baseline: bool) -> Value {
    let mut parameters = vec![
        param("CL", CL, "L/h", "structural", "positive"),
        param("V", V, "L", "structural", "positive"),
        param("A0", A0, "mg", "structural", "positive"),
        param("SIGMA_ADD", 0.05, "mg/L", "residual", "nonnegative"),
        param("SIGMA_PROP", 0.1, "1", "residual", "nonnegative"),
    ];
    // The baseline: A0 * exp(ETA_1), or A0 * ETA_1 (exactly zero at ETA_1 = 0, sensitivity intact).
    let baseline = if zero_baseline {
        json!({"op": "multiply", "args": [fixed("A0"), eta("ETA_1")]})
    } else {
        with_eta("A0", "ETA_1")
    };
    let mut individuals = vec![
        individual("CL_i", "L/h", with_eta("CL", "ETA_2")),
        individual("V_i", "L", fixed("V")),
        individual("A0_i", "mg", baseline),
    ];
    let peripheral_baseline = individual(
        "A0P_i",
        "mg",
        json!({"op": "multiply", "args": [
            {"op": "constant", "value": 0.5}, with_eta("A0", "ETA_2")]}),
    );
    let two_compartment_rates = |individuals: &mut Vec<Value>| {
        individuals.push(individual("Q_i", "L/h", fixed("Q")));
        individuals.push(individual("V2_i", "L", fixed("V2")));
        individuals.push(individual("K10_i", "1/h", ratio("CL_i", "V_i")));
        individuals.push(individual("K12_i", "1/h", ratio("Q_i", "V_i")));
        individuals.push(individual("K21_i", "1/h", ratio("Q_i", "V2_i")));
    };
    let central_baseline = json!({"source": "individual", "id": "A0_i"});
    let peripheral = json!({"source": "individual", "id": "A0P_i"});
    let (central, peripheral_name) = kernel.names();
    let (component, prediction) = match kernel {
        Kernel::OneCompartment => (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i",
                   "initial_state": {(central): central_baseline}}),
            json!("central_concentration"),
        ),
        Kernel::Mammillary | Kernel::Transit => {
            parameters.push(param("Q", Q, "L/h", "structural", "positive"));
            parameters.push(param("V2", V2, "L", "structural", "positive"));
            individuals.push(individual("Q_i", "L/h", fixed("Q")));
            individuals.push(individual("V2_i", "L", fixed("V2")));
            individuals.push(peripheral_baseline);
            let mut component = json!({
                "kind": if kernel == Kernel::Mammillary { "mammillary_linear" }
                        else { "transit_absorption_linear" },
                "id": "PK", "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}],
                "initial_state": {(central): central_baseline, (peripheral_name): peripheral}});
            if kernel == Kernel::Mammillary {
                component["dosing"] = json!({"mode": "direct", "route": "iv_bolus"});
            } else {
                parameters.push(param("KTR", 1.2, "1/h", "structural", "positive"));
                parameters.push(param("NN", 2.5, "1", "structural", "positive"));
                individuals.push(individual("KTR_i", "1/h", fixed("KTR")));
                individuals.push(individual("NN_i", "1", fixed("NN")));
                component["absorption"] = json!({"model": "transit", "rate": "KTR_i", "n": "NN_i"});
            }
            (component, json!("central_concentration"))
        }
        Kernel::MatrixExponential | Kernel::GenericOde => {
            parameters.push(param("Q", Q, "L/h", "structural", "positive"));
            parameters.push(param("V2", V2, "L", "structural", "positive"));
            two_compartment_rates(&mut individuals);
            individuals.push(peripheral_baseline);
            let initial = json!({(central): central_baseline, (peripheral_name): peripheral});
            let component = if kernel == Kernel::MatrixExponential {
                json!({"kind": "matrix_exponential", "id": "PK",
                       "compartments": [central, peripheral_name],
                       "transfers": [
                           {"from": central, "to": peripheral_name, "rate": "K12_i"},
                           {"from": peripheral_name, "to": central, "rate": "K21_i"}],
                       "eliminations": [{"compartment": central, "rate": "K10_i"}],
                       "dose_compartment": central, "initial_state": initial})
            } else {
                let state = |id: &str| json!({"op": "state", "id": id});
                let rate = |id: &str| json!({"op": "individual", "id": id});
                let times = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
                json!({"kind": "generic_ode", "id": "PK",
                       "compartments": [central, peripheral_name],
                       "derivatives": [
                           {"op": "add", "args": [
                               {"op": "negate", "arg": {"op": "add", "args": [
                                   times(rate("K12_i"), state(central)),
                                   times(rate("K10_i"), state(central))]}},
                               times(rate("K21_i"), state(peripheral_name))]},
                           {"op": "subtract", "left": times(rate("K12_i"), state(central)),
                            "right": times(rate("K21_i"), state(peripheral_name))}],
                       "dosing": {"mode": "direct", "dose_compartment": central},
                       "initial_state": initial})
            };
            (component, json!({"compartment": {"id": central}}))
        }
        Kernel::MichaelisMenten => {
            parameters.push(param("VMAX", 40.0, "mg/h", "structural", "positive"));
            parameters.push(param("KM", 80.0, "mg", "structural", "positive"));
            individuals.push(individual("Vmax_i", "mg/h", with_eta("VMAX", "ETA_2")));
            individuals.push(individual("Km_i", "mg", fixed("KM")));
            (
                json!({"kind": "one_compartment_michaelis_menten", "id": "PK",
                       "vmax": "Vmax_i", "km": "Km_i", "volume": "V_i",
                       "initial_state": {(central): central_baseline}}),
                json!("central_concentration"),
            )
        }
        Kernel::ZeroOrder => {
            parameters.push(param("K0", 20.0, "mg/h", "structural", "positive"));
            individuals.push(individual("K0_i", "mg/h", with_eta("K0", "ETA_2")));
            (
                json!({"kind": "one_compartment_zero_order_elimination", "id": "PK",
                       "k0": "K0_i", "volume": "V_i",
                       "initial_state": {(central): central_baseline}}),
                json!("central_concentration"),
            )
        }
    };
    // Kernels that do not use CL_i must not leave an unreferenced structural parameter behind.
    if matches!(kernel, Kernel::MichaelisMenten | Kernel::ZeroOrder) {
        parameters.retain(|p| p["id"] != "CL");
        individuals.retain(|p| p["id"] != "CL_i");
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("initial-state-table-{}", kernel.name()),
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_1", "ETA_2"],
                                "covariance": [[0.09, 0.0], [0.0, 0.09]]}],
            "individual_parameters": individuals,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "combined_normal",
                                          "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}]
        }
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .expect("model package loads")
        .package
        .compile()
        .expect("model compiles")
}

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

fn iv_dose(amount: f64) -> EventKind {
    EventKind::Dose {
        administration: DoseAdministration::Iv,
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
        tags: Default::default(),
    }
}

/// Observations, doses (not for the transit kernel, whose dose-history derivatives are outside the
/// baseline claim), a full reset, and, where a surviving compartment exists, a partial reset.
fn scenario_events(kernel: Kernel) -> Vec<EventRecord> {
    let mut events: Vec<(f64, EventKind)> = Vec::new();
    let observe = |t: f64| (t, EventKind::Observation { value: 0.0 });
    let full_reset = (
        5.0,
        EventKind::Reset {
            compartments: vec![],
            assignment: None,
            steady_state: None,
        },
    );
    events.push(observe(0.5));
    if kernel != Kernel::Transit {
        events.push((2.0, iv_dose(40.0)));
    }
    events.extend([
        observe(2.5),
        observe(4.0),
        full_reset,
        observe(5.5),
        observe(7.0),
    ]);
    if kernel != Kernel::Transit {
        events.push((8.0, iv_dose(25.0)));
    }
    events.push(observe(9.0));
    if kernel.two_compartment() && kernel != Kernel::Transit {
        events.push((
            10.0,
            EventKind::Reset {
                compartments: vec![kernel.names().1.to_string()],
                assignment: None,
                steady_state: None,
            },
        ));
    }
    events.extend([observe(10.5), observe(12.0), observe(14.0)]);
    events
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect()
}

/// Parameter jets over the joint `[fixed_log; eta]` coordinate.
struct Coordinates {
    m: usize,
    index: BTreeMap<String, usize>,
    values: BTreeMap<String, f64>,
    fixed_count: usize,
    eta: [f64; 2],
}

impl Coordinates {
    fn new(plan: &ExecutableModelPlan, eta: [f64; 2]) -> Self {
        let index: BTreeMap<String, usize> = plan
            .fixed_parameter_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (id.0.clone(), i))
            .collect();
        let values = plan
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.0.clone(), parameter.value))
            .collect();
        let fixed_count = plan.fixed_parameter_ids.len();
        Coordinates {
            m: fixed_count + plan.eta_ids.len(),
            index,
            values,
            fixed_count,
            eta,
        }
    }

    /// `value * exp(delta)`: the fixed parameter as a function of its log coordinate.
    fn theta(&self, id: &str) -> Jet3 {
        let position = *self
            .index
            .get(id)
            .unwrap_or_else(|| panic!("no fixed {id}"));
        Jet3::variable(self.m, position, 0.0)
            .exp()
            .scale(self.values[id])
    }

    fn eta(&self, which: usize) -> Jet3 {
        Jet3::variable(self.m, self.fixed_count + which, self.eta[which])
    }

    fn constant(&self, value: f64) -> Jet3 {
        Jet3::constant(self.m, value)
    }
}

/// The oracle's model of one scenario: how state advances, what is predicted, what a reset restores.
struct Oracle<'a> {
    kernel: Kernel,
    c: &'a Coordinates,
    zero_baseline: bool,
}

impl Oracle<'_> {
    fn eta_exp(&self, which: usize) -> Jet3 {
        self.c.eta(which).exp()
    }

    fn central_baseline(&self) -> Jet3 {
        let a0 = self.c.theta("A0");
        if self.zero_baseline {
            a0.mul(&self.c.eta(0))
        } else {
            a0.mul(&self.eta_exp(0))
        }
    }

    fn baseline(&self) -> Vec<Jet3> {
        let mut state = vec![self.central_baseline()];
        if self.kernel.two_compartment() {
            state.push(
                self.c
                    .constant(0.5)
                    .mul(&self.c.theta("A0"))
                    .mul(&self.eta_exp(1)),
            );
        }
        state
    }

    fn cl(&self) -> Jet3 {
        self.c.theta("CL").mul(&self.eta_exp(1))
    }

    fn volume(&self) -> Jet3 {
        self.c.theta("V")
    }

    fn advance(&self, state: &mut [Jet3], dt: f64) {
        if dt <= 0.0 {
            return;
        }
        match self.kernel {
            Kernel::OneCompartment => {
                let k = self.cl().div(&self.volume());
                state[0] = state[0].mul(&k.scale(-dt).exp());
            }
            Kernel::Mammillary
            | Kernel::MatrixExponential
            | Kernel::GenericOde
            | Kernel::Transit => {
                let v = self.volume();
                let q = self.c.theta("Q");
                let k10 = self.cl().div(&v);
                let k12 = q.div(&v);
                let k21 = q.div(&self.c.theta("V2"));
                let matrix: JetMat =
                    vec![vec![k10.add(&k12).neg(), k21.clone()], vec![k12, k21.neg()]];
                let next = jet_mat_vec(&expm_jet(&matrix, dt), state);
                state.clone_from_slice(&next);
            }
            Kernel::MichaelisMenten => {
                let vmax = self.c.theta("VMAX").mul(&self.eta_exp(1));
                state[0] = michaelis_menten_state_jet(&vmax, &self.c.theta("KM"), &state[0], dt);
            }
            Kernel::ZeroOrder => {
                let k0 = self.c.theta("K0").mul(&self.eta_exp(1));
                state[0] = zero_order_elimination_jet(&k0, &state[0], dt);
            }
        }
    }

    /// The engine predicts an amount for the ODE-backed compartment kernels, a concentration else.
    fn predict(&self, state: &[Jet3]) -> Jet3 {
        match self.kernel {
            Kernel::MatrixExponential | Kernel::GenericOde => state[0].clone(),
            _ => state[0].div(&self.volume()),
        }
    }

    fn reset_indices(&self, names: &[String]) -> Vec<usize> {
        if names.is_empty() {
            return (0..self.baseline().len()).collect();
        }
        let (central, _) = self.kernel.names();
        names
            .iter()
            .map(|name| usize::from(name != central))
            .collect()
    }

    fn run(&self, events: &[EventRecord]) -> Vec<Jet3> {
        let mut state = self.baseline();
        let mut now = 0.0;
        let mut predictions = Vec::new();
        for event in events {
            self.advance(&mut state, event.time - now);
            now = event.time;
            match &event.event {
                EventKind::Observation { .. } => predictions.push(self.predict(&state)),
                EventKind::Dose {
                    amount: Some(amount),
                    ..
                } => state[0] = state[0].add_constant(*amount),
                EventKind::Reset { compartments, .. } => {
                    let baseline = self.baseline();
                    for i in self.reset_indices(compartments) {
                        state[i] = baseline[i].clone();
                    }
                }
                other => panic!("scenario uses no {other:?}"),
            }
        }
        predictions
    }
}

#[derive(Default, Clone)]
struct OrderError {
    max_abs: f64,
    /// `|engine - oracle| / (1 + |oracle|)`, so entries near zero do not inflate the ratio.
    max_scaled: f64,
    entries: usize,
}

impl OrderError {
    fn observe(&mut self, engine: f64, oracle: f64) {
        let abs = (engine - oracle).abs();
        self.max_abs = self.max_abs.max(abs);
        self.max_scaled = self.max_scaled.max(abs / (1.0 + oracle.abs()));
        self.entries += 1;
    }

    fn to_json(&self) -> Value {
        json!({"max_abs": self.max_abs, "max_scaled": self.max_scaled, "entries": self.entries})
    }
}

struct Measured {
    name: String,
    kernel: Kernel,
    scenario: &'static str,
    /// Value, gradient, Hessian, third-order errors.
    orders: [OrderError; 4],
    observations: usize,
}

fn measure(kernel: Kernel, scenario: &'static str, zero_baseline: bool) -> Measured {
    measure_with(kernel, scenario, zero_baseline, integrator())
}

fn measure_with(
    kernel: Kernel,
    scenario: &'static str,
    zero_baseline: bool,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Measured {
    let plan = compile(&model_document(kernel, zero_baseline));
    let events = scenario_events(kernel);
    // The zero-baseline scenario evaluates at ETA_1 = 0, where `A0 * ETA_1` is exactly zero.
    let eta = if zero_baseline { [0.0, ETA[1]] } else { ETA };
    let coordinates = Coordinates::new(&plan, eta);
    let oracle = Oracle {
        kernel,
        c: &coordinates,
        zero_baseline,
    };
    let oracle_jets = oracle.run(&events);
    let population = compile_events(&events).unwrap();
    let engine = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &population.subjects[0],
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    assert_eq!(engine.len(), oracle_jets.len());
    let m = coordinates.m;
    let mut orders: [OrderError; 4] = Default::default();
    for (e, o) in engine.iter().zip(&oracle_jets) {
        orders[0].observe(e.dual.value, o.v);
        for i in 0..m {
            orders[1].observe(e.dual.d1[i], o.g[i]);
            for j in 0..m {
                orders[2].observe(e.dual.d2[i][j], o.h_at(i, j));
                for k in 0..m {
                    orders[3].observe(e.dual.d3[[i, j, k]], o.t_at(i, j, k));
                }
            }
        }
    }
    Measured {
        name: format!("{}:{scenario}", kernel.name()),
        kernel,
        scenario,
        orders,
        observations: engine.len(),
    }
}

/// Per-kernel-class tolerance on the scaled error, set about two orders of magnitude above the
/// errors measured when the table was built: closed-form kernels and the Lambert-W kernel agree with
/// the oracle to rounding, the diffsol-backed `generic_ode` to solver tolerance (`rtol` 1e-10 in the
/// default policy, amplified by each differentiation).
fn tolerance(kernel: Kernel, order: usize) -> f64 {
    match (kernel, order) {
        (Kernel::GenericOde, 0) => 1e-8,
        (Kernel::GenericOde, 1) => 1e-7,
        (Kernel::GenericOde, _) => 1e-6,
        (_, 0) => 1e-12,
        (_, 1) => 1e-11,
        (_, 2) => 1e-10,
        (_, _) => 1e-9,
    }
}

const ORDER_NAMES: [&str; 4] = ["value", "gradient", "hessian", "third"];

fn write_report(name: &str, report: &Value) {
    if let Ok(directory) = std::env::var("MANTRA_INITIAL_STATE_TABLE_DIR") {
        let path = std::path::Path::new(&directory).join(name);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(path, serde_json::to_string_pretty(report).unwrap() + "\n").unwrap();
    }
}

#[test]
fn kernel_by_derivative_order_error_table() {
    let scenarios = [
        (
            Kernel::OneCompartment,
            "baseline + dose + full reset",
            false,
        ),
        (
            Kernel::Mammillary,
            "baseline + dose + full and partial reset",
            false,
        ),
        (
            Kernel::MatrixExponential,
            "baseline + dose + full and partial reset",
            false,
        ),
        (
            Kernel::GenericOde,
            "baseline + dose + full and partial reset",
            false,
        ),
        (
            Kernel::MichaelisMenten,
            "baseline + dose + full reset",
            false,
        ),
        (
            Kernel::MichaelisMenten,
            "exactly-zero parameter baseline + dose + full reset",
            true,
        ),
        (
            Kernel::ZeroOrder,
            "baseline + dose + full reset, clamp active",
            false,
        ),
        (
            Kernel::Transit,
            "baseline alone + full reset (no dose history)",
            false,
        ),
    ];
    let mut rows = Vec::new();
    for (kernel, scenario, zero_baseline) in scenarios {
        let measured = measure(kernel, scenario, zero_baseline);
        for (order, error) in measured.orders.iter().enumerate() {
            assert!(
                error.max_scaled <= tolerance(kernel, order),
                "{} {}: scaled error {:e} exceeds {:e}",
                measured.name,
                ORDER_NAMES[order],
                error.max_scaled,
                tolerance(kernel, order)
            );
        }
        rows.push(json!({
            "kernel": measured.kernel.name(),
            "scenario": measured.scenario,
            "oracle": measured.kernel.oracle(),
            "observations": measured.observations,
            "orders": {
                "value": measured.orders[0].to_json(),
                "gradient": measured.orders[1].to_json(),
                "hessian": measured.orders[2].to_json(),
                "third": measured.orders[3].to_json(),
            },
            "tolerance": {
                "value": tolerance(kernel, 0), "gradient": tolerance(kernel, 1),
                "hessian": tolerance(kernel, 2), "third": tolerance(kernel, 3),
            },
        }));
    }
    write_report(
        "kernel_error_table.json",
        &json!({
            "description": "Engine vs independent Jet3 oracle, joint [fixed_log; eta] coordinate, \
        Dense grading. Errors are max over all observations and all derivative entries; scaled = \
        |engine - oracle| / (1 + |oracle|).",
            "eta": ETA,
            "rows": rows,
        }),
    );
}

/// The derivative-slot tolerance factors measured by
/// `generic_ode_error_by_derivative_atol_factor`: the landed default and the steps either side of it.
const DERIV_ATOL_FACTORS: [f64; 6] = [1.0, 10.0, 30.0, 100.0, 300.0, 1000.0];

#[test]
fn generic_ode_error_by_derivative_atol_factor() {
    let Ok(directory) = std::env::var("MANTRA_DERIV_ATOL_FACTOR_REPORT_DIR") else {
        return;
    };
    let scenario = "baseline + dose + full and partial reset";
    let default_policy = integrator();
    let mut report = json!({"issue": 256});
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    evidence_provenance::stamp(&mut report, &root);
    let rows: Vec<Value> = DERIV_ATOL_FACTORS
        .iter()
        .map(|&factor| {
            let mut solver = integrator();
            solver.tolerances.deriv_atol_factor = factor;
            let measured = measure_with(Kernel::GenericOde, scenario, false, solver);
            let scaled: Vec<f64> = measured
                .orders
                .iter()
                .map(|order| order.max_scaled)
                .collect();
            let bounds: Vec<f64> = (0..4)
                .map(|order| tolerance(Kernel::GenericOde, order))
                .collect();
            json!({
                "factor": factor,
                "deriv_atol": solver.tolerances.atol * factor,
                "scaled_error": {
                    "value": scaled[0], "gradient": scaled[1],
                    "hessian": scaled[2], "third": scaled[3],
                },
                "inside_bounds": scaled.iter().zip(&bounds).all(|(error, bound)| error <= bound),
                "margin": scaled.iter().zip(&bounds).map(|(error, bound)| bound / error)
                    .fold(f64::INFINITY, f64::min),
            })
        })
        .collect();
    report["description"] = json!(
        "Engine vs independent Jet3 oracle for the generic_ode component of the initial-state \
         scenario, by the policy's deriv_atol_factor (rtol, atol and the bounds unchanged). \
         scaled_error = max |engine - oracle| / (1 + |oracle|) per derivative order; margin = \
         the smallest bound / scaled_error over the four orders."
    );
    report["kernel"] = json!("generic_ode");
    report["scenario"] = json!(scenario);
    report["backend"] = json!("integrator");
    report["rtol"] = json!(default_policy.tolerances.rtol);
    report["atol"] = json!(default_policy.tolerances.atol);
    report["default_factor"] = json!(default_policy.tolerances.deriv_atol_factor);
    report["bounds"] = json!({
        "value": tolerance(Kernel::GenericOde, 0), "gradient": tolerance(Kernel::GenericOde, 1),
        "hessian": tolerance(Kernel::GenericOde, 2), "third": tolerance(Kernel::GenericOde, 3),
    });
    report["rows"] = json!(rows);
    let directory = std::path::Path::new(&directory);
    std::fs::create_dir_all(directory).unwrap();
    std::fs::write(
        directory.join("deriv_atol_oracle_error.json"),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
}

// ---------------------------------------------------------------------------------------------
// Adjoint versus forward gradient
// ---------------------------------------------------------------------------------------------

fn observed(row: usize, time: f64, value: f64) -> EventRecord {
    record(row, time, EventKind::Observation { value })
}

fn reset(row: usize, time: f64, compartments: &[&str]) -> EventRecord {
    record(
        row,
        time,
        EventKind::Reset {
            compartments: compartments.iter().map(|name| name.to_string()).collect(),
            assignment: None,
            steady_state: None,
        },
    )
}

struct AdjointCase {
    name: &'static str,
    description: &'static str,
    events: Vec<EventRecord>,
}

fn adjoint_cases() -> Vec<AdjointCase> {
    vec![
        AdjointCase {
            name: "baseline_only",
            description: "parameter-valued baselines, observations only",
            events: vec![
                observed(0, 0.5, 2.5),
                observed(1, 2.0, 2.0),
                observed(2, 5.0, 1.2),
            ],
        },
        AdjointCase {
            name: "dose_without_reset",
            description:
                "a plain dose after t = 0 (a state jump; the adjoint splits the subject there, #261)",
            events: vec![
                observed(0, 0.5, 2.5),
                record(1, 1.0, iv_dose(40.0)),
                observed(2, 1.5, 3.0),
                observed(3, 6.0, 1.1),
            ],
        },
        AdjointCase {
            name: "full_reset_and_dose",
            description: "a dose, then a reset of every compartment",
            events: vec![
                observed(0, 0.5, 2.5),
                record(1, 1.0, iv_dose(40.0)),
                observed(2, 1.5, 3.0),
                reset(3, 3.0, &[]),
                observed(4, 4.0, 2.0),
                observed(5, 6.0, 1.1),
            ],
        },
        AdjointCase {
            name: "partial_reset_and_dose",
            description: "a dose, then a reset of Peripheral only; Central survives",
            events: vec![
                observed(0, 0.5, 4.0),
                record(1, 1.0, iv_dose(40.0)),
                observed(2, 1.5, 6.0),
                reset(3, 3.0, &["Peripheral"]),
                observed(4, 3.5, 5.0),
                record(5, 4.0, iv_dose(25.0)),
                observed(6, 5.0, 6.5),
                observed(7, 8.0, 3.0),
            ],
        },
        AdjointCase {
            name: "consecutive_partial_resets",
            description: "Peripheral, then Central, then every compartment",
            events: vec![
                observed(0, 0.5, 4.0),
                reset(1, 2.0, &["Peripheral"]),
                observed(2, 2.5, 3.5),
                record(3, 3.0, iv_dose(30.0)),
                reset(4, 4.0, &["Central"]),
                observed(5, 4.5, 2.0),
                observed(6, 5.5, 2.5),
                reset(7, 6.0, &[]),
                observed(8, 7.0, 3.0),
            ],
        },
    ]
}

#[test]
fn adjoint_versus_forward_gradient_table() {
    let plan = compile(&model_document(Kernel::GenericOde, false));
    let solver = integrator();
    let mut labels: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.clone())
        .collect();
    labels.extend(plan.residual_parameter_ids().iter().map(|id| id.0.clone()));
    labels.extend(plan.eta_ids.iter().map(|id| id.0.clone()));
    let mut cases = Vec::new();
    for case in adjoint_cases() {
        let population = compile_events(&case.events).unwrap();
        let subject = &population.subjects[0];
        let adjoint = conditional_nll_adjoint_gradient(&plan, subject, &ETA, solver).unwrap();
        let dimension = adjoint.len();
        assert_eq!(dimension, labels.len());
        let directions: Vec<Vec<f64>> = (0..dimension)
            .map(|i| (0..dimension).map(|j| f64::from(i == j)).collect())
            .collect();
        let forward =
            conditional_nll_directional_derivative(&plan, subject, &ETA, &directions, solver)
                .unwrap();
        let mut coordinates = Vec::new();
        let mut worst = 0.0_f64;
        for (i, (a, f)) in adjoint.iter().zip(&forward).enumerate() {
            let scaled = (a - f).abs() / (1.0 + f.abs());
            worst = worst.max(scaled);
            coordinates.push(json!({
                "coordinate": labels[i], "adjoint": a, "forward": f,
                "abs_diff": (a - f).abs(), "scaled_diff": scaled,
            }));
        }
        assert!(
            worst <= 1e-4,
            "{}: adjoint vs forward scaled difference {worst:e}",
            case.name
        );
        cases.push(json!({
            "case": case.name, "description": case.description,
            "max_scaled_diff": worst, "coordinates": coordinates,
        }));
    }
    write_report(
        "adjoint_vs_forward.json",
        &json!({
            "description": "Checkpointed generic_ode adjoint gradient of the conditional NLL vs the \
        forward-mode directional derivative, joint [fixed_log; residual_log; eta] coordinate; scaled = \
        |adjoint - forward| / (1 + |forward|).",
            "model": "two-compartment generic_ode, parameter-valued baseline in both compartments",
            "eta": ETA,
            "cases": cases,
        }),
    );
}

// ---------------------------------------------------------------------------------------------
// Dense trajectories and sensitivities for the evidence plots
// ---------------------------------------------------------------------------------------------

/// The scenario's doses and resets with observations on a dense grid, offset from every event time.
fn dense_events(kernel: Kernel) -> Vec<EventRecord> {
    let mut timed: Vec<(f64, EventKind)> = scenario_events(kernel)
        .into_iter()
        .filter(|event| !matches!(event.event, EventKind::Observation { .. }))
        .map(|event| (event.time, event.event))
        .collect();
    timed.extend((0..56).map(|k| {
        (
            0.125 + 0.25 * f64::from(k),
            EventKind::Observation { value: 0.0 },
        )
    }));
    timed.sort_by(|a, b| a.0.total_cmp(&b.0));
    timed
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect()
}

/// Writes `kernel_trajectories.json` for `validation/scripts/plot_initial_state.py`: engine and
/// oracle predictions and their sensitivities to `log A0` and `eta_2` on a dense time grid.
#[test]
fn dense_trajectory_and_sensitivity_data_for_plots() {
    if std::env::var("MANTRA_INITIAL_STATE_TABLE_DIR").is_err() {
        return;
    }
    let scenarios = [
        (Kernel::OneCompartment, false),
        (Kernel::Mammillary, false),
        (Kernel::MatrixExponential, false),
        (Kernel::GenericOde, false),
        (Kernel::MichaelisMenten, false),
        (Kernel::MichaelisMenten, true),
        (Kernel::ZeroOrder, false),
        (Kernel::Transit, false),
    ];
    let mut panels = Vec::new();
    for (kernel, zero_baseline) in scenarios {
        let plan = compile(&model_document(kernel, zero_baseline));
        let events = dense_events(kernel);
        let eta = if zero_baseline { [0.0, ETA[1]] } else { ETA };
        let coordinates = Coordinates::new(&plan, eta);
        let oracle = Oracle {
            kernel,
            c: &coordinates,
            zero_baseline,
        }
        .run(&events);
        let population = compile_events(&events).unwrap();
        let engine = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &population.subjects[0],
            &eta,
            GradingPolicy::Dense,
            integrator(),
        )
        .unwrap();
        let a0 = coordinates.index["A0"];
        let eta_2 = coordinates.fixed_count + 1;
        let times: Vec<f64> = events
            .iter()
            .filter(|event| matches!(event.event, EventKind::Observation { .. }))
            .map(|event| event.time)
            .collect();
        let markers: Vec<Value> = events
            .iter()
            .filter_map(|event| match &event.event {
                EventKind::Dose { .. } => Some(json!({"time": event.time, "kind": "dose"})),
                EventKind::Reset { compartments, .. } => Some(json!({
                    "time": event.time,
                    "kind": if compartments.is_empty() { "full_reset" } else { "partial_reset" },
                })),
                _ => None,
            })
            .collect();
        panels.push(json!({
            "kernel": kernel.name(),
            "scenario": if zero_baseline { "exactly-zero baseline" } else { "baseline" },
            "times": times,
            "markers": markers,
            "engine": {
                "value": engine.iter().map(|e| e.dual.value).collect::<Vec<_>>(),
                "d_log_a0": engine.iter().map(|e| e.dual.d1[a0]).collect::<Vec<_>>(),
                "d_eta_2": engine.iter().map(|e| e.dual.d1[eta_2]).collect::<Vec<_>>(),
            },
            "oracle": {
                "value": oracle.iter().map(|o| o.v).collect::<Vec<_>>(),
                "d_log_a0": oracle.iter().map(|o| o.g[a0]).collect::<Vec<_>>(),
                "d_eta_2": oracle.iter().map(|o| o.g[eta_2]).collect::<Vec<_>>(),
            },
            "oracle_name": kernel.oracle(),
            "prediction": if matches!(kernel, Kernel::MatrixExponential | Kernel::GenericOde) {
                "central amount (mg)" } else { "central concentration (mg/L)" },
        }));
    }
    write_report(
        "kernel_trajectories.json",
        &json!({"eta": ETA, "panels": panels}),
    );
}
