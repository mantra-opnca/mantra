//! Issue #99: model-sourced dose values across the analytical kernels.
//!
//! The oracle here is a fixed-step RK4 integration of the kernel's linear or nonlinear ODE with
//! the dose events applied by hand at their resolved times — an algorithm that shares nothing with
//! the closed-form/spectral kernels or the event scheduler under test. Each kernel is exercised
//! through a state-dependent bioavailability and a state-dependent lag, so a kernel that applies
//! the dose before reading the state, reads a stale state, or drops the timing sensitivity fails.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_third_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GradingPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// The integrator for the `generic_ode` rows, also where compilation proves the model affine in
/// its state: these tables cover the integrator's own handling, which the `matrix_exponential`
/// rows and `validation/generic_ode_affine` cover for the exponential (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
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

fn dose(
    row: usize,
    time: f64,
    administration: DoseAdministration,
    amount: f64,
    duration: Option<f64>,
) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration,
            amount: Some(amount),
            rate: None,
            duration,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observe(row: usize, time: f64) -> EventRecord {
    record(row, time, EventKind::Observation { value: 0.0 })
}

fn subject(records: &[EventRecord]) -> SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn predictions(model: &ExecutableModelPlan, records: &[EventRecord], eta: &[f64]) -> Vec<f64> {
    simulate_subject(model, &subject(records), eta, integrator())
        .unwrap()
        .into_iter()
        .map(|prediction| prediction.prediction)
        .collect()
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn divide(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}

fn add(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}

fn multiply(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

fn param(id: &str, value: f64, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
           "role": "structural"})
}

fn individual_parameter(id: &str, unit: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": unit}, "expression": expression})
}

/// Oral fixture reduced to `eta = [ETA_CL, ETA_V]` (Ka is dropped unless `keep_ka`).
fn base(keep_ka: bool) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    if !keep_ka {
        let scientific = &mut document["scientific_model"];
        scientific["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "Ka");
        scientific["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "Ka_i");
        let group = &mut scientific["random_effects"][0];
        group["effects"].as_array_mut().unwrap().pop();
        group["covariance"].as_array_mut().unwrap().pop();
        for row in group["covariance"].as_array_mut().unwrap() {
            row.as_array_mut().unwrap().pop();
        }
    }
    document
}

fn push_parameters(document: &mut Value, params: Vec<Value>, individuals: Vec<Value>) {
    let scientific = &mut document["scientific_model"];
    for parameter in params.into_iter().rev() {
        scientific["parameters"]
            .as_array_mut()
            .unwrap()
            .insert(0, parameter);
    }
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .extend(individuals);
}

/// `F = 1 / (1 + amount / V / C50)`; `lag = LAG0 + LAGC * amount / V`.
fn f_of(amount_expr: Value) -> Value {
    divide(
        constant(1.0),
        add(vec![
            constant(1.0),
            divide(divide(amount_expr, individual("V_i")), fixed("C50")),
        ]),
    )
}

fn lag_of(amount_expr: Value) -> Value {
    add(vec![
        fixed("LAG0"),
        multiply(vec![fixed("LAGC"), divide(amount_expr, individual("V_i"))]),
    ])
}

fn f_and_lag_parameters() -> Vec<Value> {
    vec![
        param("C50", 2.0, "mg/L"),
        param("LAG0", 0.3, "h"),
        param("LAGC", 1.2, "h.L/mg"),
    ]
}

fn dose_values_f_lag() -> Value {
    json!({"bioavailability": {"source": "individual", "id": "F_i"},
           "lag": {"source": "individual", "id": "LAG_i"}})
}

const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;
const C50: f64 = 2.0;
const LAG0: f64 = 0.3;
const LAGC: f64 = 1.2;

type Rhs<'a> = &'a dyn Fn(&[f64], &[f64]) -> Vec<f64>;
type Advance<'a> = &'a dyn Fn(&mut [f64], &[f64], f64, f64);

/// One dose event of the hand-driven oracle.
#[derive(Clone, Copy)]
struct Applied {
    time: f64,
    /// Compartment index that receives `amount` (bolus) or `rate` (infusion start/stop sign).
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    Bolus { into: usize, amount: f64 },
    RateChange { into: usize, delta: f64 },
}

/// Classical RK4 with a small fixed step over `[from, to]` for `dx/dt = rhs(x, rates)`.
fn rk4(x: &mut [f64], rates: &[f64], from: f64, to: f64, rhs: Rhs) {
    let n = ((to - from) / 1e-3).ceil().max(1.0) as usize;
    let h = (to - from) / n as f64;
    for _ in 0..n {
        let k1 = rhs(x, rates);
        let x2: Vec<f64> = x.iter().zip(&k1).map(|(a, k)| a + 0.5 * h * k).collect();
        let k2 = rhs(&x2, rates);
        let x3: Vec<f64> = x.iter().zip(&k2).map(|(a, k)| a + 0.5 * h * k).collect();
        let k3 = rhs(&x3, rates);
        let x4: Vec<f64> = x.iter().zip(&k3).map(|(a, k)| a + h * k).collect();
        let k4 = rhs(&x4, rates);
        for i in 0..x.len() {
            x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
}

/// Drives the oracle through time-sorted `pending` actions and observation times, returning the
/// state at each observation. Actions may be appended by `on_reach` when a nominal dose is
/// reached (so F/lag can read the pre-dose state).
enum Item {
    Observe(f64),
    Nominal(f64, usize),
    Applied(Applied),
}

impl Item {
    fn time(&self) -> f64 {
        match self {
            Item::Observe(t) | Item::Nominal(t, _) => *t,
            Item::Applied(a) => a.time,
        }
    }
}

fn drive(
    n: usize,
    advance: Advance,
    mut items: Vec<Item>,
    mut on_nominal: impl FnMut(usize, f64, &[f64]) -> Vec<Applied>,
) -> Vec<Vec<f64>> {
    let mut x = vec![0.0; n];
    let mut rates = vec![0.0; n];
    let mut now = 0.0;
    let mut out = Vec::new();
    loop {
        items.sort_by(|a, b| a.time().total_cmp(&b.time()));
        if items.is_empty() {
            break;
        }
        let item = items.remove(0);
        if item.time() > now {
            advance(&mut x, &rates, now, item.time());
            now = item.time();
        }
        match item {
            Item::Observe(_) => out.push(x.clone()),
            Item::Nominal(t, index) => {
                for applied in on_nominal(index, t, &x) {
                    items.push(Item::Applied(applied));
                }
            }
            Item::Applied(applied) => match applied.kind {
                Kind::Bolus { into, amount } => x[into] += amount,
                Kind::RateChange { into, delta } => rates[into] += delta,
            },
        }
    }
    out
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= tolerance * (1.0 + e.abs()),
            "got {a}, expected {e}"
        );
    }
}

// ------------------------------------------------------------------------- evidence output

/// Observation times that never coincide with an integer dose time: 0.1, 0.35, ... 23.85.
fn dense_grid() -> Vec<f64> {
    (0..96).map(|k| 0.1 + 0.25 * k as f64).collect()
}

fn evidence_dir() -> Option<std::path::PathBuf> {
    std::env::var("MANTRA_STATE_DEPENDENT_TABLE_DIR")
        .ok()
        .map(std::path::PathBuf::from)
}

/// Automatic-versus-finite-difference deviation of the first-order eta sensitivities of every
/// prediction, one entry per eta. Only computed when evidence output is requested.
fn eta_deviation(
    plan: &ExecutableModelPlan,
    records: &[EventRecord],
    eta: &[f64],
    step: f64,
) -> Vec<Value> {
    if evidence_dir().is_none() {
        return Vec::new();
    }
    let sens =
        simulate_subject_with_sensitivities(plan, &subject(records), eta, integrator()).unwrap();
    (0..eta.len())
        .map(|index| {
            let mut up = eta.to_vec();
            up[index] += step;
            let mut down = eta.to_vec();
            down[index] -= step;
            let (up, down) = (
                predictions(plan, records, &up),
                predictions(plan, records, &down),
            );
            let (mut max_abs, mut scale) = (0.0_f64, 0.0_f64);
            for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
                let fd = (u - d) / (2.0 * step);
                max_abs = max_abs.max((row.eta_derivatives[index] - fd).abs());
                scale = scale.max(fd.abs());
            }
            json!({"label": format!("d prediction / d eta_{}", index + 1),
                   "max_abs_deviation": max_abs, "max_abs_derivative": scale,
                   "finite_difference_step": step, "points": sens.len()})
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn write_evidence(
    name: &str,
    kernel: &str,
    description: &str,
    tolerance: f64,
    dose_times: &[f64],
    times: &[f64],
    actual: &[f64],
    expected: &[f64],
    sensitivities: Vec<Value>,
    resolved: Vec<Value>,
    control: Option<(&str, Vec<f64>)>,
) {
    let Some(directory) = evidence_dir() else {
        return;
    };
    let report = json!({
        "name": name, "kernel": kernel, "description": description, "tolerance": tolerance,
        "dose_times": dose_times, "times": times, "engine": actual, "oracle": expected,
        "sensitivities": sensitivities, "resolved_doses": resolved,
        "control_label": control.as_ref().map(|(label, _)| *label),
        "control": control.map(|(_, values)| values),
    });
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join(format!("{name}.json")),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
}

// ---------------------------------------------------------------- one-compartment, infusion

fn infusion_document(duration_from_state: bool) -> Value {
    let mut document = base(false);
    document["scientific_model"]["components"][0]["administration"] = json!("infusion");
    document["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("absorption_rate");
    let mut params = f_and_lag_parameters();
    params.push(param("D0", 1.0, "h"));
    params.push(param("DC", 0.5, "h.L/mg"));
    let duration = add(vec![
        fixed("D0"),
        multiply(vec![
            fixed("DC"),
            divide(state("central"), individual("V_i")),
        ]),
    ]);
    let mut individuals = vec![
        individual_parameter("F_i", "1", f_of(state("central"))),
        individual_parameter("LAG_i", "h", lag_of(state("central"))),
    ];
    let mut dose_values = dose_values_f_lag();
    if duration_from_state {
        individuals.push(individual_parameter("DUR_i", "h", duration));
        dose_values["duration"] = json!({"source": "individual", "id": "DUR_i"});
    }
    push_parameters(&mut document, params, individuals);
    document["scientific_model"]["dose_values"] = dose_values;
    document
}

fn iv_infusion_oracle(records: &[(f64, f64)], observe_at: &[f64]) -> Vec<f64> {
    let k = CL / V;
    let rhs = move |x: &[f64], rates: &[f64]| vec![-k * x[0] + rates[0]];
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _)) in records.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let doses: Vec<(f64, f64)> = records.to_vec();
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    drive(1, &advance, items, move |index, t, x| {
        let amount = doses[index].1;
        let f = 1.0 / (1.0 + x[0] / V / C50);
        let lag = LAG0 + LAGC * x[0] / V;
        let duration = 1.0 + 0.5 * x[0] / V;
        let rate = amount / duration * f;
        vec![
            Applied {
                time: t + lag,
                kind: Kind::RateChange {
                    into: 0,
                    delta: rate,
                },
            },
            Applied {
                time: t + lag + duration,
                kind: Kind::RateChange {
                    into: 0,
                    delta: -rate,
                },
            },
        ]
    })
    .into_iter()
    .map(|x| x[0] / V)
    .collect()
}

#[test]
fn iv_infusion_with_state_dependent_f_lag_and_duration_matches_rk4() {
    let plan = compile(&infusion_document(true)).unwrap();
    let schedule = [(0.0, 100.0), (7.0, 80.0), (14.0, 120.0)];
    let observe_at = dense_grid();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| dose(row, *time, DoseAdministration::Iv, *amount, None))
        .collect();
    // Duration is model-sourced, so the record carries neither rate nor duration and the finite
    // dose is recognised from the model's `duration` source.
    let _ = &mut records;
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let actual = predictions(&plan, &records, &[0.0, 0.0]);
    let expected = iv_infusion_oracle(&schedule, &observe_at);
    assert_close(&actual, &expected, 1e-8);
    write_evidence(
        "iv_infusion",
        "one_compartment_linear (IV infusion)",
        "bioavailability, lag and infusion duration all read the pre-dose central amount",
        1e-8,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(&plan, &records, &[0.1, -0.15], 1e-6),
        Vec::new(),
        None,
    );
}

#[test]
fn infusion_timing_sensitivities_match_finite_differences() {
    let plan = compile(&infusion_document(true)).unwrap();
    let schedule = [(0.0, 100.0), (7.0, 80.0)];
    let observe_at = [0.5, 3.0, 7.2, 9.0, 20.0];
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| dose(row, *time, DoseAdministration::Iv, *amount, None))
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let eta = [0.1, -0.15];
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    for index in 0..eta.len() {
        let h = 1e-6;
        let mut up = eta;
        up[index] += h;
        let mut down = eta;
        down[index] -= h;
        let (up, down) = (
            predictions(&plan, &records, &up),
            predictions(&plan, &records, &down),
        );
        for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
            let fd = (u - d) / (2.0 * h);
            let actual = row.eta_derivatives[index];
            assert!(
                (actual - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "eta[{index}]: got {actual}, finite difference {fd}"
            );
        }
    }
}

// -------------------------------------------------------------------------- mammillary

fn mammillary_document() -> Value {
    let mut document = base(true);
    document["scientific_model"]["components"][0] = json!({
        "kind": "mammillary_linear", "id": "PK",
        "dosing": {"mode": "depot", "depots": [
            {"rate_constant": "Ka_i", "dosing": "bolus"}]},
        "central_clearance": "CL_i", "central_volume": "V_i",
        "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}]
    });
    // F reads central + depot amounts; lag reads the depot amount.
    let total = add(vec![state("central"), state("depot_1")]);
    let mut params = f_and_lag_parameters();
    params.push(param("Q", 3.0, "L/h"));
    params.push(param("V2", 15.0, "L"));
    push_parameters(
        &mut document,
        params,
        vec![
            individual_parameter("Q_i", "L/h", fixed("Q")),
            individual_parameter("V2_i", "L", fixed("V2")),
            individual_parameter("F_i", "1", f_of(total)),
            individual_parameter("LAG_i", "h", lag_of(state("depot_1"))),
        ],
    );
    document["scientific_model"]["dose_values"] = dose_values_f_lag();
    document
}

#[test]
fn mammillary_depot_reads_central_and_depot_amounts_like_rk4() {
    let plan = compile(&mammillary_document()).unwrap();
    let (q, v2) = (3.0, 15.0);
    // x = [central, peripheral_1, depot_1]
    let rhs = move |x: &[f64], _rates: &[f64]| {
        vec![
            -(CL / V + q / V) * x[0] + q / v2 * x[1] + KA * x[2],
            q / V * x[0] - q / v2 * x[1],
            -KA * x[2],
        ]
    };
    let schedule = [(0.0, 100.0), (6.0, 100.0), (12.0, 60.0)];
    let observe_at = dense_grid();
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _)) in schedule.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let amounts: Vec<f64> = schedule.iter().map(|(_, a)| *a).collect();
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    let states = drive(3, &advance, items, move |index, t, x| {
        let f = 1.0 / (1.0 + (x[0] + x[2]) / V / C50);
        let lag = LAG0 + LAGC * x[2] / V;
        vec![Applied {
            time: t + lag,
            kind: Kind::Bolus {
                into: 2,
                amount: amounts[index] * f,
            },
        }]
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0] / V).collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| {
            dose(row, *time, DoseAdministration::Extravascular, *amount, None)
        })
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let actual = predictions(&plan, &records, &[0.0, 0.0, 0.0]);
    assert_close(&actual, &expected, 1e-8);
    write_evidence(
        "mammillary_depot",
        "mammillary_linear (depot dosing, one peripheral)",
        "bioavailability reads central + depot amounts; lag reads the depot amount",
        1e-8,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(&plan, &records, &[0.1, -0.1, 0.05], 1e-6),
        Vec::new(),
        None,
    );

    // Sensitivities through the state-dependent timing and magnitude.
    let eta = [0.1, -0.1, 0.05];
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    for index in 0..eta.len() {
        let h = 1e-6;
        let mut up = eta;
        up[index] += h;
        let mut down = eta;
        down[index] -= h;
        let (up, down) = (
            predictions(&plan, &records, &up),
            predictions(&plan, &records, &down),
        );
        for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
            let fd = (u - d) / (2.0 * h);
            assert!(
                (row.eta_derivatives[index] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "mammillary eta[{index}]: got {}, finite difference {fd}",
                row.eta_derivatives[index]
            );
        }
    }
}

// -------------------------------------------------------------- Michaelis-Menten / zero-order

fn nonlinear_document(kind: &str) -> Value {
    let fixture: &[u8] = if kind == "zero_order" {
        include_bytes!(
            "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
        )
    } else {
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json")
    };
    let mut document: Value = serde_json::from_slice(fixture).unwrap();
    let scientific = &mut document["scientific_model"];
    for (id, value, unit) in [
        ("C50", C50, "mg/L"),
        ("LAG0", LAG0, "h"),
        ("LAGC", LAGC, "h.L/mg"),
    ] {
        scientific["parameters"]
            .as_array_mut()
            .unwrap()
            .push(param(id, value, unit));
    }
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .extend([
            individual_parameter("F_i", "1", f_of(state("central"))),
            individual_parameter("LAG_i", "h", lag_of(state("central"))),
        ]);
    scientific["dose_values"] = dose_values_f_lag();
    document
}

fn parameter_value(document: &Value, id: &str) -> f64 {
    document["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

/// Independent advance of the nonlinear kernels: RK4 for Michaelis-Menten, the exact linear
/// depletion with a clamp for zero-order elimination (RK4 would smear the kink).
fn nonlinear_advance(
    kind: &'static str,
    vmax: f64,
    km: f64,
    k0: f64,
) -> impl Fn(&mut [f64], &[f64], f64, f64) {
    move |x: &mut [f64], rates: &[f64], from: f64, to: f64| {
        if kind == "zero_order" {
            x[0] = (x[0] - k0 * (to - from)).max(0.0);
        } else {
            rk4(x, rates, from, to, &|x: &[f64], _: &[f64]| {
                vec![-vmax * x[0] / (km + x[0])]
            });
        }
    }
}

fn nonlinear_case(kind: &'static str) {
    let document = nonlinear_document(kind);
    let plan = compile(&document).unwrap();
    let v = parameter_value(&document, "V");
    let (vmax, km, k0) = if kind == "zero_order" {
        (0.0, 0.0, parameter_value(&document, "K0"))
    } else {
        (
            parameter_value(&document, "VMAX"),
            parameter_value(&document, "KM"),
            0.0,
        )
    };
    let advance = nonlinear_advance(kind, vmax, km, k0);
    let schedule = [(0.0, 100.0), (5.0, 100.0), (9.0, 80.0)];
    let observe_at = dense_grid();
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _)) in schedule.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let amounts: Vec<f64> = schedule.iter().map(|(_, a)| *a).collect();
    let states = drive(1, &advance, items, move |index, t, x| {
        let f = 1.0 / (1.0 + x[0] / v / C50);
        let lag = LAG0 + LAGC * x[0] / v;
        vec![Applied {
            time: t + lag,
            kind: Kind::Bolus {
                into: 0,
                amount: amounts[index] * f,
            },
        }]
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0] / v).collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| dose(row, *time, DoseAdministration::Iv, *amount, None))
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let eta_dimension = plan.eta_ids.len();
    let eta = vec![0.0; eta_dimension];
    let actual = predictions(&plan, &records, &eta);
    assert_close(&actual, &expected, 1e-7);
    write_evidence(
        kind,
        if kind == "zero_order" {
            "one_compartment_zero_order_elimination"
        } else {
            "one_compartment_michaelis_menten"
        },
        "bioavailability and lag both read the pre-dose central amount",
        1e-7,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(
            &plan,
            &records,
            &(0..eta_dimension)
                .map(|i| 0.05 * (i as f64 + 1.0))
                .collect::<Vec<_>>(),
            1e-6,
        ),
        Vec::new(),
        None,
    );

    // First-order sensitivity through state-dependent timing agrees with finite differences.
    let eta: Vec<f64> = (0..eta_dimension)
        .map(|i| 0.05 * (i as f64 + 1.0))
        .collect();
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    for index in 0..eta_dimension {
        let h = 1e-6;
        let mut up = eta.clone();
        up[index] += h;
        let mut down = eta.clone();
        down[index] -= h;
        let (up, down) = (
            predictions(&plan, &records, &up),
            predictions(&plan, &records, &down),
        );
        for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
            let fd = (u - d) / (2.0 * h);
            assert!(
                (row.eta_derivatives[index] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "{kind} eta[{index}]: got {}, finite difference {fd}",
                row.eta_derivatives[index]
            );
        }
    }
}

#[test]
fn michaelis_menten_state_dependent_doses_match_rk4() {
    nonlinear_case("michaelis_menten");
}

#[test]
fn zero_order_elimination_state_dependent_doses_match_rk4() {
    nonlinear_case("zero_order");
}

// ------------------------------------------------------------- higher-order derivative path

#[test]
fn third_order_path_agrees_with_first_order_through_dual_timing() {
    let mut document = base(false);
    push_parameters(
        &mut document,
        f_and_lag_parameters(),
        vec![
            individual_parameter("F_i", "1", f_of(state("central"))),
            individual_parameter("LAG_i", "h", lag_of(state("central"))),
        ],
    );
    document["scientific_model"]["components"][0]["administration"] = json!("iv_bolus");
    document["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("absorption_rate");
    document["scientific_model"]["dose_values"] = dose_values_f_lag();
    let plan = compile(&document).unwrap();
    let records = vec![
        dose(0, 0.0, DoseAdministration::Iv, 100.0, None),
        observe(1, 2.0),
        dose(2, 6.0, DoseAdministration::Iv, 100.0, None),
        observe(3, 6.3),
        observe(4, 12.0),
    ];
    let eta = [0.1, -0.1];
    let first =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    let third = simulate_subject_with_joint_third_order_sensitivities(
        &plan,
        &subject(&records),
        &eta,
        GradingPolicy::Dense,
        integrator(),
    )
    .unwrap();
    let p = plan.fixed_parameter_ids.len();
    for (a, b) in first.iter().zip(&third) {
        assert!((a.prediction.prediction - b.prediction.prediction).abs() < 1e-12);
        for (i, value) in a.fixed_log_derivatives.iter().enumerate() {
            assert!((value - b.dual.d1[i]).abs() < 1e-9, "fixed d1[{i}]");
        }
        for (i, value) in a.eta_derivatives.iter().enumerate() {
            assert!((value - b.dual.d1[p + i]).abs() < 1e-9, "eta d1[{i}]");
        }
    }
}

// ------------------------------------------------------------------ matrix exponential

#[test]
fn matrix_exponential_bolus_and_infusion_doses_match_rk4() {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/two_compartment_matrix_exponential.model.json"
    ))
    .unwrap();
    let scientific = &mut document["scientific_model"];
    for (id, value, unit) in [
        ("C50", 40.0, "mg"),
        ("LAG0", LAG0, "h"),
        ("LAGC", 0.01, "h/mg"),
    ] {
        scientific["parameters"]
            .as_array_mut()
            .unwrap()
            .push(param(id, value, unit));
    }
    // Bioavailability and lag both read the pre-dose *central amount*; duration is fixed data
    // supplied per dose so the same model exercises bolus (no duration) and infusion.
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .extend([
            individual_parameter(
                "F_i",
                "1",
                divide(
                    constant(1.0),
                    add(vec![constant(1.0), divide(state("Central"), fixed("C50"))]),
                ),
            ),
            individual_parameter(
                "LAG_i",
                "h",
                add(vec![
                    fixed("LAG0"),
                    multiply(vec![fixed("LAGC"), state("Peripheral")]),
                ]),
            ),
        ]);
    scientific["dose_values"] = dose_values_f_lag();
    let plan = compile(&document).unwrap();

    let (cl, v1, q, v2) = (4.0, 20.0, 8.0, 40.0);
    let rhs = move |x: &[f64], rates: &[f64]| {
        vec![
            -(cl / v1 + q / v1) * x[0] + q / v2 * x[1] + rates[0],
            q / v1 * x[0] - q / v2 * x[1],
        ]
    };
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    // (nominal time, amount, infusion duration)
    let schedule = [
        (0.0, 100.0, None),
        (6.0, 100.0, Some(2.0)),
        (14.0, 90.0, None),
    ];
    let observe_at = dense_grid();
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _, _)) in schedule.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let doses = schedule;
    let states = drive(2, &advance, items, move |index, t, x| {
        let (_, amount, duration) = doses[index];
        let f = 1.0 / (1.0 + x[0] / 40.0);
        let lag = LAG0 + 0.01 * x[1];
        match duration {
            None => vec![Applied {
                time: t + lag,
                kind: Kind::Bolus {
                    into: 0,
                    amount: amount * f,
                },
            }],
            Some(duration) => {
                let rate = amount / duration * f;
                vec![
                    Applied {
                        time: t + lag,
                        kind: Kind::RateChange {
                            into: 0,
                            delta: rate,
                        },
                    },
                    Applied {
                        time: t + lag + duration,
                        kind: Kind::RateChange {
                            into: 0,
                            delta: -rate,
                        },
                    },
                ]
            }
        }
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0]).collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount, duration))| {
            dose(row, *time, DoseAdministration::Iv, *amount, *duration)
        })
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let actual = predictions(&plan, &records, &[0.0]);
    assert_close(&actual, &expected, 1e-8);
    write_evidence(
        "matrix_exponential",
        "matrix_exponential (two compartments; bolus and infusion doses)",
        "bioavailability reads the central amount; lag reads the peripheral amount",
        1e-8,
        &schedule.map(|(t, _, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(&plan, &records, &[0.2], 1e-6),
        Vec::new(),
        None,
    );

    let eta = [0.2];
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    let h = 1e-6;
    let (up, down) = (
        predictions(&plan, &records, &[eta[0] + h]),
        predictions(&plan, &records, &[eta[0] - h]),
    );
    for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
        let fd = (u - d) / (2.0 * h);
        assert!(
            (row.eta_derivatives[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "matrix_exponential eta: got {}, finite difference {fd}",
            row.eta_derivatives[0]
        );
    }
}

#[test]
fn absorption_kernels_reject_dose_values_at_compile_time() {
    // mammillary absorption dosing owns these slots itself.
    let mut absorption: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/mammillary_k0ka.model.json"
    ))
    .unwrap();
    absorption["scientific_model"]["dose_values"] =
        json!({"bioavailability": {"source": "literal", "value": 0.8}});
    let error = compile(&absorption).unwrap_err();
    assert!(error.contains("own absorption model"), "{error}");
}

// ----------------------------------------------------------------------------- generic_ode

fn ode_document() -> Value {
    let mut document = base(false);
    let scientific = &mut document["scientific_model"];
    scientific["components"][0] = json!({
        "kind": "generic_ode", "id": "PK", "compartments": ["central"],
        "derivatives": [{"op": "negate", "arg": divide(
            multiply(vec![individual("CL_i"), state("central")]), individual("V_i"))}],
        "dosing": {"mode": "direct", "dose_compartment": "central"}
    });
    scientific["endpoints"][0]["prediction"] = json!({"compartment": {"id": "central"}});
    push_parameters(
        &mut document,
        vec![param("C50", C50, "mg/L")],
        vec![individual_parameter("F_i", "1", f_of(state("central")))],
    );
    document["scientific_model"]["dose_values"] =
        json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    document
}

#[test]
fn generic_ode_bolus_magnitude_reads_the_pre_dose_state_at_every_order() {
    let plan = compile(&ode_document()).unwrap();
    let schedule = [(0.0, 100.0), (6.0, 100.0), (12.0, 80.0)];
    let observe_at = dense_grid();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| dose(row, *time, DoseAdministration::Iv, *amount, None))
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    // Closed-form oracle (amount, eta = 0).
    let k = CL / V;
    let mut amount = 0.0_f64;
    let mut now = 0.0;
    let mut expected = Vec::new();
    for (time, dose_amount) in schedule {
        amount *= math::exp(-k * (time - now));
        now = time;
        amount += dose_amount / (1.0 + amount / V / C50);
        // observations before the next dose
        let next = schedule
            .iter()
            .map(|(t, _)| *t)
            .find(|t| *t > time)
            .unwrap_or(f64::INFINITY);
        for obs in observe_at.iter().filter(|o| **o > time && **o < next) {
            expected.push(amount * math::exp(-k * (obs - time)));
        }
    }
    let eta = [0.0, 0.0];
    let actual = predictions(&plan, &records, &eta);
    assert_close(&actual, &expected, 1e-5);
    write_evidence(
        "generic_ode",
        "generic_ode (diffsol BDF; bolus magnitude)",
        "bioavailability reads the pre-dose central amount (amounts, not concentrations)",
        1e-5,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(&plan, &records, &[0.1, -0.1], 1e-4),
        Vec::new(),
        None,
    );

    // First-order sensitivities agree with finite differences of the value path.
    let eta = [0.1, -0.1];
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    for index in 0..eta.len() {
        let h = 1e-4;
        let mut up = eta;
        up[index] += h;
        let mut down = eta;
        down[index] -= h;
        let (up, down) = (
            predictions(&plan, &records, &up),
            predictions(&plan, &records, &down),
        );
        for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
            let fd = (u - d) / (2.0 * h);
            assert!(
                (row.eta_derivatives[index] - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                "generic_ode eta[{index}]: got {}, finite difference {fd}",
                row.eta_derivatives[index]
            );
        }
    }

    // Second- and third-order paths agree with the first-order gradient.
    let second = mantra_engine::simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject(&records),
        &eta,
        integrator(),
    )
    .unwrap();
    for (a, b) in second.iter().zip(&sens) {
        for (x, y) in a.eta_gradient.iter().zip(&b.eta_derivatives) {
            assert!(
                (x - y).abs() < 1e-4 * (1.0 + y.abs()),
                "second-order gradient {x} vs {y}"
            );
        }
    }
    let third = simulate_subject_with_joint_third_order_sensitivities(
        &plan,
        &subject(&records),
        &eta,
        GradingPolicy::Dense,
        integrator(),
    )
    .unwrap();
    let p = plan.fixed_parameter_ids.len();
    for (a, b) in sens.iter().zip(&third) {
        for (i, value) in a.eta_derivatives.iter().enumerate() {
            assert!(
                (value - b.dual.d1[p + i]).abs() < 1e-4 * (1.0 + value.abs()),
                "third-order d1 vs first-order"
            );
        }
    }
}

#[test]
fn generic_ode_takes_model_sourced_infusion_terms() {
    let mut document = ode_document();
    // A lag is supported since issue #303, Stage 5, and a model-sourced infusion duration or rate
    // since issue #326: the infusion enters through the dose input slots.
    document["scientific_model"]["dose_values"]["duration"] =
        json!({"source": "literal", "value": 0.5});
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(plan.model.has_dose_inputs());
}

// ------------------------------------------------------- per-depot event-scoped dose fraction

/// Two parallel first-order depots; the split of every dose between them depends on how much of
/// the earlier doses is still in depot 1 (`FR2` is `1 - FR1`, so it is event-scoped through the
/// `individual` link).
fn depot_fraction_document() -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/mammillary_multi_depot_absorption.model.json"
    ))
    .unwrap();
    let scientific = &mut document["scientific_model"];
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .push(param("D50", 30.0, "mg"));
    for parameter in scientific["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "FR1_i" {
            parameter["expression"] = divide(
                constant(0.5),
                add(vec![constant(1.0), divide(state("depot_1"), fixed("D50"))]),
            );
        }
        if parameter["id"] == "FR2_i" {
            parameter["expression"] = json!({"op": "subtract", "left": constant(1.0),
                                             "right": individual("FR1_i")});
        }
    }
    document
}

#[test]
fn depot_dose_fractions_can_read_the_amounts_still_in_other_compartments() {
    let document = depot_fraction_document();
    let plan = compile(&document).unwrap();
    let (cl, v) = (
        parameter_value(&document, "CL"),
        parameter_value(&document, "V"),
    );
    let (ka1, ka2) = (
        parameter_value(&document, "KA1"),
        parameter_value(&document, "KA2"),
    );
    // x = [central, depot_1, depot_2]
    let rhs = move |x: &[f64], _: &[f64]| {
        vec![
            -cl / v * x[0] + ka1 * x[1] + ka2 * x[2],
            -ka1 * x[1],
            -ka2 * x[2],
        ]
    };
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    let schedule = [(0.0, 100.0), (2.0, 100.0), (5.0, 100.0)];
    let observe_at = dense_grid();
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _)) in schedule.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let amounts: Vec<f64> = schedule.iter().map(|(_, a)| *a).collect();
    let resolved = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Value>::new()));
    let log = resolved.clone();
    let states = drive(3, &advance, items, move |index, t, x| {
        let f1 = 0.5 / (1.0 + x[1] / 30.0);
        let f2 = 1.0 - f1;
        log.borrow_mut()
            .push(json!({"time": t, "pre_dose_depot_1_mg": x[1],
                                     "fraction_depot_1": f1, "fraction_depot_2": f2}));
        vec![
            Applied {
                time: t,
                kind: Kind::Bolus {
                    into: 1,
                    amount: amounts[index] * f1,
                },
            },
            Applied {
                time: t,
                kind: Kind::Bolus {
                    into: 2,
                    amount: amounts[index] * f2,
                },
            },
        ]
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0] / v).collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| {
            dose(row, *time, DoseAdministration::Extravascular, *amount, None)
        })
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let actual = predictions(&plan, &records, &[0.0]);
    assert_close(&actual, &expected, 1e-8);

    // The split really is state-dependent: a static-fraction model gives a different answer.
    let mut fixed_split = document.clone();
    for parameter in fixed_split["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "FR1_i" {
            parameter["expression"] = constant(0.5);
        }
        if parameter["id"] == "FR2_i" {
            parameter["expression"] = constant(0.5);
        }
    }
    fixed_split["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "D50");
    let static_plan = compile(&fixed_split).unwrap();
    let static_prediction = predictions(&static_plan, &records, &[0.0]);
    let control_gap = static_prediction
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        control_gap > 1e-3,
        "the state-dependent split must differ from a fixed 50/50 split"
    );

    // Sensitivities through the state-dependent split.
    let eta = [0.2];
    let sens =
        simulate_subject_with_sensitivities(&plan, &subject(&records), &eta, integrator()).unwrap();
    let h = 1e-6;
    let (up, down) = (
        predictions(&plan, &records, &[eta[0] + h]),
        predictions(&plan, &records, &[eta[0] - h]),
    );
    let mut eta_dev = (0.0_f64, 0.0_f64);
    for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
        let fd = (u - d) / (2.0 * h);
        assert!(
            (row.eta_derivatives[0] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "depot fraction eta: got {}, finite difference {fd}",
            row.eta_derivatives[0]
        );
        eta_dev = (
            eta_dev.0.max((row.eta_derivatives[0] - fd).abs()),
            eta_dev.1.max(fd.abs()),
        );
    }
    // Fixed-effect sensitivity to D50 (log coordinate) through the split.
    let coordinate = plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "D50")
        .unwrap();
    let with_d50 = |log_d50: f64| {
        let mut moved = document.clone();
        for parameter in moved["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
        {
            if parameter["id"] == "D50" {
                parameter["value"] = json!(math::exp(log_d50));
            }
        }
        predictions(&compile(&moved).unwrap(), &records, &[eta[0]])
    };
    let (up, down) = (
        with_d50(math::ln(30.0_f64) + h),
        with_d50(math::ln(30.0_f64) - h),
    );
    let mut d50_dev = (0.0_f64, 0.0_f64);
    for (row, (u, d)) in sens.iter().zip(up.iter().zip(&down)) {
        let fd = (u - d) / (2.0 * h);
        assert!(
            (row.fixed_log_derivatives[coordinate] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "log D50: got {}, finite difference {fd}",
            row.fixed_log_derivatives[coordinate]
        );
        d50_dev = (
            d50_dev
                .0
                .max((row.fixed_log_derivatives[coordinate] - fd).abs()),
            d50_dev.1.max(fd.abs()),
        );
    }
    write_evidence(
        "depot_dose_fraction",
        "mammillary_linear (two parallel depots, event-scoped dose fractions)",
        "the split of every dose between the depots depends on the amount still in depot 1",
        1e-8,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        if evidence_dir().is_some() {
            vec![
                json!({"label": "d prediction / d eta_1", "max_abs_deviation": eta_dev.0,
                       "max_abs_derivative": eta_dev.1, "finite_difference_step": h,
                       "points": sens.len()}),
                json!({"label": "d prediction / d log D50", "max_abs_deviation": d50_dev.0,
                       "max_abs_derivative": d50_dev.1, "finite_difference_step": h,
                       "points": sens.len()}),
            ]
        } else {
            Vec::new()
        },
        resolved.borrow().clone(),
        Some(("fixed 50/50 split (control)", static_prediction)),
    );
}

#[test]
fn an_event_scoped_depot_fraction_is_still_rejected_where_it_is_read_continuously() {
    let mut document = depot_fraction_document();
    // A depot rate constant is read continuously, so it may not depend on the state.
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "KA1_i" {
            parameter["expression"] = multiply(vec![fixed("KA1"), individual("FR1_i")]);
        }
    }
    let error = compile(&document).unwrap_err();
    assert!(
        error.contains("event-scoped") && error.contains("depot"),
        "{error}"
    );
}

/// A zero-order depot whose dose fraction reads the amount still in depot 1: the fraction is fixed
/// at the nominal dose time and must be the same at the infusion's start and stop, or the forcing
/// rate would not return to zero.
#[test]
fn zero_order_depot_fraction_is_shared_by_infusion_start_and_stop() {
    let mut document = depot_fraction_document();
    let scientific = &mut document["scientific_model"];
    scientific["components"][0]["dosing"] = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA1_i", "dosing": "bolus", "dose_fraction": "FR1_i"},
        {"rate_constant": "KA2_i", "dosing": "zero_order", "dose_fraction": "FR2_i"}]});
    for parameter in scientific["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "FR1_i" {
            parameter["expression"] = constant(1.0);
        }
        if parameter["id"] == "FR2_i" {
            parameter["expression"] = divide(
                constant(1.0),
                add(vec![constant(1.0), divide(state("depot_1"), fixed("D50"))]),
            );
        }
    }
    let plan = compile(&document).unwrap();
    let (cl, v) = (
        parameter_value(&document, "CL"),
        parameter_value(&document, "V"),
    );
    let (ka1, ka2) = (
        parameter_value(&document, "KA1"),
        parameter_value(&document, "KA2"),
    );
    let rhs = move |x: &[f64], rates: &[f64]| {
        vec![
            -cl / v * x[0] + ka1 * x[1] + ka2 * x[2],
            -ka1 * x[1],
            -ka2 * x[2] + rates[2],
        ]
    };
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    // (time, amount, duration): bolus doses have no duration, finite doses run through depot 2.
    let schedule: [(f64, f64, Option<f64>); 4] = [
        (0.0, 100.0, None),
        (1.0, 60.0, Some(2.0)),
        (4.0, 80.0, None),
        (6.0, 60.0, Some(2.0)),
    ];
    let observe_at = dense_grid();
    let mut items: Vec<Item> = observe_at.iter().map(|t| Item::Observe(*t)).collect();
    for (index, (time, _, _)) in schedule.iter().enumerate() {
        items.push(Item::Nominal(*time, index));
    }
    let doses = schedule;
    let states = drive(3, &advance, items, move |index, t, x| {
        let (_, amount, duration) = doses[index];
        match duration {
            None => vec![Applied {
                time: t,
                kind: Kind::Bolus { into: 1, amount },
            }],
            Some(duration) => {
                let f2 = 1.0 / (1.0 + x[1] / 30.0);
                let rate = amount / duration * f2;
                vec![
                    Applied {
                        time: t,
                        kind: Kind::RateChange {
                            into: 2,
                            delta: rate,
                        },
                    },
                    Applied {
                        time: t + duration,
                        kind: Kind::RateChange {
                            into: 2,
                            delta: -rate,
                        },
                    },
                ]
            }
        }
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0] / v).collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount, duration))| {
            dose(
                row,
                *time,
                DoseAdministration::Extravascular,
                *amount,
                *duration,
            )
        })
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    assert_close(&predictions(&plan, &records, &[0.0]), &expected, 1e-8);
}

// ---------------------------------------------------------- one-compartment bolus, evidence

/// IV bolus with state-dependent bioavailability and lag, against the RK4 oracle, with the
/// resolved per-dose values and a naive control (F = 1, lag = 0) for the evidence figure.
#[test]
fn one_compartment_bolus_with_state_dependent_f_and_lag_matches_rk4() {
    let mut document = base(false);
    let component = &mut document["scientific_model"]["components"][0];
    component["administration"] = json!("iv_bolus");
    component.as_object_mut().unwrap().remove("absorption_rate");
    push_parameters(
        &mut document,
        f_and_lag_parameters(),
        vec![
            individual_parameter("F_i", "1", f_of(state("central"))),
            individual_parameter("LAG_i", "h", lag_of(state("central"))),
        ],
    );
    document["scientific_model"]["dose_values"] = dose_values_f_lag();
    let plan = compile(&document).unwrap();
    let k = CL / V;
    let rhs = move |x: &[f64], _: &[f64]| vec![-k * x[0]];
    let advance =
        move |x: &mut [f64], rates: &[f64], from: f64, to: f64| rk4(x, rates, from, to, &rhs);
    let schedule = [(0.0, 100.0), (5.0, 100.0), (10.0, 100.0), (15.0, 100.0)];
    let observe_at = dense_grid();
    let items = |grid: &[f64]| -> Vec<Item> {
        let mut items: Vec<Item> = grid.iter().map(|t| Item::Observe(*t)).collect();
        for (index, (time, _)) in schedule.iter().enumerate() {
            items.push(Item::Nominal(*time, index));
        }
        items
    };
    let amounts: Vec<f64> = schedule.iter().map(|(_, a)| *a).collect();
    let resolved = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Value>::new()));
    let log = resolved.clone();
    let states = drive(1, &advance, items(&observe_at), {
        let amounts = amounts.clone();
        move |index, t, x| {
            let f = 1.0 / (1.0 + x[0] / V / C50);
            let lag = LAG0 + LAGC * x[0] / V;
            log.borrow_mut().push(json!({
                "time": t, "pre_dose_concentration_mg_per_l": x[0] / V,
                "bioavailability": f, "lag_h": lag, "applied_at_h": t + lag,
                "absorbed_amount_mg": amounts[index] * f}));
            vec![Applied {
                time: t + lag,
                kind: Kind::Bolus {
                    into: 0,
                    amount: amounts[index] * f,
                },
            }]
        }
    });
    let expected: Vec<f64> = states.iter().map(|x| x[0] / V).collect();
    let naive: Vec<f64> = drive(1, &advance, items(&observe_at), move |index, t, _| {
        vec![Applied {
            time: t,
            kind: Kind::Bolus {
                into: 0,
                amount: amounts[index],
            },
        }]
    })
    .iter()
    .map(|x| x[0] / V)
    .collect();
    let mut records: Vec<EventRecord> = schedule
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| dose(row, *time, DoseAdministration::Iv, *amount, None))
        .collect();
    for (offset, time) in observe_at.iter().enumerate() {
        records.push(observe(schedule.len() + offset, *time));
    }
    let actual = predictions(&plan, &records, &[0.0, 0.0]);
    assert_close(&actual, &expected, 1e-8);
    let gap = naive
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        gap > 0.1,
        "the naive F=1, lag=0 control must be visibly different, gap {gap}"
    );
    write_evidence(
        "one_compartment_bolus",
        "one_compartment_linear (IV bolus)",
        "bioavailability and lag both read the pre-dose central concentration",
        1e-8,
        &schedule.map(|(t, _)| t),
        &observe_at,
        &actual,
        &expected,
        eta_deviation(&plan, &records, &[0.15, -0.2], 1e-6),
        resolved.borrow().clone(),
        Some(("naive control: F = 1, lag = 0", naive)),
    );
}
