//! Issue #99: dose quantities sourced from event-scoped individual parameters.
//!
//! Expected values are closed-form piecewise solutions of the linear one-compartment IV system,
//! derived by hand here rather than through any MANTRA kernel. Each test fails under a plausible
//! wrong implementation: bioavailability read after the dose is added, a value cached from the
//! first dose, a lag evaluated at the shifted rather than the nominal time, or sensitivities that
//! drop the state's or the timing's dependence on the parameters.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const C50: f64 = 2.0;
const LAG0: f64 = 0.5;
const LAGC: f64 = 1.5;

fn base_document() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
}

fn concentration() -> Value {
    json!({"op": "divide",
           "numerator": {"op": "state", "id": "central"},
           "denominator": {"op": "individual", "id": "V_i"}})
}

/// `F = 1 / (1 + C / C50)`, with `C` the pre-dose central concentration.
fn saturating_bioavailability() -> Value {
    json!({"op": "divide",
           "numerator": {"op": "constant", "value": 1.0},
           "denominator": {"op": "add", "args": [
               {"op": "constant", "value": 1.0},
               {"op": "divide", "numerator": concentration(),
                "denominator": {"op": "fixed", "id": "C50"}}]}})
}

/// `lag = LAG0 + LAGC * C`, with `C` the pre-dose central concentration.
fn concentration_lag() -> Value {
    json!({"op": "add", "args": [
        {"op": "fixed", "id": "LAG0"},
        {"op": "multiply", "args": [{"op": "fixed", "id": "LAGC"}, concentration()]}]})
}

struct Spec {
    c50: f64,
    lag0: f64,
    lagc: f64,
    dose_values: Value,
    individuals: Vec<Value>,
}

impl Spec {
    fn bioavailability() -> Self {
        Self {
            c50: C50,
            lag0: LAG0,
            lagc: LAGC,
            dose_values: json!({"bioavailability": {"source": "individual", "id": "F_i"}}),
            individuals: vec![json!({"id": "F_i", "unit": {"symbol": "1"},
                                     "expression": saturating_bioavailability()})],
        }
    }

    fn lag() -> Self {
        Self {
            c50: C50,
            lag0: LAG0,
            lagc: LAGC,
            dose_values: json!({"lag": {"source": "individual", "id": "LAG_i"}}),
            individuals: vec![json!({"id": "LAG_i", "unit": {"symbol": "h"},
                                     "expression": concentration_lag()})],
        }
    }

    fn both() -> Self {
        Self {
            c50: C50,
            lag0: LAG0,
            lagc: LAGC,
            dose_values: json!({
                "bioavailability": {"source": "individual", "id": "F_i"},
                "lag": {"source": "individual", "id": "LAG_i"}}),
            individuals: vec![
                json!({"id": "F_i", "unit": {"symbol": "1"},
                       "expression": saturating_bioavailability()}),
                json!({"id": "LAG_i", "unit": {"symbol": "h"},
                       "expression": concentration_lag()}),
            ],
        }
    }
}

fn document(spec: &Spec) -> Value {
    let mut document = base_document();
    let scientific = &mut document["scientific_model"];
    for (id, value, unit) in [
        ("C50", spec.c50, "mg/L"),
        ("LAG0", spec.lag0, "h"),
        ("LAGC", spec.lagc, "h.L/mg"),
    ] {
        scientific["parameters"].as_array_mut().unwrap().insert(
            3,
            json!({"id": id, "value": value, "unit": {"symbol": unit},
                   "domain": "positive", "role": "structural"}),
        );
    }
    let component = &mut scientific["components"][0];
    component["administration"] = json!("iv_bolus");
    component.as_object_mut().unwrap().remove("absorption_rate");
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
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .extend(spec.individuals.iter().cloned());
    scientific["dose_values"] = spec.dose_values.clone();
    document
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn plan(spec: &Spec) -> ExecutableModelPlan {
    compile(&document(spec)).unwrap()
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

fn dose(row: usize, time: f64, amount: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observe(row: usize, time: f64) -> EventRecord {
    record(row, time, EventKind::Observation { value: 0.0 })
}

/// Doses at 0, 6, 12; observations straddling every dose.
fn schedule() -> Vec<EventRecord> {
    vec![
        dose(0, 0.0, 100.0),
        observe(1, 1.0),
        dose(2, 6.0, 100.0),
        observe(3, 6.25),
        observe(4, 6.75),
        dose(5, 12.0, 100.0),
        observe(6, 12.25),
        observe(7, 24.0),
    ]
}

fn subject(records: &[EventRecord]) -> mantra_data::SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn predictions(model: &ExecutableModelPlan, records: &[EventRecord], eta: &[f64]) -> Vec<f64> {
    simulate_subject(
        model,
        &subject(records),
        eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|prediction| prediction.prediction)
    .collect()
}

/// The pre-dose-state oracle: `amounts` is central *amount* just before the dose.
fn saturating_f(pre_dose_amount: f64, v: f64, c50: f64) -> f64 {
    1.0 / (1.0 + pre_dose_amount / v / c50)
}

#[test]
fn bioavailability_reads_the_pre_dose_amount_at_every_dose() {
    let plan = plan(&Spec::bioavailability());
    let k = CL / V;
    let mut amount = 100.0 * saturating_f(0.0, V, C50);
    let at_1 = amount * math::exp(-k * 1.0_f64);
    amount *= math::exp(-k * 6.0_f64);
    let f2 = saturating_f(amount, V, C50);
    amount += 100.0 * f2;
    let at_625 = amount * math::exp(-k * 0.25_f64);
    let at_675 = amount * math::exp(-k * 0.75_f64);
    amount *= math::exp(-k * 6.0_f64);
    let f3 = saturating_f(amount, V, C50);
    amount += 100.0 * f3;
    let at_1225 = amount * math::exp(-k * 0.25_f64);
    let at_24 = amount * math::exp(-k * 12.0_f64);
    let expected = [at_1, at_625, at_675, at_1225, at_24].map(|a| a / V);
    let actual = predictions(&plan, &schedule(), &[0.0, 0.0]);
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
    }
    // Pin that the dependence is real: the second and third doses are visibly attenuated, so a
    // kernel that used F = 1 (or F from the first dose only) is far from the oracle.
    assert!(f2 < 0.85 && f3 < f2 + 0.1 && f3 < 0.85, "f2={f2}, f3={f3}");
}

#[test]
fn lag_is_evaluated_at_the_nominal_time_and_shifts_the_dose() {
    let plan = plan(&Spec::lag());
    let k = CL / V;
    // Dose 1 nominal 0: pre-dose amount 0 -> lag = LAG0, applied at t = 0.5.
    let lag1 = LAG0;
    let obs1 = 100.0 * math::exp(-k * (1.0 - lag1));
    // Just before dose 2's nominal time (t=6).
    let pre2 = 100.0 * math::exp(-k * (6.0 - lag1));
    let lag2 = LAG0 + LAGC * pre2 / V;
    assert!(
        6.0 + lag2 > 6.75,
        "the shifted dose must land after both observations"
    );
    let at_625 = pre2 * math::exp(-k * 0.25);
    let at_675 = pre2 * math::exp(-k * 0.75);
    let applied2 = 6.0 + lag2;
    let pre3_amount = pre2 * math::exp(-k * lag2) + 100.0;
    let pre3 = pre3_amount * math::exp(-k * (12.0 - applied2));
    let lag3 = LAG0 + LAGC * pre3 / V;
    let applied3 = 12.0 + lag3;
    assert!(
        applied3 > 12.25,
        "third dose must land after its observation"
    );
    let at_1225 = pre3 * math::exp(-k * 0.25);
    let at_24 = (pre3 * math::exp(-k * lag3) + 100.0) * math::exp(-k * (24.0 - applied3));
    let expected = [obs1, at_625, at_675, at_1225, at_24].map(|a| a / V);
    let actual = predictions(&plan, &schedule(), &[0.0, 0.0]);
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
    }
}

#[test]
fn bioavailability_and_lag_compose_from_the_same_pre_dose_state() {
    let plan = plan(&Spec::both());
    let k = CL / V;
    let mut amount = 0.0_f64;
    let mut applied = 0.0_f64; // time the state was last brought up to
    let mut expected = Vec::new();
    // Dose 1 (nominal 0)
    let (f, lag) = (saturating_f(amount, V, C50), LAG0 + LAGC * amount / V);
    let mut pending = (lag, 100.0 * f);
    // Walk the event list by hand.
    let step = |amount: f64, from: f64, to: f64| amount * math::exp(-k * (to - from));
    // observe t=1: applies pending dose 1 at 0.5 first
    amount = step(amount, applied, pending.0);
    applied = pending.0;
    amount += pending.1;
    expected.push(step(amount, applied, 1.0));
    // Dose 2 nominal 6
    amount = step(amount, applied, 6.0);
    applied = 6.0;
    let (f, lag) = (saturating_f(amount, V, C50), LAG0 + LAGC * amount / V);
    pending = (6.0 + lag, 100.0 * f);
    // observations at 6.25 and 6.75 precede the applied time (6 + lag > 6.75)
    assert!(pending.0 > 6.75);
    expected.push(step(amount, applied, 6.25));
    expected.push(step(amount, applied, 6.75));
    // Dose 3 nominal 12: pending dose 2 applied first
    amount = step(amount, applied, pending.0);
    applied = pending.0;
    amount += pending.1;
    amount = step(amount, applied, 12.0);
    applied = 12.0;
    let (f3, lag3) = (saturating_f(amount, V, C50), LAG0 + LAGC * amount / V);
    pending = (12.0 + lag3, 100.0 * f3);
    expected.push(step(amount, applied, 12.25));
    amount = step(amount, applied, pending.0);
    applied = pending.0;
    amount += pending.1;
    expected.push(step(amount, applied, 24.0));
    let expected: Vec<f64> = expected.into_iter().map(|a| a / V).collect();
    let actual = predictions(&plan, &schedule(), &[0.0, 0.0]);
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
    }
}

fn finite_difference(f: impl Fn(f64) -> Vec<f64>, at: f64, h: f64) -> Vec<f64> {
    let up = f(at + h);
    let down = f(at - h);
    up.iter()
        .zip(&down)
        .map(|(u, d)| (u - d) / (2.0 * h))
        .collect()
}

/// First-order sensitivities of the closed-loop system agree with central differences of the
/// value path — through the state-dependent factor *and* through the dose timing.
#[test]
fn first_order_sensitivities_match_finite_differences_through_state_and_timing() {
    for spec in [Spec::bioavailability(), Spec::lag(), Spec::both()] {
        let plan = plan(&spec);
        let records = schedule();
        let eta = [0.15, -0.2];
        let sens = simulate_subject_with_sensitivities(
            &plan,
            &subject(&records),
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for (index, _) in eta.iter().enumerate() {
            let fd = finite_difference(
                |x| {
                    let mut moved = eta;
                    moved[index] = x;
                    predictions(&plan, &records, &moved)
                },
                eta[index],
                1e-6,
            );
            for (row, expected) in sens.iter().zip(fd) {
                let actual = row.eta_derivatives[index];
                assert!(
                    (actual - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                    "eta[{index}]: got {actual}, finite difference {expected}"
                );
            }
        }
        // Fixed effects: derivative with respect to log C50, LAG0 and LAGC (whichever matter).
        for (name, pick) in [("C50", 0usize), ("LAG0", 1), ("LAGC", 2)] {
            let coordinate = plan
                .fixed_parameter_ids
                .iter()
                .position(|id| id.0 == name)
                .unwrap();
            let base = [C50, LAG0, LAGC][pick];
            let fd = finite_difference(
                |x| {
                    let mut moved = Spec {
                        c50: spec.c50,
                        lag0: spec.lag0,
                        lagc: spec.lagc,
                        dose_values: spec.dose_values.clone(),
                        individuals: spec.individuals.clone(),
                    };
                    match pick {
                        0 => moved.c50 = math::exp(x),
                        1 => moved.lag0 = math::exp(x),
                        _ => moved.lagc = math::exp(x),
                    }
                    predictions(&compile(&document(&moved)).unwrap(), &records, &eta)
                },
                math::ln(base),
                1e-6,
            );
            for (row, expected) in sens.iter().zip(fd) {
                let actual = row.fixed_log_derivatives[coordinate];
                assert!(
                    (actual - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                    "log {name}: got {actual}, finite difference {expected}"
                );
            }
        }
    }
}

#[test]
fn second_order_sensitivities_match_finite_differences_of_the_gradient() {
    let plan = plan(&Spec::both());
    let records = schedule();
    let population = subject(&records);
    let eta = [0.1, -0.1];
    let second = simulate_subject_with_second_order_sensitivities(
        &plan,
        &population,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let gradient = |eta: &[f64]| {
        simulate_subject_with_sensitivities(
            &plan,
            &population,
            eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
    };
    let base = gradient(&eta);
    for (row, base_row) in second.iter().zip(&base) {
        for (a, b) in row.eta_gradient.iter().zip(&base_row.eta_derivatives) {
            assert!(
                (a - b).abs() < 1e-12,
                "second-order gradient {a} != first-order {b}"
            );
        }
    }
    for j in 0..eta.len() {
        let h = 1e-5;
        let mut up = eta;
        up[j] += h;
        let mut down = eta;
        down[j] -= h;
        let (up, down) = (gradient(&up), gradient(&down));
        for (row_index, row) in second.iter().enumerate() {
            for i in 0..eta.len() {
                let fd = (up[row_index].eta_derivatives[i] - down[row_index].eta_derivatives[i])
                    / (2.0 * h);
                let actual = row.eta_hessian[i][j];
                assert!(
                    (actual - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                    "H[{i}][{j}] row {row_index}: got {actual}, finite difference {fd}"
                );
            }
        }
    }
    // The joint second-order path is seeded over [fixed_log; eta]; its eta block agrees.
    let joint = simulate_subject_with_joint_second_order_sensitivities(
        &plan,
        &population,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let p = plan.fixed_parameter_ids.len();
    for (row, eta_row) in joint.iter().zip(&second) {
        for i in 0..eta.len() {
            assert!((row.gradient[p + i] - eta_row.eta_gradient[i]).abs() < 1e-10);
            for j in 0..eta.len() {
                assert!(
                    (row.hessian[p + i][p + j] - eta_row.eta_hessian[i][j]).abs() < 1e-8,
                    "joint eta block disagrees with eta-only Hessian"
                );
            }
        }
    }
}

#[test]
fn a_recorded_value_for_a_model_sourced_slot_is_an_error_not_a_merge() {
    let plan = plan(&Spec::bioavailability());
    let mut records = schedule();
    if let EventKind::Dose {
        bioavailability, ..
    } = &mut records[0].event
    {
        *bioavailability = Some(0.5);
    }
    let error = simulate_subject(
        &plan,
        &subject(&records),
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("bioavailability"), "{error}");
    assert!(error.contains("no override precedence"), "{error}");
}

#[test]
fn a_literal_model_lag_equals_the_same_lag_recorded_on_events() {
    let mut spec = Spec::bioavailability();
    spec.dose_values = json!({"lag": {"source": "literal", "value": 0.75}});
    spec.individuals.clear();
    let model_sourced = plan(&spec);
    let records = schedule();
    let mut recorded = schedule();
    for record in &mut recorded {
        if let EventKind::Dose { lag, .. } = &mut record.event {
            *lag = Some(0.75);
        }
    }
    spec.dose_values = json!({});
    let event_sourced = plan(&spec);
    let with_model = predictions(&model_sourced, &records, &[0.0, 0.0]);
    let with_events = predictions(&event_sourced, &recorded, &[0.0, 0.0]);
    for (a, b) in with_model.iter().zip(&with_events) {
        assert!((a - b).abs() < 1e-13, "model lag {a} != recorded lag {b}");
    }
}

#[test]
fn event_scoped_parameters_are_rejected_in_continuous_contexts() {
    let mut document = document(&Spec::bioavailability());
    // Point the component's volume at the state-reading parameter's neighbour that reads it.
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "V_state", "unit": {"symbol": "L"},
                     "expression": {"op": "multiply", "args": [
                         {"op": "individual", "id": "V_i"},
                         {"op": "individual", "id": "F_i"}]}}));
    document["scientific_model"]["components"][0]["volume"] = json!("V_state");
    let error = compile(&document).unwrap_err();
    assert!(error.contains("event-scoped"), "{error}");
    assert!(error.contains("volume"), "{error}");
}

#[test]
fn an_unknown_compartment_reference_lists_the_addressable_ones() {
    let mut spec = Spec::bioavailability();
    spec.individuals = vec![json!({"id": "F_i", "unit": {"symbol": "1"},
                                   "expression": {"op": "state", "id": "peripheral_1"}})];
    let error = compile(&document(&spec)).unwrap_err();
    assert!(error.contains("peripheral_1"), "{error}");
    assert!(error.contains("central"), "{error}");
}

#[test]
fn a_state_reading_parameter_that_feeds_no_dose_source_is_rejected() {
    let mut spec = Spec::bioavailability();
    spec.dose_values = json!({});
    let error = compile(&document(&spec)).unwrap_err();
    assert!(error.contains("consumes them"), "{error}");
}

/// Individual parameters are validated against the *declared* compartment names before the
/// kernel is compiled; that must never drift from the compiled kernel's own authority.
#[test]
fn declared_compartment_names_agree_with_the_compiled_kernel() {
    let fixtures: [&[u8]; 8] = [
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_iv_initial_state.model.json"),
        include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
        include_bytes!("../../../fixtures/mammillary_multi_depot_absorption.model.json"),
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"),
        include_bytes!(
            "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
        ),
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json"),
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"),
    ];
    for bytes in fixtures {
        let plan = load_model_package(bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            plan.model.components[0].declared_compartment_names(),
            plan.kernel.compartment_names()
        );
    }
}

/// An event-scoped parameter is also evaluable at observation records, from the state after every
/// earlier event: here the pre-dose F trajectory read at each observation equals the closed form.
#[test]
fn event_scoped_values_are_available_at_observation_records() {
    let plan = plan(&Spec::bioavailability());
    let records = schedule();
    let (predictions, rows) = mantra_engine::simulate_subject_with_event_scoped_values(
        &plan,
        &subject(&records),
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(rows.len(), predictions.len());
    let k = CL / V;
    let mut amount = 100.0 * saturating_f(0.0, V, C50);
    // Observation at t=1 reads the state after dose 1.
    amount *= math::exp(-k * 1.0_f64);
    let f_at_1 = saturating_f(amount, V, C50);
    assert_eq!(rows[0].time, 1.0);
    assert!(
        (rows[0].values["F_i"] - f_at_1).abs() < 1e-12,
        "{:?}",
        rows[0]
    );
    // Observation at t=6.25 sees dose 2 already added (F was read before it, at t=6).
    amount *= math::exp(-k * 5.0_f64);
    let f_dose_2 = saturating_f(amount, V, C50);
    amount += 100.0 * f_dose_2;
    amount *= math::exp(-k * 0.25_f64);
    assert_eq!(rows[1].time, 6.25);
    assert!(
        (rows[1].values["F_i"] - saturating_f(amount, V, C50)).abs() < 1e-12,
        "{:?}",
        rows[1]
    );
    // The trace never perturbs the predictions.
    let plain = predictions.iter().map(|p| p.prediction).collect::<Vec<_>>();
    let direct = simulate_subject(
        &plan,
        &subject(&records),
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for (a, b) in plain.iter().zip(direct) {
        assert_eq!(*a, b.prediction);
    }
}
